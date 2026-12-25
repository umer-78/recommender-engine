// The recs Python package, for the browser: five recommenders, a split by time and the ranking scores.
// tests/web checks pages, scores and factors against Python.

// ── Python's random module (MT19937), so a seeded model shuffles, samples and starts exactly the same here ──
export class PyRandom {
  constructor(seed) {
    const mt = (this.mt = new Uint32Array(624));
    const key = [];
    let s = BigInt(seed);
    do {
      key.push(Number(s & 0xffffffffn));
      s >>= 32n;
    } while (s);
    mt[0] = 19650218;
    for (let i = 1; i < 624; i++) mt[i] = Math.imul(1812433253, mt[i - 1] ^ (mt[i - 1] >>> 30)) + i;
    let i = 1;
    let j = 0;
    for (let k = Math.max(624, key.length); k; k--) {
      mt[i] = (mt[i] ^ Math.imul(mt[i - 1] ^ (mt[i - 1] >>> 30), 1664525)) + key[j] + j;
      if (++i >= 624) {
        mt[0] = mt[623];
        i = 1;
      }
      if (++j >= key.length) j = 0;
    }
    for (let k = 623; k; k--) {
      mt[i] = (mt[i] ^ Math.imul(mt[i - 1] ^ (mt[i - 1] >>> 30), 1566083941)) - i;
      if (++i >= 624) {
        mt[0] = mt[623];
        i = 1;
      }
    }
    mt[0] = 0x80000000;
    this.at = 624;
    this.spare = null;
  }
  word() {
    const mt = this.mt;
    if (this.at >= 624) {
      for (let k = 0; k < 624; k++) {
        const y = (mt[k] & 0x80000000) | (mt[(k + 1) % 624] & 0x7fffffff);
        mt[k] = mt[(k + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      this.at = 0;
    }
    let y = mt[this.at++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    return (y ^ (y >>> 18)) >>> 0;
  }
  random() {
    const a = this.word() >>> 5;
    const b = this.word() >>> 6;
    return (a * 67108864 + b) / 9007199254740992;
  }
  below(n) {
    const k = 32 - Math.clz32(n);
    let r;
    do r = this.word() >>> (32 - k);
    while (r >= n);
    return r;
  }
  shuffle(a) {
    for (let i = a.length - 1; i > 0; i--) {
      const j = this.below(i + 1);
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }
  gauss(mu, sigma) {
    let z = this.spare;
    this.spare = null;
    if (z === null) {
      const x = this.random() * 2 * Math.PI;
      const g = Math.sqrt(-2 * Math.log(1 - this.random()));
      z = Math.cos(x) * g;
      this.spare = Math.sin(x) * g;
    }
    return mu + z * sigma;
  }
}

// ── what people watched: { users, items, ratings } side by side, oldest first ──
export const size = (d) => d.users.length;
export const people = (d) => [...new Set(d.users)].sort((a, b) => a - b);
export const catalogue = (d) => [...new Set(d.items)].sort((a, b) => a - b);
const pick = (d, at) => ({
  users: at.map((i) => d.users[i]),
  items: at.map((i) => d.items[i]),
  ratings: at.map((i) => d.ratings[i]),
});
export function popularity(d) {
  const m = new Map();
  for (const i of d.items) m.set(i, (m.get(i) || 0) + 1);
  return m;
}
const byUser = (d) => {
  const m = new Map();
  d.users.forEach((u, i) => {
    m.has(u) ? m.get(u).push(i) : m.set(u, [i]);
  });
  return m;
};
const seenBy = (d) => {
  const m = new Map();
  d.users.forEach((u, i) => {
    let s = m.get(u);
    if (!s) m.set(u, (s = new Set()));
    s.add(d.items[i]);
  });
  return m;
};
// hold out each person's last few films. `shuffled` holds out random ones instead, the way that flatters a model.
export function split(d, holdout = 3, least = 5, shuffled = null) {
  const train = [];
  const test = new Map();
  for (const [u, list] of byUser(d)) {
    if (list.length < least + holdout) {
      train.push(...list);
      continue;
    }
    const order = shuffled ? shuffled.shuffle([...list]) : list;
    train.push(...order.slice(0, -holdout));
    test.set(u, new Set(order.slice(-holdout).map((i) => d.items[i])));
  }
  if (!test.size) throw new Error('nobody had enough history to test on');
  return { train: pick(d, train), test };
}

// ── the recommenders. Each returns { recommend(user, k) } and never offers something already watched ──
const page = (seen, ranked, k) => {
  const out = [];
  for (const r of ranked) {
    const i = Array.isArray(r) ? r[0] : r;
    if (seen?.has(i)) continue;
    out.push(i);
    if (out.length === k) break;
  }
  return out;
};
const best = (a, b) => b[1] - a[1] || a[0] - b[0];
export function bestsellers(d) {
  const ranked = [...popularity(d)].sort(best);
  const seen = seenBy(d);
  return { ranked, recommend: (u, k = 10) => page(seen.get(u), ranked, k) };
}
export function lucky(d, seed = 7) {
  const items = catalogue(d);
  const seen = seenBy(d);
  return { recommend: (u, k = 10) => page(seen.get(u), new PyRandom(seed + u).shuffle([...items]), k) };
}
export function itemKnn(d, { neighbours = 50, shrinkage = 20 } = {}) {
  const N = Math.max(...d.items) + 1;
  const dot = new Float64Array(N * N);
  const shared = new Uint16Array(N * N);
  const first = [];
  const sq = new Float64Array(N);
  const history = new Map();
  d.users.forEach((u, i) => {
    let m = history.get(u);
    if (!m) history.set(u, (m = new Map()));
    m.set(d.items[i], d.ratings[i]);
  });
  const viewers = new Map();
  d.items.forEach((it, i) => {
    let m = viewers.get(it);
    if (!m) viewers.set(it, (m = new Map()));
    m.set(d.users[i], d.ratings[i]);
  });
  for (const [it, m] of viewers) {
    let s = 0;
    for (const v of m.values()) s += v * v;
    sq[it] = Math.sqrt(s);
  }
  for (const m of history.values()) {
    const e = [...m].sort((a, b) => a[0] - b[0]);
    for (let i = 0; i < e.length; i++)
      for (let j = i + 1; j < e.length; j++) {
        const at = e[i][0] * N + e[j][0];
        if (!shared[at]) first.push(at);
        dot[at] += e[i][1] * e[j][1];
        shared[at]++;
      }
  }
  const cosine = (a, b) => {
    const at = Math.min(a, b) * N + Math.max(a, b);
    const z = sq[a] * sq[b];
    return z ? dot[at] / z : 0;
  };
  const both = (a, b) => shared[Math.min(a, b) * N + Math.max(a, b)];
  const alike = (a, b, k = shrinkage) => {
    const n = both(a, b);
    return n ? cosine(a, b) * (n / (n + k)) : 0;
  };
  const near = new Map();
  const add = (a, b, s) => {
    const l = near.get(a);
    l ? l.push([b, s]) : near.set(a, [[b, s]]);
  };
  for (const at of first) {
    const a = Math.floor(at / N);
    const b = at % N;
    if (!(sq[a] * sq[b])) continue;
    const s = alike(a, b);
    add(a, b, s);
    add(b, a, s);
  }
  for (const [k, l] of near) near.set(k, l.sort((a, b) => b[1] - a[1]).slice(0, neighbours));
  const seen = seenBy(d);
  const scores = (h) => {
    const s = new Map();
    for (const [item, r] of h) for (const [n, v] of near.get(item) || []) s.set(n, (s.get(n) || 0) + v * r);
    return s;
  };
  return {
    near,
    cosine,
    both,
    alike,
    viewers,
    history,
    scores,
    recommend: (u, k = 10) => (history.has(u) ? page(seen.get(u), [...scores(history.get(u))].sort(best), k) : []),
    // which of the films someone liked put this one on the page
    why: (h, item) =>
      [...h]
        .map(([i, r]) => [i, (near.get(i)?.find((n) => n[0] === item)?.[1] || 0) * r])
        .filter((w) => w[1] > 0)
        .sort((a, b) => b[1] - a[1]),
  };
}
const start = (rng, ids, F) => {
  const m = new Float64Array((Math.max(...ids) + 1) * F);
  for (const id of ids) for (let f = 0; f < F; f++) m[id * F + f] = rng.gauss(0, 0.1);
  return m;
};
// predict the rating somebody would give, by squared error
export function* fittingRatings(d, { factors: F = 24, epochs = 30, rate = 0.01, reg = 0.08, seed = 11 } = {}) {
  const rng = new PyRandom(seed);
  const items = catalogue(d);
  const users = people(d);
  const rows = d.users.map((_, i) => i);
  let mean = 0;
  for (const r of d.ratings) mean += r;
  mean /= rows.length;
  const U = start(rng, users, F);
  const I = start(rng, items, F);
  const bu = new Float64Array(Math.max(...users) + 1);
  const bi = new Float64Array(Math.max(...items) + 1);
  const losses = [];
  for (let e = 0; e < epochs; e++) {
    rng.shuffle(rows);
    let sq = 0;
    for (const r of rows) {
      const u = d.users[r];
      const i = d.items[r];
      const p = u * F;
      const q = i * F;
      let s = 0;
      for (let f = 0; f < F; f++) s += U[p + f] * I[q + f];
      const err = d.ratings[r] - (mean + bu[u] + bi[i] + s);
      sq += err * err;
      bu[u] += rate * (err - reg * bu[u]);
      bi[i] += rate * (err - reg * bi[i]);
      for (let f = 0; f < F; f++) {
        const a = U[p + f];
        const b = I[q + f];
        U[p + f] += rate * (err * b - reg * a);
        I[q + f] += rate * (err * a - reg * b);
      }
    }
    losses.push(Math.sqrt(sq / rows.length));
    yield e + 1;
  }
  const seen = seenBy(d);
  const score = (u, i) => {
    let s = 0;
    for (let f = 0; f < F; f++) s += U[u * F + f] * I[i * F + f];
    return mean + (bu[u] || 0) + (bi[i] || 0) + s;
  };
  return {
    losses,
    score,
    recommend: (u, k = 10) => (seen.has(u) ? page(seen.get(u), items.map((i) => [i, score(u, i)]).sort(best), k) : []),
  };
}
// put what somebody watched above what they didn't, and forget the ratings (Bayesian personalised ranking)
export function* fittingOrder(d, { factors: F = 32, epochs = 40, rate = 0.05, reg = 0.01, seed = 13 } = {}) {
  const rng = new PyRandom(seed);
  const items = catalogue(d);
  const users = people(d);
  const seen = seenBy(d);
  const U = start(rng, users, F);
  const I = start(rng, items, F);
  const bias = new Float64Array(Math.max(...items) + 1);
  const pairs = d.users.map((_, i) => i);
  const losses = [];
  const n = items.length;
  const view = {
    items,
    factors: I,
    F,
    bias,
    losses,
    score: (u, i) => {
      let s = 0;
      for (let f = 0; f < F; f++) s += U[u * F + f] * I[i * F + f];
      return bias[i] + s;
    },
    recommend: (u, k = 10) =>
      seen.has(u) ? page(seen.get(u), items.map((i) => [i, view.score(u, i)]).sort(best), k) : [],
  };
  for (let e = 0; e < epochs; e++) {
    rng.shuffle(pairs);
    let total = 0;
    for (const x of pairs) {
      const u = d.users[x];
      const pos = d.items[x];
      const s = seen.get(u);
      if (s.size >= n) continue;
      let neg = items[rng.below(n)];
      while (s.has(neg)) neg = items[rng.below(n)];
      const p = u * F;
      const q = pos * F;
      const w = neg * F;
      let diff = 0;
      for (let f = 0; f < F; f++) diff += U[p + f] * (I[q + f] - I[w + f]);
      diff += bias[pos] - bias[neg];
      const g = diff > -30 ? 1 / (1 + Math.exp(diff)) : 1;
      total += Math.log1p(Math.exp(-Math.abs(diff))) + Math.max(-diff, 0);
      bias[pos] += rate * (g - reg * bias[pos]);
      bias[neg] += rate * (-g - reg * bias[neg]);
      for (let f = 0; f < F; f++) {
        const a = U[p + f];
        const b = I[q + f];
        const c = I[w + f];
        U[p + f] += rate * (g * (b - c) - reg * a);
        I[q + f] += rate * (g * a - reg * b);
        I[w + f] += rate * (-g * a - reg * c);
      }
    }
    losses.push(total / Math.max(pairs.length, 1));
    yield view;
  }
  return view;
}
export const finish = (it) => {
  let r;
  do r = it.next();
  while (!r.done);
  return r.value;
};
export const MODELS = {
  random: lucky,
  popularity: bestsellers,
  'item-knn': itemKnn,
  'matrix factorisation': (d, o) => finish(fittingRatings(d, o)),
  bpr: (d, o) => finish(fittingOrder(d, o)),
};

// ── how good is a page of k ──
export function grade(row, wanted, k) {
  const top = row.slice(0, k);
  let hits = 0;
  let ap = 0;
  let gain = 0;
  let ideal = 0;
  top.forEach((i, r) => {
    if (wanted.has(i)) {
      hits++;
      ap += hits / (r + 1);
      gain += 1 / Math.log2(r + 2);
    }
  });
  for (let r = 0; r < Math.min(k, wanted.size); r++) ideal += 1 / Math.log2(r + 2);
  return {
    precision: hits / k,
    recall: hits / wanted.size,
    map: ap / Math.min(k, wanted.size),
    ndcg: gain / ideal,
    hit: hits ? 1 : 0,
  };
}
export function evaluate(model, test, total, k = 10) {
  const sum = { precision: 0, recall: 0, map: 0, ndcg: 0, hit: 0 };
  const shown = new Map();
  for (const u of [...test.keys()].sort((a, b) => a - b)) {
    const row = model.recommend(u, k);
    const g = grade(row, test.get(u), k);
    for (const m in sum) sum[m] += g[m];
    for (const i of row) shown.set(i, (shown.get(i) || 0) + 1);
  }
  for (const m in sum) sum[m] /= test.size;
  return { ...sum, coverage: shown.size / total, shown };
}
export function novelty(rows, counts, total) {
  const all = rows.flat().map((i) => -Math.log2((counts.get(i) || 1) / total));
  return all.length ? all.reduce((a, b) => a + b, 0) / all.length : 0;
}

// ── three directions that keep the most of what the factors say, so 300 films can be drawn as a cloud ──
export function flatten(view, axes = null, passes = 40) {
  const { items, factors: I, F } = view;
  const n = items.length;
  const mean = new Float64Array(F);
  for (const i of items) for (let f = 0; f < F; f++) mean[f] += I[i * F + f] / n;
  const cov = new Float64Array(F * F);
  for (const i of items)
    for (let a = 0; a < F; a++) {
      const x = I[i * F + a] - mean[a];
      for (let b = a; b < F; b++) cov[a * F + b] += (x * (I[i * F + b] - mean[b])) / n;
    }
  for (let a = 0; a < F; a++) for (let b = 0; b < a; b++) cov[a * F + b] = cov[b * F + a];
  axes ??= [0, 1, 2].map((k) => Float64Array.from({ length: F }, (_, f) => Math.sin((f + 1) * (k + 1.7) * 2.3)));
  for (let t = 0; t < passes; t++)
    axes.forEach((v, k) => {
      const w = new Float64Array(F);
      for (let a = 0; a < F; a++) for (let b = 0; b < F; b++) w[a] += cov[a * F + b] * v[b];
      for (let j = 0; j < k; j++) {
        let s = 0;
        for (let f = 0; f < F; f++) s += w[f] * axes[j][f];
        for (let f = 0; f < F; f++) w[f] -= s * axes[j][f];
      }
      const len = Math.hypot(...w) || 1;
      for (let f = 0; f < F; f++) v[f] = w[f] / len;
    });
  return {
    axes,
    at: items.map((i) =>
      axes.map((v) => {
        let s = 0;
        for (let f = 0; f < F; f++) s += (I[i * F + f] - mean[f]) * v[f];
        return s;
      }),
    ),
  };
}

// ── a visitor's own log: who, what, and optionally stars and a date ──
export function readLog(text) {
  const lines = text
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .filter((x) => x.trim());
  if (lines.length < 2) throw new Error('That file has no rows to read.');
  const sep = [',', ';', '\t'].map((q) => [q, lines[0].split(q).length]).sort((a, b) => b[1] - a[1])[0][0];
  const cells = (l) => {
    const o = [];
    let c = '';
    let q = false;
    for (let i = 0; i < l.length; i++) {
      const k = l[i];
      if (q) {
        if (k === '"' && l[i + 1] === '"') {
          c += '"';
          i++;
        } else if (k === '"') q = false;
        else c += k;
      } else if (k === '"') q = true;
      else if (k === sep) {
        o.push(c.trim());
        c = '';
      } else c += k;
    }
    o.push(c.trim());
    return o;
  };
  const head = cells(lines[0]).map((x) => x.toLowerCase());
  const find = (re, not) => head.findIndex((x) => re.test(x) && !not?.test(x));
  const u = find(/user|customer|person|member|visitor/);
  const it = find(/item|product|title|movie|film|song|book|sku|article/);
  const r = find(/rating|stars|score/);
  const t = find(/time|date|when|_at$/);
  if (u < 0 || it < 0)
    throw new Error(
      'I need a column for who (like user_id or customer) and one for what (like item_id, product or title).',
    );
  let rows = lines
    .slice(1, 60001)
    .map(cells)
    .filter((c) => c[u] && c[it])
    .map((c) => [
      c[u],
      c[it],
      r >= 0 && Number.isFinite(Number(c[r])) && c[r] !== '' ? Number(c[r]) : 1,
      t >= 0 ? Date.parse(c[t]) || 0 : 0,
    ]);
  if (t >= 0)
    rows = rows
      .map((x, i) => [x, i])
      .sort((a, b) => a[0][3] - b[0][3] || a[1] - b[1])
      .map((x) => x[0]);
  const once = new Set();
  rows = rows.filter((x) => {
    const k = `${x[0]}\u0000${x[1]}`;
    return !once.has(k) && once.add(k);
  });
  const counts = new Map();
  for (const x of rows) counts.set(x[1], (counts.get(x[1]) || 0) + 1);
  const keep = new Set(
    [...counts]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 1500)
      .map((x) => x[0]),
  );
  rows = rows.filter((x) => keep.has(x[1]));
  const us = new Map();
  const is = new Map();
  const id = (m, k) => m.get(k) ?? (m.set(k, m.size + 1), m.size);
  const d = { users: [], items: [], ratings: [] };
  for (const x of rows) {
    d.users.push(id(us, x[0]));
    d.items.push(id(is, x[1]));
    d.ratings.push(x[2]);
  }
  const long = [...us.values()].length && new Map();
  for (const x of d.users) long.set(x, (long.get(x) || 0) + 1);
  if ([...long.values()].filter((x) => x >= 8).length < 10)
    throw new Error('I need at least 10 people with 8 or more items each: five to learn from and three to hide.');
  if (is.size < 20) throw new Error('I need at least 20 different items to choose from.');
  return { items: [...is.keys()], names: [...us.keys()], d, dated: t >= 0 };
}
