// The page: rate a few films, test five recommenders on what people watched next, and catch three ways to be fooled.
import {
  $,
  $$,
  h,
  clamp,
  still,
  css,
  mix,
  onTheme,
  onSeen,
  onResize,
  sharp,
  tip,
  lineChart,
  dropFile,
  load as fetchData,
} from './viz.js';
import {
  MODELS,
  PyRandom,
  catalogue,
  evaluate,
  fittingOrder,
  fittingRatings,
  flatten,
  itemKnn,
  popularity,
  readLog,
  split,
} from './recs.js';
import { animate, stagger } from './vendor/motion.js';

const live = (globalThis.fxLive ||= {});
let heroReady;
live.ready = new Promise((r) => {
  heroReady = r;
});
const n0 = (v) => Math.round(v).toLocaleString('en-US');
const pct = (v) => `${v > 0 && v < 0.0995 ? (v * 100).toFixed(1) : Math.round(v * 100)}%`;
const plural = (n, w, many = `${w}s`) => `${n0(n)} ${n === 1 ? w : many}`;
const hit = (t) => h('mark', {}, t);
const say = (el, ...p) => $(el).replaceChildren(...p.filter((x) => x !== null && x !== false && x !== undefined));
const seg = (el, items, get, set) => {
  const draw = () =>
    $(el).replaceChildren(
      ...items().map(([v, t]) =>
        h(
          'button',
          {
            type: 'button',
            'aria-pressed': String(get() === v),
            onclick: () => {
              set(v);
              draw();
            },
          },
          t,
        ),
      ),
    );
  draw();
  return draw;
};
const breathe = () => new Promise((r) => setTimeout(r));
async function patient(it, alive = () => true, each) {
  let t = performance.now();
  for (;;) {
    const r = it.next();
    if (r.done) return r.value;
    each?.(r.value);
    if (performance.now() - t > 12) {
      await breathe();
      if (!alive()) return null;
      t = performance.now();
    }
  }
}
const ALL = ['item-knn', 'bpr', 'popularity', 'random', 'matrix factorisation'];
const NAME = {
  'item-knn': 'People like you',
  bpr: 'Learned order',
  popularity: 'Bestsellers',
  random: 'Pure luck',
  'matrix factorisation': 'Guessed stars',
};
const plain = (m) => m === 'popularity' || m === 'random';

// ── posters: one pattern to a genre, one drawing to a film ──
const LOOK = {
  'sci-fi': ['#cfd9ff', '#3a57d6'],
  thriller: ['#ffd2c4', '#c93a1e'],
  comedy: ['#ffe7a3', '#d98e00'],
  drama: ['#e2d3fb', '#7440bd'],
  documentary: ['#c7ecda', '#14805f'],
  animation: ['#ffd3e6', '#d1447f'],
};
const KINDS = Object.keys(LOOK);
const SPARE = ['#dfe3e8', '#5a6472'];
const dice = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const art = (id, kind) => {
  const r = dice(id * 977 + 5);
  const q = (a, b) => (a + (b - a) * r()).toFixed(1);
  const c = 'var(--ink)';
  const o = (x) => ` opacity="${x}"`;
  if (kind === 'sci-fi') {
    const x = q(20, 60);
    const y = q(28, 52);
    const k = q(9, 17);
    return `<circle cx="${x}" cy="${y}" r="${k}" fill="${c}"/>${[1.6, 2.2, 2.9].map((m) => `<ellipse cx="${x}" cy="${y}" rx="${k * m}" ry="${k * m * 0.36}" fill="none" stroke="${c}" stroke-width="1.6"${o(0.75)} transform="rotate(${q(-30, 30)} ${x} ${y})"/>`).join('')}`;
  }
  if (kind === 'thriller') {
    const a = q(-24, 24);
    return Array.from(
      { length: 5 },
      (_, i) =>
        `<rect x="${i * 19 - 8}" y="-20" width="${q(3, 11)}" height="105" fill="${c}"${o(q(0.45, 1))} transform="rotate(${a} 40 40)"/>`,
    ).join('');
  }
  if (kind === 'comedy')
    return Array.from({ length: 15 }, () =>
      r() < 0.5
        ? `<circle cx="${q(4, 76)}" cy="${q(14, 64)}" r="${q(2, 6)}" fill="${c}"${o(q(0.4, 1))}/>`
        : `<path d="M0 0a7 7 0 0 0 14 0z" fill="${c}"${o(q(0.5, 1))} transform="translate(${q(2, 66)} ${q(14, 60)}) rotate(${q(0, 360)})"/>`,
    ).join('');
  if (kind === 'drama') {
    const y = Number(q(40, 54));
    return `<circle cx="${q(22, 58)}" cy="${y}" r="${q(14, 22)}" fill="${c}"/><rect x="0" y="${y}" width="80" height="60" fill="var(--paper)"/>${[0, 5, 10, 15].map((d) => `<rect x="${q(4, 22)}" y="${y + d}" width="${q(32, 56)}" height="1.8" rx=".9" fill="${c}"${o(1 - d / 22)}/>`).join('')}`;
  }
  if (kind === 'documentary')
    return Array.from({ length: 4 }, (_, i) => {
      const y = 30 + i * 11;
      const q = (a, b) => a + (b - a) * r();
      return `<path d="M0 ${y}C${q(8, 22)} ${y - q(6, 20)} ${q(26, 40)} ${y + q(2, 9)} ${q(42, 54)} ${y - q(3, 13)}S70 ${y - q(-5, 14)} 80 ${y}V110H0Z" fill="${i === 3 ? 'var(--paper)' : c}"${i === 3 ? '' : o(0.35 + i * 0.25)}/>`;
    }).join('');
  if (kind === 'animation') {
    const x = Number(q(28, 52));
    const y = Number(q(34, 44));
    const k = Number(q(15, 22));
    return `<path d="M${x - k} ${y + k * 0.9}V${y}a${k} ${k} 0 0 1 ${2 * k} 0v${k * 0.9}q${-k / 2} ${k * 0.5} ${-k} 0t${-k} 0z" fill="${c}"/><circle cx="${x - k * 0.35}" cy="${y}" r="${k * 0.2}" fill="var(--paper)"/><circle cx="${x + k * 0.35}" cy="${y}" r="${k * 0.2}" fill="var(--paper)"/>`;
  }
  return `<circle cx="40" cy="42" r="${q(12, 26)}" fill="none" stroke="${c}" stroke-width="${q(3, 9)}"/>`;
};
function poster(L, i, cls = '') {
  const [t, g, y] = L.films[i - 1];
  const [paper, ink] = LOOK[g] || SPARE;
  const el = h('span', { class: `poster ${cls}`, style: { '--paper': paper, '--ink': ink } });
  el.innerHTML = `<svg viewBox="0 0 80 106" preserveAspectRatio="xMidYMin slice" aria-hidden="true">${art(i, g)}</svg>`;
  if (!/bare/.test(cls)) el.append(h('small', {}, y || ''), h('b', {}, t));
  return el;
}

// ── the logs: { films: [title, genre, year], d } ──
const LOGS = {};
let L;
const ready = fetchData('data/films.json').then((j) => {
  LOGS.sample = {
    id: 'sample',
    films: j.films,
    d: { users: j.users, items: j.items, ratings: j.ratings.map((v) => v / 10) },
    note: '500 people, 300 films and 17,228 ratings, all generated for this project.',
  };
  return LOGS.sample;
});
const word = () => (L?.id === 'own' ? 'item' : 'film');
const title = (l, i) => l.films[i - 1][0];
const kind = (l, i) => l.films[i - 1][1];
const cap = (t) => t.replace(/^./, (c) => c.toUpperCase());

// ── you: one more person in the log ──
const Y = { stars: new Map(), kind: '', find: '', by: 'item-knn', deck: [], at: 0, run: 0, models: {} };
const STAR =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 2.6 2.9 6 6.6.9-4.8 4.6 1.2 6.5-5.9-3.1-5.9 3.1 1.2-6.5L2.5 9.500l6.600-.9z"/></svg>';
function wall(fresh) {
  const S = LOGS.sample;
  const q = Y.find.trim().toLowerCase();
  const fit = Y.deck.filter((i) => (!Y.kind || kind(S, i) === Y.kind) && (!q || title(S, i).toLowerCase().includes(q)));
  const many = innerWidth < 620 ? 6 : 12;
  if (Y.at >= fit.length) Y.at = 0;
  const shown = fit.slice(Y.at, Y.at + many);
  $('#wall').replaceChildren(
    ...(shown.length
      ? shown.map((i) => h('li', {}, poster(S, i), stars(i)))
      : [h('li', { class: 'empty', style: { 'grid-column': '1 / -1' } }, 'No film by that name.')]),
  );
  $('#more').hidden = fit.length <= many;
  if (fresh && !still())
    animate([...$$('#wall li')], { opacity: [0, 1], y: [12, 0] }, { delay: stagger(0.025), duration: 0.3 });
}
function stars(i) {
  const S = LOGS.sample;
  const box = h('div', { class: 'stars', role: 'group', 'aria-label': `Your stars for ${title(S, i)}` });
  const draw = () =>
    [...box.children].forEach((b, k) => {
      b.classList.toggle('on', k < (Y.stars.get(i) || 0));
      b.setAttribute('aria-pressed', String(Y.stars.get(i) === k + 1));
    });
  box.append(
    ...[1, 2, 3, 4, 5].map((k) => {
      const b = h('button', {
        type: 'button',
        'aria-label': `${plural(k, 'star')}`,
        onclick: () => {
          Y.stars.get(i) === k ? Y.stars.delete(i) : Y.stars.set(i, k);
          draw();
          learn();
        },
      });
      b.innerHTML = STAR;
      return b;
    }),
  );
  draw();
  return box;
}
const ME = 501;
const withMe = () => {
  const { d } = LOGS.sample;
  const e = [...Y.stars];
  return {
    users: [...d.users, ...e.map(() => ME)],
    items: [...d.items, ...e.map((x) => x[0])],
    ratings: [...d.ratings, ...e.map((x) => x[1])],
  };
};
function learn() {
  Y.run++;
  Y.models = {};
  mine();
  clearTimeout(learn.t);
  learn.t = setTimeout(showTen, 30);
}
function mine() {
  const S = LOGS.sample;
  $('#mine').replaceChildren(
    ...[...Y.stars].map(([i, r]) =>
      h(
        'button',
        {
          type: 'button',
          'aria-label': `Remove ${title(S, i)}, ${plural(r, 'star')}`,
          onclick: () => {
            Y.stars.delete(i);
            wall();
            learn();
          },
        },
        title(S, i),
        h('span', {}, '★'.repeat(r)),
      ),
    ),
  );
}
const WHY = {
  'item-knn': 'Finds films whose audience overlaps with the ones you starred. This is the package’s item-knn.',
  bpr: 'Learns to put what people watched above what they didn’t, and ignores the stars. This is the package’s BPR.',
  popularity: 'The same list for everybody, minus what you’ve seen.',
  random: 'A shuffle. Anything that can’t beat this is noise.',
  'matrix factorisation':
    'Predicts the stars you’d give, then sorts by them. It sounds right, and it’s the worst of the five.',
};
async function showTen() {
  const run = Y.run;
  const by = Y.by;
  const S = LOGS.sample;
  $('#byNote').textContent = WHY[by];
  if (!Y.stars.size) {
    $('#list').replaceChildren(
      h(
        'li',
        { class: 'empty', style: { display: 'block' } },
        'Give at least one film some stars and your ten will appear.',
      ),
    );
    return;
  }
  let m = Y.models[by];
  if (!m) {
    const d = withMe();
    $('#list').style.opacity = 0.5;
    m =
      by === 'bpr'
        ? await patient(fittingOrder(d), () => run === Y.run && by === Y.by)
        : by === 'matrix factorisation'
          ? await patient(fittingRatings(d), () => run === Y.run && by === Y.by)
          : MODELS[by](d);
    $('#list').style.opacity = '';
    if (!m || run !== Y.run || by !== Y.by) return;
    Y.models[by] = m;
  }
  const counts = (Y.counts ??= popularity(S.d));
  const list = m.recommend(ME, 10);
  const was = [...$('#list').children].map((c) => Number(c.dataset.i));
  const taste = Object.entries(
    [...Y.stars]
      .filter(([, r]) => r >= 3)
      .reduce((a, [i]) => {
        a[kind(S, i)] = (a[kind(S, i)] || 0) + 1;
        return a;
      }, {}),
  ).sort((a, b) => b[1] - a[1])[0]?.[0];
  const why = (i) => {
    if (by === 'item-knn') {
      const w = m
        .why(Y.stars, i)
        .slice(0, 2)
        .map((x) => title(S, x[0]));
      return `Watched by the same people as ${w.join(' and ')}`;
    }
    if (by === 'popularity') return `${n0(counts.get(i) || 0)} of 500 people watched it`;
    if (by === 'random') return 'No reason at all';
    if (by === 'matrix factorisation')
      return `Thinks you’d give it ${clamp(m.score(ME, i), 1, 5).toFixed(1)}. ${plural(counts.get(i) || 0, 'person has', 'people have')} watched it`;
    return `${cap(kind(S, i))}, watched by ${n0(counts.get(i) || 0)} of 500`;
  };
  $('#list').replaceChildren(
    ...list.map((i, r) =>
      h(
        'li',
        { 'data-i': i },
        h('span', {}, r + 1),
        poster(S, i),
        h('span', {}, h('b', { class: 't' }, title(S, i)), h('em', {}, why(i))),
      ),
    ),
  );
  const same = list.filter((i) => kind(S, i) === taste).length;
  $('#tenTitle').textContent = taste && same > 4 ? `Your ten: ${same} are ${taste}, and nobody told it` : 'Your ten';
  if (!still()) {
    const fresh = [...$('#list').children].filter((c) => !was.includes(Number(c.dataset.i)));
    if (fresh.length) animate(fresh, { opacity: [0, 1], x: [18, 0] }, { delay: stagger(0.03), duration: 0.32 });
  }
}
$('#find').addEventListener('input', (e) => {
  Y.find = e.target.value;
  Y.at = 0;
  wall();
});
$('#more').addEventListener('click', () => {
  Y.at += innerWidth < 620 ? 6 : 12;
  wall(true);
});

// ── everyone: each model learns from the first part of every history and is asked for a page of 20 ──
const E = { k: 10, who: 0, metric: 'hit' };
const METRICS = {
  hit: ['Hit on the page', 'have at least one hidden film on the page'],
  ndcg: ['Hits near the top', ''],
  recall: ['Share of the three found', ''],
  precision: ['Share of the page that hits', ''],
};
async function prepare(l) {
  if (l.models) return l;
  const s = split(l.d);
  l.test = s.test;
  l.train = s.train;
  l.total = catalogue(l.d).length;
  l.who = [...s.test.keys()].sort((a, b) => a - b);
  l.models = {};
  l.rows = {};
  for (const m of ALL) {
    const k =
      m === 'bpr'
        ? await patient(fittingOrder(s.train))
        : m === 'matrix factorisation'
          ? await patient(fittingRatings(s.train))
          : MODELS[m](s.train);
    l.models[m] = k;
    l.rows[m] = new Map(l.who.map((u) => [u, k.recommend(u, 20)]));
    await breathe();
  }
  return l;
}
const scored = (l, m, k = E.k) =>
  ((l.memo ??= {})[`${m}${k}`] ??= evaluate({ recommend: (u, n) => l.rows[m].get(u).slice(0, n) }, l.test, l.total, k));
async function useLog(id) {
  problem('');
  $('#next').setAttribute('aria-busy', 'true');
  const l = LOGS[id];
  try {
    await prepare(l);
  } catch (e) {
    problem(e.message);
    return;
  }
  L = l;
  $('#next').removeAttribute('aria-busy');
  $('#sizeL').textContent = `${cap(word())}s on a page`;
  $('#filmL').textContent = cap(word());
  $('#logSays').textContent = l.note;
  const e = $('#who');
  e.max = String(l.who.length - 1);
  E.who = Math.min(E.who, l.who.length - 1);
  if (id === 'sample') E.who = Math.max(0, l.who.indexOf(42));
  e.value = String(E.who);
  drawLogs();
  P.pairs = null;
  person();
  everyone();
  shelves();
  if (seen.peek) peek();
  fillFilms();
  if (seen.crowd) crowd(true);
}
function person() {
  const u = L.who[E.who];
  const wanted = L.test.get(u);
  $('#whoV').textContent = L.names?.[u - 1] ?? String(u);
  $('#sizeV').textContent = E.k;
  $('#hidden3').replaceChildren(
    'Watched next, but hidden:',
    ...[...wanted].map((i) => h('span', {}, poster(L, i, 'bare'), title(L, i))),
  );
  $('#pages').replaceChildren(
    ...ALL.map((m) => {
      const row = L.rows[m].get(u).slice(0, E.k);
      const hits = row.filter((i) => wanted.has(i)).length;
      const strip = h(
        'div',
        {
          class: `strip${E.k < 10 ? ' few' : ''}`,
          style: { '--k': E.k },
          role: 'img',
          'aria-label': `${plural(E.k, word())}, ${
            hits
              ? `including ${row
                  .filter((i) => wanted.has(i))
                  .map((i) => title(L, i))
                  .join(' and ')}`
              : 'none of the hidden ones'
          }`,
        },
        row.map((i) => {
          const p = poster(L, i, `bare${wanted.has(i) ? ' hit' : ''}`);
          p.addEventListener('pointerenter', (e) =>
            tip.show(e.clientX, e.clientY, title(L, i), [
              { value: wanted.has(i) ? `Hidden ${word()}, found` : cap(kind(L, i) || word()) },
            ]),
          );
          p.addEventListener('pointerleave', () => tip.hide());
          return p;
        }),
      );
      return h(
        'div',
        { class: 'row' },
        h('b', {}, NAME[m]),
        strip,
        h('span', { class: hits ? '' : 'none' }, hits ? `${hits} of ${wanted.size}` : 'none'),
      );
    }),
  );
}
function everyone() {
  const by = E.metric;
  const all = ALL.map((m) => [m, scored(L, m)]).sort((a, b) => b[1][by] - a[1][by]);
  const top = Math.max(all[0][1][by], 1e-9);
  const host = $('#league');
  const show = (v) => (by === 'ndcg' ? v.toFixed(3) : pct(v));
  $('#allTitle').textContent = `All ${n0(L.test.size)} people at once`;
  const rows = all.map(([m, s]) => {
    const el =
      host.querySelector(`[data-m="${m}"]`) ||
      h(
        'div',
        { 'data-m': m, class: plain(m) ? 'plain' : '' },
        h('span', {}, NAME[m]),
        h('i', {}, h('em', {})),
        h('b', {}),
      );
    el.querySelector('em').style.width = `${(s[by] / top) * 100}%`;
    el.lastChild.textContent = show(s[by]);
    return el;
  });
  host.replaceChildren(...rows);
  const [w, s] = all[0];
  const luck = scored(L, 'random');
  const stars = scored(L, 'matrix factorisation');
  const shop = scored(L, 'popularity');
  say(
    '#leagueSays',
    hit(NAME[w]),
    by === 'hit'
      ? ` finds a hidden ${word()} for ${pct(s.hit)} of people. The bestseller list manages ${pct(shop.hit)}.`
      : by === 'ndcg'
        ? ` puts the hits highest, at ${s.ndcg.toFixed(3)} where 1 is a perfect order. This score is NDCG.`
        : by === 'recall'
          ? ` finds ${pct(s.recall)} of what was hidden.`
          : ` gets ${pct(s.precision)} of its page right, and with three hidden ${word()}s ${pct(Math.min(3, E.k) / E.k)} is the most anyone could.`,
    stars[by] < luck[by]
      ? L.starred === false
        ? ' Guessing the stars is no use here, because the log has none.'
        : ` Guessing the stars does worse than pure luck: its favourites are ${word()}s a handful of generous people loved.`
      : '',
  );
}
$('#who').addEventListener('input', (e) => {
  E.who = Number(e.target.value);
  if (L) person();
});
$('#other').addEventListener('click', () => {
  if (!L) return;
  E.who = Math.floor(Math.random() * L.who.length);
  $('#who').value = String(E.who);
  person();
});
$('#size').addEventListener('input', (e) => {
  E.k = Number(e.target.value);
  if (!L) return;
  person();
  everyone();
  shelves();
});
seg(
  '#metric',
  () => Object.entries(METRICS).map(([k, v]) => [k, v[0]]),
  () => E.metric,
  (k) => {
    E.metric = k;
    if (L) everyone();
  },
);
const drawLogs = seg(
  '#logs',
  () => [['sample', 'The 500 sample people'], ...(LOGS.own ? [['own', 'Your log']] : [])],
  () => L?.id ?? 'sample',
  (id) => useLog(id),
);

// ── the shelf ──
const order = (l) => (l.order ??= [...popularity(l.d)].sort((a, b) => b[1] - a[1] || a[0] - b[0]).map((x) => x[0]));
function shelves() {
  const o = order(L);
  const n = o.length;
  const cols = Math.max(8, Math.round(Math.sqrt(n * 0.75)));
  const lines = Math.ceil(n / cols);
  const host = $('#shelves');
  if (host.children.length !== ALL.length)
    host.replaceChildren(
      ...ALL.map((m) =>
        h('figure', { 'data-m': m }, h('canvas', { role: 'img' }), h('figcaption', {}, NAME[m], h('span', {}))),
      ),
    );
  const ink = css('--c1');
  const pale = css('--w-panel');
  const line = css('--w-ink');
  ALL.forEach((m, j) => {
    const f = host.children[j];
    const c = f.firstChild;
    const s = scored(L, m);
    const W = c.clientWidth;
    if (!W) return;
    c.style.aspectRatio = `${cols} / ${lines}`;
    const g = sharp(c, W, c.clientHeight);
    const u = W / cols;
    const most = Math.max(...s.shown.values());
    o.forEach((i, q) => {
      const v = s.shown.get(i) || 0;
      const x = (q % cols) * u;
      const y = Math.floor(q / cols) * u;
      g.fillStyle = v
        ? String({
            ...mix(mix(pale, ink, 0.28), ink, Math.sqrt(v / most)),
            toString() {
              return `rgb(${this.r} ${this.g} ${this.b})`;
            },
          })
        : `rgb(${line.r} ${line.g} ${line.b} / .07)`;
      g.beginPath();
      g.roundRect(x + 0.7, y + 0.7, u - 1.6, u - 1.6, 2);
      g.fill();
    });
    c.setAttribute('aria-label', `${NAME[m]} shows ${s.shown.size} of ${n} ${word()}s`);
    f.querySelector('span').textContent = `${s.shown.size} of ${n0(n)} ${word()}s shown`;
    c.onpointermove = (e) => {
      const r = c.getBoundingClientRect();
      const i = o[Math.floor((e.clientY - r.top) / u) * cols + Math.floor((e.clientX - r.left) / u)];
      if (!i) return tip.hide();
      tip.show(e.clientX, e.clientY, title(L, i), [
        { value: plural(s.shown.get(i) || 0, 'person was', 'people were'), label: 'shown it' },
      ]);
    };
    c.onpointerleave = () => tip.hide();
  });
  const a = scored(L, 'item-knn');
  const b = scored(L, 'popularity');
  const c = scored(L, 'bpr');
  say(
    '#shelfSays',
    a.hit >= c.hit ? 'People like you is the most accurate, but it leaves ' : 'People like you leaves ',
    hit(plural(n - a.shown.size, word())),
    ` nobody will ever be shown. Learned order leaves ${n0(n - c.shown.size)}, and the bestseller list leaves ${n0(n - b.shown.size)}.`,
  );
}

// ── peeking ──
const P = { seed: 1 };
const seen = {};
const FAIR = ['item-knn', 'bpr', 'popularity'];
let peeking = 0;
async function peek() {
  const mine2 = ++peeking;
  const l = L;
  const s = split(l.d, 3, 5, new PyRandom(P.seed));
  const got = {};
  $('#pairs').style.opacity = 0.5;
  for (const m of FAIR) {
    const k = m === 'bpr' ? await patient(fittingOrder(s.train), () => mine2 === peeking) : MODELS[m](s.train);
    if (!k || mine2 !== peeking) return;
    got[m] = evaluate(k, s.test, l.total, 10);
  }
  $('#pairs').style.opacity = '';
  const top = Math.max(...FAIR.flatMap((m) => [got[m].hit, scored(l, m, 10).hit]));
  const host = $('#pairs');
  if (host.children.length !== FAIR.length)
    host.replaceChildren(
      ...FAIR.map((m) =>
        h(
          'div',
          {},
          h('span', {}, NAME[m]),
          h(
            'div',
            {},
            h('p', {}, h('i', { style: { background: 'var(--c1)', width: 0 } }), h('span', {})),
            h('p', {}, h('i', { style: { background: 'var(--c2)', width: 0 } }), h('span', {})),
          ),
        ),
      ),
    );
  FAIR.forEach((m, j) =>
    [scored(l, m, 10).hit, got[m].hit].forEach((v, q) => {
      const p = host.children[j].querySelectorAll('p')[q];
      requestAnimationFrame(() => {
        p.firstChild.style.width = `${(v / top) * 100}%`;
      });
      p.lastChild.textContent = pct(v);
    }),
  );
  const f = scored(l, 'item-knn', 10);
  const g = got['item-knn'];
  say(
    '#peekSays',
    ...(g.hit > f.hit * 1.02
      ? [
          `Peeking takes People like you from ${pct(f.hit)} of people with a hit to `,
          hit(pct(g.hit)),
          `, and its NDCG from ${f.ndcg.toFixed(2)} to ${g.ndcg.toFixed(2)}. Nothing got better. Only the test got easier.`,
        ]
      : [
          `Here the two tests agree: ${pct(f.hit)} against ${pct(g.hit)}. The order things were watched in doesn’t seem to matter much in this log.`,
        ]),
  );
}
$('#again').addEventListener('click', () => {
  P.seed++;
  if (L) peek();
});
onSeen($('#peek'), () => {
  seen.peek = true;
  if (L) peek();
});

// ── small crowds ──
function fillFilms() {
  const o = [...order(L)].sort((a, b) => title(L, a).localeCompare(title(L, b)));
  const c = popularity(L.train);
  const rare =
    L.id === 'sample' ? L.films.findIndex((f) => f[0] === 'Safe Audit') + 1 : order(L)[Math.floor(o.length * 0.9)];
  $('#film').replaceChildren(
    ...o
      .filter((i) => c.get(i))
      .map((i) => h('option', { value: i, selected: i === rare }, `${title(L, i)} (${c.get(i)} watched)`)),
  );
}
const shrinkChart = (o) => {
  shrinkChart.c ? shrinkChart.c.update(o) : (shrinkChart.c = lineChart($('#shrinkChart'), o));
};
async function crowd(again) {
  if (!L || !seen.crowd) return;
  const l = L;
  const i = Number($('#film').value);
  const k = Number($('#shrink').value);
  const base = (l.base ??= itemKnn(l.train, { shrinkage: 0, neighbours: 1e4 }));
  const all = (base.near.get(i) || [])
    .map(([n]) => [n, base.alike(i, n, k), base.both(i, n)])
    .sort((a, b) => b[1] - a[1])
    .slice(0, 8);
  const top = Math.max(all[0]?.[1] || 0, 1e-9);
  $('#shrinkV').textContent = k === 0 ? 'none' : k;
  $('#nearTitle').textContent = `Closest to ${title(l, i)}`;
  $('#near').replaceChildren(
    ...all.map(([n, v, c]) =>
      h(
        'div',
        { class: c <= 4 ? 'few' : '' },
        poster(l, n, 'bare'),
        h('span', {}, title(l, n)),
        h('i', { style: { width: `${(v / top) * 100}%` } }),
        h('b', {}, v.toFixed(2)),
        h('small', {}, `${plural(c, 'person', 'people')} watched both`),
      ),
    ),
  );
  const few = all.filter((x) => x[2] <= 4).length;
  say(
    '#crowdSays',
    few ? hit(`${few} of these ${all.length}`) : hit('None of these'),
    few
      ? ` ${few === 1 ? 'rests' : 'rest'} on four people or fewer, marked in orange.${k < 40 ? ' Turn caution up and they sink.' : ''}`
      : ' rests on four people or fewer. Caution pushed those down.',
  );
  if (again || !l.curve) {
    l.curve ??= [];
    const xs = [0, 5, 10, 20, 40, 60];
    for (const x of xs.slice(l.curve.length)) {
      const e = evaluate(itemKnn(l.train, { shrinkage: x }), l.test, l.total, 10);
      l.curve.push([x, e.hit, e.coverage]);
      await breathe();
      if (l !== L) return;
    }
  }
  if (l.curve.length < 6) return;
  const cv = l.curve;
  const xs = cv.map((c) => c[0]);
  shrinkChart({
    height: 230,
    series: [
      { name: 'People with a hit in ten', color: 'var(--c1)', x: xs, y: cv.map((c) => c[1]), width: 2.6 },
      { name: `${cap(word())}s that get shown`, color: 'var(--c2)', x: xs, y: cv.map((c) => c[2]), width: 2.6 },
    ],
    marks: xs.includes(k) || k ? [{ x: k, name: 'your setting' }] : [{ x: 0 }],
    x: { label: 'Caution', fmt: String, ticks: xs, name: 'Caution' },
    y: { fmt: pct, domain: [0, 1] },
    table: true,
    label: 'Accuracy and variety at each caution setting',
  });
  const d = cv[3][1] - cv[0][1];
  $('#shrinkNote').textContent =
    `The package uses 20. On this log that ${d < -0.002 ? `costs accuracy, ${pct(cv[0][1])} to ${pct(cv[3][1])}, and variety too: the small crowds here were telling the truth. That’s luck you can’t count on, so measure it on your own data.` : d > 0.002 ? `helps, from ${pct(cv[0][1])} to ${pct(cv[3][1])}.` : 'makes little difference to accuracy.'}`;
}
for (const id of ['film', 'shrink']) $(`#${id}`).addEventListener('input', () => crowd());
onSeen($('#crowd'), () => {
  seen.crowd = true;
  crowd(true);
});

// ── a visitor's own log ──
const problem = (t) => {
  $('#problem').hidden = !t;
  $('#problem').textContent = t || '';
};
dropFile($('#drop'), $('#pick'), (text) => {
  try {
    const o = readLog(text);
    LOGS.own = {
      id: 'own',
      starred: new Set(o.d.ratings).size > 1,
      films: o.items.map((x) => [x, '', '']),
      names: o.names,
      d: o.d,
      note: `${plural(o.names.length, 'person', 'people')}, ${plural(o.items.length, 'item')} and ${plural(o.d.users.length, 'row')}. It’s read here in your browser and never uploaded.${o.dated ? '' : ' There’s no date column, so I took the rows as being in order.'}`,
    };
    E.who = 0;
    useLog('own');
  } catch (e) {
    problem(e.message);
  }
});

// ── the hero: the map of taste at every pass ──
async function hero() {
  const S = LOGS.sample;
  const s = split(S.d);
  const n = S.films.length;
  const raw = [];
  const marks = [];
  const unit = (v) => {
    const out = new Float64Array(v.factors.length);
    for (const i of v.items) {
      let q = 0;
      for (let f = 0; f < v.F; f++) q += v.factors[i * v.F + f] ** 2;
      q = Math.sqrt(q) || 1;
      for (let f = 0; f < v.F; f++) out[i * v.F + f] = v.factors[i * v.F + f] / q;
    }
    return { items: v.items, factors: out, F: v.F };
  };
  const nearest = (v, many) => {
    const { factors: I, F } = v;
    const out = [];
    for (let i = 1; i <= n; i++) {
      const l = [];
      for (let j = 1; j <= n; j++)
        if (j !== i) {
          let q = 0;
          for (let f = 0; f < F; f++) q += I[i * F + f] * I[j * F + f];
          l.push([q, j]);
        }
      l.sort((a, b) => b[0] - a[0]);
      out.push(l.slice(0, many).map((x) => x[1] - 1));
    }
    return out;
  };
  const same = (near) =>
    near.reduce((a, l, i) => a + l.filter((j) => S.films[j][1] === S.films[i][1]).length / l.length, 0) / n;
  let near;
  let pass = 0;
  const view = await patient(fittingOrder(s.train), undefined, (v) => {
    pass++;
    const q = unit(v);
    raw.push(q);
    if (pass % 4 === 0 || pass < 4) {
      near = nearest(q, 10);
      marks.push([pass, same(near), evaluate(v, s.test, n, 10).hit]);
    }
  });
  if (!view) return;
  const { axes } = flatten(raw.at(-1));
  const blank = raw[0].items.map((_, i) => {
    const r = dice(i + 3);
    const a = r() * 6.28;
    const z = r() * 2 - 1;
    const m = 0.16 * Math.cbrt(r());
    return [Math.cos(a) * Math.sqrt(1 - z * z) * m, z * m, Math.sin(a) * Math.sqrt(1 - z * z) * m];
  });
  const frames = [
    blank,
    ...raw.map(
      (v) =>
        flatten(
          v,
          axes.map((a) => a.slice()),
          0,
        ).at,
    ),
  ].map((f) => Float32Array.from(f.flat()));
  const homes = KINDS.map((k) => S.films.flatMap((f, i) => (f[1] === k ? [i] : [])));
  marks.unshift([0, 1 / 6, scored0]);
  live.map = {
    n,
    frames,
    tint: S.films.map((f) => LOOK[f[1]][1]),
    near,
    title: S.films.map((f) => f[0]),
    homes,
    names: KINDS.map(cap),
  };
  const at = (p) => marks.reduce((a, b) => (Math.abs(b[0] - p) < Math.abs(a[0] - p) ? b : a));
  let shown = -1;
  live.at = (p) => {
    if (p === shown) return;
    shown = p;
    const m = at(p);
    $('#hPass').textContent = p;
    $('#hSame').textContent = pct(m[1]);
    $('#hHit').textContent = pct(m[2]);
  };
  live.at(0);
  const note = $('#hNote').textContent;
  live.said = (c) => {
    $('#hNote').textContent =
      c === null
        ? note
        : `${S.films[c][0]}, ${S.films[c][1]}. Its closest: ${near[c]
            .slice(0, 4)
            .map((i) => S.films[i][0])
            .join(', ')}. Press it again to let go.`;
  };
  const acts = [
    ['Watch it learn', undefined],
    ['Before', 0],
    ['Halfway', 12],
    ['After 40 passes', 40],
  ];
  const draw = () =>
    $('#hActs').replaceChildren(
      ...acts.map(([t, v]) =>
        h(
          'button',
          {
            type: 'button',
            class: 'fx-act',
            'aria-pressed': String(live.hold === v),
            onclick: () => {
              live.hold = v;
              if (v === undefined) live.restart = true;
              else if (still()) live.at(v);
              draw();
            },
          },
          t,
        ),
      ),
    );
  if (still()) live.hold = 40;
  draw();
  heroReady();
}
let scored0 = 0.12;
async function begin() {
  const S = await ready;
  Y.deck = new PyRandom(4).shuffle(order(S).filter((_, i) => i < 150));
  for (const [t, r] of [
    ['Refund Shift', 5],
    ['Office Room', 4],
    ['Spare Mic', 4],
  ]) {
    const i = S.films.findIndex((f) => f[0] === t) + 1;
    if (i) {
      Y.stars.set(i, r);
      Y.deck = [i, ...Y.deck.filter((x) => x !== i)];
    }
  }
  Y.deck.push(...order(S).filter((i) => !Y.deck.includes(i)));
  seg(
    '#kinds',
    () => [['', 'All'], ...KINDS.map((k) => [k, cap(k)])],
    () => Y.kind,
    (k) => {
      Y.kind = k;
      Y.at = 0;
      wall(true);
    },
  );
  seg(
    '#by',
    () => ALL.map((m) => [m, NAME[m]]),
    () => Y.by,
    (m) => {
      Y.by = m;
      showTen();
    },
  );
  wall();
  mine();
  await showTen();
  const blind = split(S.d);
  scored0 = evaluate(MODELS.random(blind.train), blind.test, S.films.length, 10).hit;
  await hero();
  await useLog('sample');
}
begin();
onTheme(() => {
  if (L) shelves();
});
onResize($('#shelves'), () => {
  if (L) shelves();
});
