// The demo's recommenders against the Python package, on the project's own log. Run with: node --test tests/web/*.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import {
  MODELS,
  PyRandom,
  catalogue,
  evaluate,
  flatten,
  grade,
  itemKnn,
  novelty,
  people,
  popularity,
  readLog,
  split,
} from '../../docs/recs.js';

const read = (p) => readFileSync(new URL(p, import.meta.url), 'utf8');
const want = JSON.parse(read('./expected.json'));
const j = JSON.parse(read('../../docs/data/films.json'));
const log = { users: j.users, items: j.items, ratings: j.ratings.map((r) => r / 10) };
const close = (a, b, why, by = 1e-9) =>
  assert.ok(Math.abs(a - b) <= by * Math.max(1, Math.abs(b)), `${why}: ${a} is not ${b}`);
const { train, test: hidden } = split(log);
const models = {};

test('the seeded random numbers are Python’s', () => {
  const r = new PyRandom(13);
  const w = want['random numbers'];
  w.gauss.forEach((v, i) => close(r.gauss(0, 0.1), v, `gauss ${i}`, 1e-12));
  assert.deepEqual(
    w.below.map(() => r.below(300)),
    w.below,
  );
  assert.deepEqual(r.shuffle(Array.from({ length: 12 }, (_, i) => i)), w.shuffle);
});
for (const name of Object.keys(MODELS))
  test(`${name}: the same pages and scores as Python`, () => {
    const w = want[name];
    const m = (models[name] = MODELS[name](train));
    const s = evaluate(m, hidden, catalogue(log).length, 10);
    for (const [k, v] of Object.entries(w.scores)) close(s[k], v, k);
    for (const [u, page] of Object.entries(w.pages)) assert.deepEqual(m.recommend(Number(u), 10), page, `person ${u}`);
    w.losses?.forEach((v, i) => close(m.losses[i], v, `loss ${i}`, 1e-7));
    for (const [i, list] of Object.entries(w.near || {}))
      list.forEach(([n, v], k) => {
        assert.equal(m.near.get(Number(i))[k][0], n);
        close(m.near.get(Number(i))[k][1], v, `near ${i}`);
      });
  });
test('guessing stars ranks worse than luck, and the ranking loss fixes it', () => {
  const s = (n) => evaluate(models[n], hidden, 300, 10).ndcg;
  assert.ok(s('matrix factorisation') < s('random'));
  assert.ok(s('bpr') > 10 * s('matrix factorisation'));
});
test('the split is by time, and no page repeats what someone has seen', () => {
  const last = new Map();
  log.users.forEach((u, i) => last.set(u, [...(last.get(u) || []), log.items[i]]));
  for (const [u, s] of hidden) assert.deepEqual([...s], last.get(u).slice(-3));
  assert.equal(people(log).length, 500);
  const seen = new Map();
  train.users.forEach((u, i) => seen.set(u, (seen.get(u) || new Set()).add(train.items[i])));
  for (const m of Object.values(models))
    for (let u = 1; u <= 40; u++) assert.ok(m.recommend(u, 20).every((i) => !seen.get(u).has(i)));
  const r = split(log, 3, 5, new PyRandom(1));
  assert.ok(
    evaluate(MODELS['item-knn'](r.train), r.test, 300).ndcg > 1.4 * want['item-knn'].scores.ndcg,
    'hiding random films flatters the model',
  );
});
test('caution pushes small crowds down, and every pick can say why', () => {
  const raw = itemKnn(train, { shrinkage: 0 });
  const m = models['item-knn'];
  const top = (k) => Math.max(...[...k.near.values()].map((l) => l[0][1]));
  assert.ok(top(m) < top(raw));
  const [a, l] = [...raw.near][5];
  close(raw.alike(a, l[0][0], 20), (l[0][1] * raw.both(a, l[0][0])) / (raw.both(a, l[0][0]) + 20), 'shrunk');
  const h = m.history.get(42);
  const pick = m.recommend(42, 1)[0];
  close(
    m.why(h, pick).reduce((s, w) => s + w[1], 0),
    m.scores(h).get(pick),
    'reasons add up',
  );
});
test('scores on a page worked out by hand, and a cloud that keeps the genres apart', () => {
  const g = grade([1, 2, 3, 4], new Set([2, 9]), 4);
  close(g.precision, 0.25, 'p');
  close(g.recall, 0.5, 'r');
  close(g.map, 0.25, 'map');
  close(g.ndcg, 1 / Math.log2(3) / (1 + 1 / Math.log2(3)), 'ndcg');
  close(novelty([[1]], new Map([[1, 2]]), 8), 2, 'bits');
  assert.equal(popularity(log).size, 300);
  const { at } = flatten(models.bpr);
  assert.equal(at.length, 300);
  let same = 0;
  at.forEach((p, i) => {
    const n = at
      .map((q, k) => [Math.hypot(...p.map((v, x) => v - q[x])), k])
      .sort((a, b) => a[0] - b[0])
      .slice(1, 6);
    same += n.filter(([, k]) => j.films[k][1] === j.films[i][1]).length / 5;
  });
  assert.ok(same / 300 > 0.8, 'neighbours share a genre the model never saw');
});
test('a visitor’s own log: names, dates, repeats, and clear refusals', () => {
  const rows = [];
  for (let u = 0; u < 12; u++)
    for (let k = 0; k < 9; k++)
      rows.push(`Person ${u};"Thing ${(u * 5 + k) % 24}; big";2025-01-${String(28 - k).padStart(2, '0')}`);
  const l = readLog(`Customer;Product name;Date\n${rows.join('\n')}\n${rows[0]}\n`);
  assert.deepEqual([l.names.length, l.items.length, l.d.users.length, l.dated], [12, 24, 108, true]);
  const first = l.d.users[0];
  const mine = l.d.items.filter((_, i) => l.d.users[i] === first).map((i) => l.items[i - 1]);
  const u = Number(l.names[first - 1].split(' ')[1]);
  assert.equal(mine[0], `Thing ${(u * 5 + 8) % 24}; big`, 'oldest first');
  assert.equal(split(l.d).test.size, 12);
  assert.throws(() => readLog('a,b\n1,2\n'), /column for who/);
  assert.throws(() => readLog('x'), /no rows/);
  assert.throws(
    () => readLog(`user_id,item_id\n${Array.from({ length: 30 }, (_, i) => `1,${i}`).join('\n')}`),
    /at least 10 people/,
  );
});
