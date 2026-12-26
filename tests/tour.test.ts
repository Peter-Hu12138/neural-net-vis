import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { pointsData, type Data } from '../src/data/datasets';
import { Network, argmax } from '../src/nn/network';
import { Optimizer } from '../src/nn/optim';
import { Rng } from '../src/nn/rng';
import { ENGINE_LINES, excerpt } from '../src/tour/code';
import { bestLine, countRight, lineOf, weightsFor } from '../src/tour/line';
import { hashOf, stepIn } from '../src/tour/route';
import { CALM, FEW, LINE, MANY, XOR_BENT, XOR_FLAT, XOR_LINE, type Scene } from '../src/tour/scenes';

/** What a step claims must not depend on luck: every claim is checked from this many random starts. */
const STARTS = 16;

const share = (net: Network, x: ArrayLike<number>, y: Uint8Array): number => {
  let right = 0;
  for (let i = 0; i < y.length; i++) if (argmax(net.forward(Float32Array.of(x[2 * i], x[2 * i + 1]))) === y[i]) right++;
  return right / y.length;
};

/** Trains a scene as the page does: shuffled passes, batches, Adam. Reports at each of `at` examples. */
function run(scene: Scene, seed: number, at: number[]): { train: number; test: number; net: Network; weights: Float32Array[] }[] {
  const d = data(scene);
  const x = d.trainX as Float32Array;
  const net = new Network({ input: { c: 2, h: 1, w: 1 }, layers: scene.spec, classes: 2 }, seed);
  const opt = new Optimizer(net, scene.hyper.optimizer, scene.hyper.lr);
  const rng = new Rng(100 + seed);
  const n = d.trainY.length;
  const order = Int32Array.from({ length: n }, (_, i) => i);
  let cursor = n;
  let seen = 0;
  return at.map((goal) => {
    while (seen < goal) {
      if (cursor >= n) {
        rng.shuffle(order);
        cursor = 0;
      }
      const m = Math.min(scene.hyper.batchSize, n - cursor);
      net.zeroGrad();
      for (let k = 0; k < m; k++) {
        const i = order[cursor++];
        net.forward(x.subarray(2 * i, 2 * i + 2));
        net.backward(d.trainY[i]);
      }
      opt.lr = scene.hyper.lr * (scene.calm && seen >= scene.calm ? CALM : 1);
      opt.step(1 / m);
      seen += m;
    }
    return { train: share(net, d.trainX, d.trainY), test: share(net, d.testX, d.testY), net, weights: net.getWeights() };
  });
}
const cache = new Map<Scene, Data>();
function data(scene: Scene): Data {
  if (!cache.has(scene)) cache.set(scene, pointsData(scene.data, ['x1', 'x2']));
  return cache.get(scene)!;
}
const starts = Array.from({ length: STARTS }, (_, i) => i + 1);
const median = (v: number[]) => v.slice().sort((a, b) => a - b)[v.length >> 1];

describe('what the tour says is true from every random start', () => {
  it('step 1: one line separates the two clouds within ten seconds', () => {
    const r = starts.map((s) => run(LINE, s, [10 * LINE.pace])[0].test);
    expect(Math.min(...r)).toBeGreaterThan(0.98);
  });

  it('step 2: the same network never gets XOR, and no straight line can', () => {
    const d = data(XOR_LINE);
    const best = bestLine(d.testX, d.testY).right / d.testY.length;
    expect(best).toBeGreaterThan(0.65);
    expect(best).toBeLessThan(0.78);
    for (const s of starts) for (const r of run(XOR_LINE, s, [3000, 9000, XOR_LINE.rest])) {
      expect(r.test).toBeLessThanOrEqual(best);
      // …and what the network draws is indeed the line read off its weights.
      expect(countRight(lineOf(r.weights), d.testX, d.testY)).toBeCloseTo(r.test * d.testY.length, 6);
    }
  });

  it('step 3: six bent units are enough for XOR', () => {
    const r = starts.map((s) => run(XOR_BENT, s, [XOR_BENT.rest])[0].test);
    expect(Math.min(...r)).toBeGreaterThan(0.96);
  });

  it('step 3: without the bend, two layers are one line again', () => {
    const d = data(XOR_FLAT);
    const best = bestLine(d.testX, d.testY).right / d.testY.length;
    for (const s of starts) {
      const { net, test } = run(XOR_FLAT, s, [9000])[0];
      expect(test).toBeLessThanOrEqual(best);
      // W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂): one layer with these weights is the same network.
      const [W1, b1, W2, b2] = net.getWeights().map((a) => Array.from(a));
      const W = [0, 1].flatMap((j) => [0, 1].map((i) => b1.reduce((v, _, u) => v + W2[6 * j + u] * W1[2 * u + i], 0)));
      const b = [0, 1].map((j) => b1.reduce((v, bu, u) => v + W2[6 * j + u] * bu, b2[j]));
      const one = new Network({ input: { c: 2, h: 1, w: 1 }, layers: [], classes: 2 }, 1);
      one.setWeights([Float32Array.from(W), Float32Array.from(b)]);
      for (let i = 0; i < 20; i++) {
        const x = Float32Array.of(d.testX[2 * i], d.testX[2 * i + 1]);
        expect(one.forward(x)[0]).toBeCloseTo(net.forward(x)[0], 4);
      }
    }
  });

  it('step 5: 60 examples are learnt by heart, 600 are not', () => {
    const few = starts.map((s) => run(FEW, s, [FEW.rest])[0]);
    const many = starts.map((s) => run(MANY, s, [MANY.rest])[0]);
    expect(data(FEW).trainY.length).toBe(60);
    expect(data(MANY).trainY.length).toBe(600);
    // "Nearly every one of its 60 examples right, about one new point in five wrong."
    expect(Math.min(...few.map((r) => r.train))).toBeGreaterThan(0.93);
    expect(median(few.map((r) => r.test))).toBeGreaterThan(0.77);
    expect(median(few.map((r) => r.test))).toBeLessThan(0.84);
    expect(Math.min(...few.map((r) => r.train - r.test))).toBeGreaterThan(0.12);
    // Ten times the examples: the gap closes, and new points fare better, whatever the two starts.
    expect(Math.min(...many.map((r) => r.test))).toBeGreaterThan(Math.max(...few.map((r) => r.test)));
    expect(Math.max(...many.map((r) => Math.abs(r.train - r.test)))).toBeLessThan(0.04);
    expect(median(many.map((r) => r.test))).toBeGreaterThan(median(few.map((r) => r.test)) + 0.03);
  }, 30_000);

  it('the networks have as many weights as the text says', () => {
    const weights = (s: Scene) => new Network({ input: { c: 2, h: 1, w: 1 }, layers: s.spec, classes: 2 }, 1).paramCount;
    expect(weights(XOR_BENT)).toBe(32);
    expect(weights(FEW)).toBe(354);
    const net = (layer: Scene['spec'][number]) => new Network({ input: { c: 1, h: 28, w: 28 }, layers: [layer], classes: 10 }, 1).blocks[0];
    const count = (b: { W: Float32Array; b: Float32Array }) => b.W.length + b.b.length;
    expect(count(net({ kind: 'conv', filters: 8, kernel: 3, act: 'relu', pool: true }))).toBe(80);
    expect(count(net({ kind: 'dense', units: 8, act: 'relu' }))).toBe(6280);
  });
});

describe('the best straight line', () => {
  /** Every line through two points, nudged to either side of both: slow, and nothing better exists. */
  const slowly = (xy: number[], y: number[]) => {
    let best = 0;
    const n = y.length;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) {
      const t = Math.atan2(xy[2 * j + 1] - xy[2 * i + 1], xy[2 * j] - xy[2 * i]);
      for (const turn of [-1e-7, 1e-7]) for (const shift of [-1e-9, 1e-9]) {
        const [a, b] = [-Math.sin(t + turn), Math.cos(t + turn)];
        const c = -(a * xy[2 * i] + b * xy[2 * i + 1]) + shift;
        const right = countRight({ a, b, c }, xy, y);
        best = Math.max(best, right, n - right);
      }
    }
    return best;
  };

  it('is as good as an exhaustive search finds, and really gets that many right', () => {
    const rng = new Rng(3);
    for (let k = 0; k < 60; k++) {
      const n = 2 + (k % 24);
      const xy = Array.from({ length: 2 * n }, () => 2 * rng.next() - 1);
      const y = Array.from({ length: n }, () => (rng.next() < 0.5 ? 1 : 0));
      const line = bestLine(xy, y);
      expect(line.right, `case ${k}`).toBe(slowly(xy, y));
      expect(countRight(line, xy, y), `case ${k}`).toBe(line.right);
    }
  });

  it('is exact on the points of the tour, and quick', () => {
    const d = data(XOR_LINE);
    const t0 = performance.now();
    const line = bestLine(d.testX, d.testY);
    expect(performance.now() - t0).toBeLessThan(400);
    expect(countRight(line, d.testX, d.testY)).toBe(line.right);
  });

  it('can be handed to a network as weights, and read back', () => {
    const d = data(XOR_LINE);
    const line = bestLine(d.testX, d.testY);
    const net = new Network({ input: { c: 2, h: 1, w: 1 }, layers: [], classes: 2 }, 1);
    net.setWeights(weightsFor(line));
    expect(share(net, d.testX, d.testY)).toBeCloseTo(line.right / d.testY.length, 10);
    const back = lineOf(net.getWeights());
    expect(back.b / back.a).toBeCloseTo(line.b / line.a, 4);
    expect(back.c / back.a).toBeCloseTo(line.c / line.a, 4);
  });
});

describe('the code of a step', () => {
  it.each([
    ['src/nn/network.ts', 'tour-forward'],
    ['src/nn/network.ts', 'tour-backward'],
    ['src/nn/network.ts', 'tour-conv'],
    ['src/nn/activations.ts', 'tour-activate'],
    ['src/nn/optim.ts', 'tour-step'],
    ['src/train/trainer.ts', 'tour-train'],
    ['src/tour/line.ts', 'tour-best-line'],
  ] as const)('%s, %s: the file’s own lines, few enough to read', (file, name) => {
    const e = excerpt(file, name, '');
    const lines = readFileSync(file, 'utf8').split('\n').slice(e.from - 1, e.to);
    expect(e.text.split('\n').map((l) => l.trim())).toEqual(lines.map((l) => l.trim()));
    expect(e.text).not.toMatch(/#(end)?region/);
    expect(e.text[0]).toMatch(/\S/);
    expect(lines.length).toBeLessThanOrEqual(24);
  });

  it('says so when a region is missing', () => {
    expect(() => excerpt('src/nn/optim.ts', 'tour-nothing', '')).toThrow('no region');
  });

  it('counts the engine’s lines', () => {
    const files = ['activations', 'network', 'optim', 'rng', 'types'].map((f) => readFileSync(`src/nn/${f}.ts`, 'utf8').trimEnd().split('\n').length);
    expect(ENGINE_LINES).toBe(files.reduce((a, b) => a + b, 0));
  });
});

describe('the addresses of the tour', () => {
  it('name the seven steps, and nothing else', () => {
    expect([1, 7].map(hashOf)).toEqual(['#tour-1', '#tour-7']);
    for (let s = 1; s <= 7; s++) expect(stepIn(hashOf(s))).toBe(s);
    expect(stepIn('#tour')).toBe(1);
    for (const other of ['', '#', '#tour-0', '#tour-8', '#tour-12', '#tourism', '#draw', '#lab']) expect(stepIn(other)).toBeNull();
  });
});
