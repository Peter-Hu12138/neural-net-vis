import { describe, expect, it } from 'vitest';
import { allWeights, batchGradient, batchLoss, checkSlopes, finish, floorOf, gradientSliced, heaviest, largestDifference, lossCurve, lossSliced, measuredSlope, niceRange, onCurve, setWeightAt, slopeOf, slopeSliced, valleyRates, weightAt, type Batch, type WeightRef } from '../src/analysis/valley';
import { pointsData } from '../src/data/datasets';
import { Network } from '../src/nn/network';
import { Optimizer } from '../src/nn/optim';
import { Rng } from '../src/nn/rng';
import type { Act, LayerSpec } from '../src/nn/types';

const xor = pointsData({ id: 'xor', count: 600, noise: 0.1, trainRatio: 0.5, seed: 1 }, ['x1', 'x2']);
const batch: Batch = { x: xor.trainX as Float32Array, y: xor.trainY, n: xor.trainY.length };

/** A network trained on XOR the way the tour does it: 6 units, Adam 0.03, batches of 10. */
function trained(seed: number, act: Act = 'tanh', units = 6, epochs = 40): Network {
  const net = new Network({ input: { c: 2, h: 1, w: 1 }, layers: [{ kind: 'dense', units, act }], classes: 2 }, seed);
  const opt = new Optimizer(net, 'adam', 0.03);
  const rng = new Rng(9);
  const order = Int32Array.from({ length: batch.n }, (_, i) => i);
  for (let e = 0; e < epochs; e++) {
    rng.shuffle(order);
    for (let c = 0; c < batch.n; c += 10) {
      net.zeroGrad();
      for (let k = c; k < c + 10; k++) {
        net.forward(batch.x.subarray(2 * order[k], 2 * order[k] + 2));
        net.backward(batch.y[order[k]]);
      }
      opt.step(0.1);
    }
  }
  return net;
}

const curve = (net: Network, r: WeightRef, R = 8, n = 81) => {
  const v = Float64Array.from({ length: n }, (_, k) => -R + (2 * R * k) / (n - 1));
  const l = new Float64Array(n);
  finish(lossCurve(net, batch, r, v, l));
  return { v, l };
};

const heavy = (net: Network) => finish(heaviest(net, batch, allWeights(net).filter((r) => r.block === 0 && !r.bias)));

describe('slopes: backpropagation against measurement', () => {
  it.each<[string, LayerSpec[]]>([
    ['no hidden layer', []],
    ['tanh', [{ kind: 'dense', units: 6, act: 'tanh' }]],
    ['two sigmoid layers', [{ kind: 'dense', units: 8, act: 'sigmoid' }, { kind: 'dense', units: 8, act: 'sigmoid' }]],
  ])('agree on every weight to better than 0.00001 (%s)', (_, layers) => {
    for (const seed of [1, 2, 3]) {
      const net = new Network({ input: { c: 2, h: 1, w: 1 }, layers, classes: 2 }, seed);
      const out = finish(checkSlopes(net, batch, allWeights(net)));
      expect(out.length).toBe(net.paramCount);
      expect(largestDifference(out)).toBeLessThan(1e-5);
      // Not because everything is zero (a line on XOR has little slope to follow: that is its problem).
      expect(Math.max(...out.map((c) => Math.abs(c.measured)))).toBeGreaterThan(1e-3);
    }
  });

  it('agree on a convolutional network and images too', () => {
    const net = new Network({ input: { c: 1, h: 8, w: 8 }, layers: [{ kind: 'conv', filters: 3, kernel: 3, act: 'tanh', pool: true }, { kind: 'dense', units: 5, act: 'tanh' }], classes: 3 }, 4);
    const rng = new Rng(1);
    const b: Batch = { x: Float32Array.from({ length: 12 * 64 }, () => rng.next()), y: Uint8Array.from({ length: 12 }, (_, i) => i % 3), n: 12 };
    const out = finish(checkSlopes(net, b, allWeights(net)));
    expect(out.length).toBe(net.paramCount);
    // Max-pooling has kinks where the winner of a window changes; a nudge rarely crosses one.
    out.sort((p, q) => Math.abs(p.backprop - p.measured) - Math.abs(q.backprop - q.measured));
    expect(Math.abs(out[Math.floor(0.95 * out.length)].backprop - out[Math.floor(0.95 * out.length)].measured)).toBeLessThan(1e-4);
  });

  it('would catch a wrong gradient', () => {
    const net = trained(1, 'tanh', 6, 3);
    const g = batchGradient(net, batch);
    const r = heavy(net).ref;
    expect(measuredSlope(net, batch, r)).toBeCloseTo(slopeOf(g, r), 5);
    expect(Math.abs(measuredSlope(net, batch, r) - 1.1 * slopeOf(g, r))).toBeGreaterThan(1e-5);
  });

  it('leave the network exactly as it was', () => {
    const net = trained(2);
    const before = net.getWeights();
    const r = heavy(net).ref;
    curve(net, r);
    measuredSlope(net, batch, r);
    finish(checkSlopes(net, batch, allWeights(net)));
    batchGradient(net, batch);
    expect(net.getWeights()).toEqual(before);
    expect(net.blocks.every((b) => b.gW.every((v) => v === 0))).toBe(true);
  });
});

describe('the valley of one weight', () => {
  it('is the real loss: the curve passes through the loss the network has', () => {
    const net = trained(1);
    const r = heavy(net).ref;
    const { v, l } = curve(net, r, 8, 161);
    expect(onCurve(v, l, weightAt(net, r))).toBeCloseTo(batchLoss(net, batch), 2);
  });

  // What step 4 of the tour shows, for thirty different random starts.
  it('has the trained weight at its floor, and wiping that weight breaks the network (30 starts)', () => {
    for (let seed = 1; seed <= 30; seed++) {
      const net = trained(seed);
      const base = batchLoss(net, batch);
      const { ref, rise } = heavy(net);
      expect(base, `seed ${seed}`).toBeLessThan(0.12);
      expect(rise, `seed ${seed}`).toBeGreaterThan(0.2);
      const { v, l } = curve(net, ref);
      expect(Math.abs(floorOf(v, l).w - weightAt(net, ref)), `seed ${seed}`).toBeLessThan(1.6);
    }
  });

  it('is walked down in a few steps at the middle rate, slowly at the small one, and leapt across at the large one', () => {
    for (let seed = 1; seed <= 30; seed++) {
      const net = trained(seed);
      const { ref } = heavy(net);
      const home = weightAt(net, ref);
      const { v, l } = curve(net, ref);
      const floor = floorOf(v, l).loss;
      const start = (setWeightAt(net, ref, 0), batchLoss(net, batch));
      const [slow, walk, leap] = valleyRates(v, l, 0);
      expect([slow, walk, leap], `seed ${seed}`).toEqual([walk / 10, walk, walk * 10].map((x) => Number(x.toPrecision(1))));
      const descend = (rate: number, steps: number) => {
        setWeightAt(net, ref, 0);
        const path = [0];
        for (let s = 0; s < steps; s++) {
          setWeightAt(net, ref, weightAt(net, ref) - rate * slopeOf(batchGradient(net, batch), ref));
          path.push(weightAt(net, ref));
        }
        return { path, loss: batchLoss(net, batch) };
      };
      // Nine tenths of the way down within 8 steps…
      expect(descend(walk, 8).loss - floor, `seed ${seed} at ${walk}`).toBeLessThan(0.1 * (start - floor));
      // …while a tenth of the rate is still well up the slope…
      expect(descend(slow, 8).loss - floor, `seed ${seed} at ${slow}`).toBeGreaterThan(0.4 * (start - floor));
      // …and ten times the rate lands beyond the trained value at once.
      const first = descend(leap, 1).path[1];
      expect(Math.abs(first), `seed ${seed} at ${leap}`).toBeGreaterThan(1.1 * Math.abs(home));
    }
  });
});

describe('measuring in slices', () => {
  it('gives the same numbers however often it pauses', () => {
    const net = trained(3, 'tanh', 6, 4);
    const r = heavy(net).ref;
    const count = (g: Generator<unknown>) => {
      let n = 0;
      while (!g.next().done) n++;
      return n;
    };
    for (const every of [1, 7, 1000]) {
      expect(finish(lossSliced(net, batch, every))).toBe(batchLoss(net, batch));
      expect(finish(slopeSliced(net, batch, r, every))).toBe(measuredSlope(net, batch, r));
      expect(finish(gradientSliced(net, batch, every))).toEqual(batchGradient(net, batch));
      expect(finish(heaviest(net, batch, allWeights(net), every))).toEqual(finish(heaviest(net, batch, allWeights(net))));
      expect(count(lossSliced(net, batch, every))).toBe(Math.floor(batch.n / every));
    }
  });

  it('counts the values of a curve as they are measured', () => {
    const net = trained(3, 'tanh', 6, 2);
    const l = new Float64Array(3).fill(NaN);
    const seen: number[] = [];
    for (const k of lossCurve(net, batch, heavy(net).ref, [-1, 0, 1], l, 100)) {
      seen.push(k);
      expect(l.filter((v) => !Number.isNaN(v)).length).toBe(k);
    }
    expect(seen).toEqual([0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3]);
  });
});

describe('small helpers', () => {
  it('finds a walking pace for valleys of any scale, from either side', () => {
    const v = Float64Array.from({ length: 81 }, (_, k) => -8 + 0.2 * k);
    const bowl = (c: number, h: number) => v.map((w) => 0.1 + (h / 2) * (w - c) ** 2);
    // A parabola of curvature h is reached in one step at rate 1 / h; the walk stays below 2 / h.
    for (const h of [0.02, 0.1, 1, 7]) for (const c of [-3, 2.4]) {
      const [slow, walk, leap] = valleyRates(v, bowl(c, h), 0);
      expect(walk * h, `h ${h}`).toBeLessThan(2);
      expect(walk * h, `h ${h}`).toBeGreaterThan(0.15);
      expect(leap / slow).toBeCloseTo(100, 6);
    }
    // Starting on the floor itself, it is judged from the higher end.
    expect(valleyRates(v, bowl(0, 1), 0)).toEqual(valleyRates(v, bowl(0, 1), 8));
  });

  it('reads between two measured values and clamps outside', () => {
    expect(onCurve([0, 1, 2], [4, 2, 6], 0.5)).toBe(3);
    expect(onCurve([0, 1, 2], [4, 2, 6], 1.25)).toBe(3);
    expect(onCurve([0, 1, 2], [4, 2, 6], -3)).toBe(4);
    expect(onCurve([0, 1, 2], [4, 2, 6], 9)).toBe(6);
    expect(floorOf([0, 1, 2], [4, 2, 6])).toEqual({ w: 1, loss: 2, k: 1 });
  });
  it('rounds plot ranges up to friendly numbers', () => {
    expect([0.31, 0.5, 1, 3, 6.1, 9].map(niceRange)).toEqual([0.4, 0.5, 1, 4, 8, 10]);
  });
});
