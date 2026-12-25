import type { Network } from '../nn/network';

/**
 * One weight and its loss: what training sees when it looks at a single weight. Everything here
 * can be measured by brute force (change the weight, run the whole batch, read the loss), which is
 * also how the gradients of backpropagation are checked.
 */

/** Examples to measure the loss on: inputs one after the other, already scaled, and their labels. */
export interface Batch {
  x: Float32Array;
  y: Uint8Array;
  n: number;
}

/** One number of the network: entry `i` of a block's weights, or of its biases. */
export interface WeightRef {
  block: number;
  bias: boolean;
  i: number;
}

const list = (net: Network, r: WeightRef): Float32Array => (r.bias ? net.blocks[r.block].b : net.blocks[r.block].W);

export const weightAt = (net: Network, r: WeightRef): number => list(net, r)[r.i];

export const setWeightAt = (net: Network, r: WeightRef, v: number): void => {
  list(net, r)[r.i] = v;
};

/** Every weight and bias, in the order of Network.getWeights(). */
export function allWeights(net: Network): WeightRef[] {
  return net.blocks.flatMap((b, block) => [
    ...Array.from(b.W, (_, i) => ({ block, bias: false, i })),
    ...Array.from(b.b, (_, i) => ({ block, bias: true, i })),
  ]);
}

/** Runs a measurement to its end in one go. */
export function finish<T>(g: Generator<unknown, T>): T {
  for (;;) {
    const r = g.next();
    if (r.done) return r.value;
  }
}

// The measurements below pause (yield) after every `every` examples, so a page can spread a long one
// over many frames. While one is paused its network holds a changed weight: give it a copy.

/** Mean cross-entropy loss over the batch: the number that training lowers. */
export function* lossSliced(net: Network, batch: Batch, every = Infinity): Generator<void, number> {
  const F = net.inputSize;
  let sum = 0;
  for (let k = 0; k < batch.n; k++) {
    net.forward(batch.x.subarray(k * F, (k + 1) * F));
    sum += net.loss(batch.y[k]);
    if ((k + 1) % every === 0) yield;
  }
  return sum / batch.n;
}

export const batchLoss = (net: Network, batch: Batch): number => finish(lossSliced(net, batch));

/**
 * The slope of the mean loss for every weight, by backpropagation. Same layout as getWeights():
 * [W₀, b₀, W₁, b₁, …].
 */
export function* gradientSliced(net: Network, batch: Batch, every = Infinity): Generator<void, Float32Array[]> {
  const F = net.inputSize;
  net.zeroGrad();
  for (let k = 0; k < batch.n; k++) {
    net.forward(batch.x.subarray(k * F, (k + 1) * F));
    net.backward(batch.y[k]);
    if ((k + 1) % every === 0) yield;
  }
  const mean = (g: Float32Array) => g.map((v) => v / batch.n);
  const out = net.blocks.flatMap((b) => [mean(b.gW), mean(b.gb)]);
  net.zeroGrad();
  return out;
}

export const batchGradient = (net: Network, batch: Batch): Float32Array[] => finish(gradientSliced(net, batch));

export const slopeOf = (grads: Float32Array[], r: WeightRef): number => grads[2 * r.block + (r.bias ? 1 : 0)][r.i];

/**
 * How far to nudge a weight when measuring its slope. Weights are 32-bit numbers, so a tiny nudge
 * drowns in rounding and a large one bends with the curve; around 0.003 both errors are smallest.
 */
export const NUDGE = 0.003;

/** The same slope without backpropagation: nudge the weight both ways and measure the loss twice. */
export function* slopeSliced(net: Network, batch: Batch, r: WeightRef, every = Infinity, nudge = NUDGE): Generator<void, number> {
  const w = weightAt(net, r);
  // Read each nudged value back: as a 32-bit number it is not exactly w ± nudge.
  setWeightAt(net, r, w + nudge);
  const hi = weightAt(net, r);
  const up = yield* lossSliced(net, batch, every);
  setWeightAt(net, r, w - nudge);
  const lo = weightAt(net, r);
  const down = yield* lossSliced(net, batch, every);
  setWeightAt(net, r, w);
  return (up - down) / (hi - lo);
}

export const measuredSlope = (net: Network, batch: Batch, r: WeightRef): number => finish(slopeSliced(net, batch, r));

/** The loss for each value of one weight, all others held still. Yields how many are measured. */
export function* lossCurve(net: Network, batch: Batch, r: WeightRef, values: ArrayLike<number>, out: Float64Array, every = Infinity): Generator<number, void> {
  const w = weightAt(net, r);
  for (let k = 0; k < values.length; k++) {
    setWeightAt(net, r, values[k]);
    const g = lossSliced(net, batch, every);
    let s = g.next();
    for (; !s.done; s = g.next()) yield k;
    out[k] = s.value;
    yield k + 1;
  }
  setWeightAt(net, r, w);
}

export interface SlopeCheck {
  ref: WeightRef;
  backprop: number;
  measured: number;
}

/** Checks backpropagation against measurement, weight by weight. */
export function* checkSlopes(net: Network, batch: Batch, refs: WeightRef[], every = Infinity): Generator<void, SlopeCheck[]> {
  const g = yield* gradientSliced(net, batch, every);
  const out: SlopeCheck[] = [];
  for (const ref of refs) {
    out.push({ ref, backprop: slopeOf(g, ref), measured: yield* slopeSliced(net, batch, ref, every) });
    yield;
  }
  return out;
}

export const largestDifference = (checks: SlopeCheck[]): number => checks.reduce((m, c) => Math.max(m, Math.abs(c.backprop - c.measured)), 0);

/** The weight the network leans on most: set to zero, it raises the loss more than any other. */
export function* heaviest(net: Network, batch: Batch, refs: WeightRef[], every = Infinity): Generator<void, { ref: WeightRef; rise: number }> {
  const base = yield* lossSliced(net, batch, every);
  const best = { ref: refs[0], rise: -Infinity };
  for (const ref of refs) {
    const w = weightAt(net, ref);
    setWeightAt(net, ref, 0);
    const rise = (yield* lossSliced(net, batch, every)) - base;
    setWeightAt(net, ref, w);
    if (rise > best.rise) Object.assign(best, { ref, rise });
    yield;
  }
  return best;
}

/** Reads the loss off a measured curve (values ascending), in a straight line between two values. */
export function onCurve(values: ArrayLike<number>, losses: ArrayLike<number>, w: number): number {
  const n = values.length;
  if (w <= values[0]) return losses[0];
  if (w >= values[n - 1]) return losses[n - 1];
  let k = 1;
  while (values[k] < w) k++;
  const t = (w - values[k - 1]) / (values[k] - values[k - 1]);
  return losses[k - 1] + t * (losses[k] - losses[k - 1]);
}

/** Where a measured curve is lowest. */
export function floorOf(values: ArrayLike<number>, losses: ArrayLike<number>): { w: number; loss: number; k: number } {
  let k = 0;
  for (let i = 1; i < losses.length; i++) if (losses[i] < losses[k]) k = i;
  return { w: values[k], loss: losses[k], k };
}

/** Rounds up to 1, 2, 4, 5 or 8 times a power of ten. */
export function niceRange(v: number): number {
  const e = Math.floor(Math.log10(v));
  // Dividing by a power of ten, unlike multiplying by 0.1, gives 0.5 and not 0.5000000000000001.
  const at = (m: number) => (e < 0 ? m / Math.pow(10, -e) : m * Math.pow(10, e));
  for (const m of [1, 2, 4, 5, 8]) if (at(m) >= v * (1 - 1e-9)) return at(m);
  return at(10);
}

/** Steps that count as a walk to the floor of the valley. */
const WALK = 8;

/**
 * Three learning rates that behave differently on the way from `from` to the floor of a measured
 * curve: a crawl, a walk and a leap past it. The walk is found by trying: the smallest of …, 0.3,
 * 3, 30, … whose steps cover 95% of the descent within eight. A tenth of it crawls. Ten times it
 * leaps: the walk's first step already covers an eighth of the way or more, so ten of them land
 * beyond the floor.
 */
export function valleyRates(values: ArrayLike<number>, losses: ArrayLike<number>, from: number): [number, number, number] {
  const n = values.length;
  const f = floorOf(values, losses);
  let start = from;
  // Already at the floor: judge the way down from the higher end instead.
  if (onCurve(values, losses, start) - f.loss < 0.05 * (Math.max(losses[0], losses[n - 1]) - f.loss)) start = values[losses[0] > losses[n - 1] ? 0 : n - 1];
  const height = onCurve(values, losses, start) - f.loss;
  const cell = values[1] - values[0];
  const slope = (w: number) => (onCurve(values, losses, w + cell) - onCurve(values, losses, w - cell)) / (2 * cell);
  let walk = 3;
  for (let k = -4; k <= 6; k++) {
    const rate = Number((3 * Math.pow(10, k)).toPrecision(1));
    let w = start;
    let there = false;
    for (let s = 0; s < WALK && !there; s++) {
      w = Math.max(values[0], Math.min(values[n - 1], w - rate * slope(w)));
      there = onCurve(values, losses, w) - f.loss < 0.05 * height;
    }
    if (there) {
      walk = rate;
      break;
    }
  }
  const one = (v: number) => Number(v.toPrecision(1));
  return [one(walk / 10), walk, one(walk * 10)];
}
