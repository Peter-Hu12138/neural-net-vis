import { Network, argmax } from '../nn/network';
import { Optimizer } from '../nn/optim';
import { Rng } from '../nn/rng';

/**
 * The network behind the wordmark. Two numbers go in, the position (u, v) of a dot, and out comes
 * the probability that the dot is ink. Trained on a picture of the word, it learns to draw it.
 * It runs on the same engine as the lab (src/nn): one hidden layer of ReLU units, softmax,
 * cross-entropy, Adam.
 *
 * A plain network on (u, v) draws blurry shapes: it is slow to learn anything that changes quickly
 * from one spot to the next. So the position first goes through sines and cosines of random
 * frequencies, as in "Fourier Features Let Networks Learn High Frequency Functions in Low
 * Dimensional Domains" (Tancik et al., 2020).
 */

/** What to draw: `ink[y · w + x]` is 1 where the picture has ink. The pixels are square. */
export interface Picture {
  w: number;
  h: number;
  ink: Uint8Array;
}

/** Random frequencies, hidden units, and the spread of the frequencies (half cycles across half the width). */
export const FREQS = 32;
export const HIDDEN = 32;
/** Weights and biases of the network. */
export const WEIGHTS = (2 * FREQS + 1) * HIDDEN + (HIDDEN + 1) * 2;
const SPREAD = 8;
const BATCH = 32;
/** Learning rate, and the smaller one for the finish: large steps keep shaking the letters' edges. */
const RATE = 0.01;
const FINE_RATE = 0.002;

export class LogoNet {
  readonly net: Network;
  private opt: Optimizer;
  private rng: Rng;
  private freq = new Float32Array(2 * FREQS);
  private pic: Picture;
  private x: Float32Array; // features of every pixel of the picture
  private order: Int32Array;
  private cursor = 0;
  /** Training examples used so far. */
  seen = 0;

  constructor(pic: Picture, seed = 1) {
    this.rng = new Rng(seed);
    for (let i = 0; i < this.freq.length; i++) this.freq[i] = Math.PI * SPREAD * this.rng.normal();
    this.net = new Network({ input: { c: 2 * FREQS, h: 1, w: 1 }, layers: [{ kind: 'dense', units: HIDDEN, act: 'relu' }], classes: 2 }, seed);
    this.opt = new Optimizer(this.net, 'adam', RATE);
    this.pic = pic;
    const n = pic.w * pic.h;
    this.x = this.features(
      Float32Array.from({ length: 2 * n }, (_, i) => (i % 2 ? (Math.floor((i >> 1) / pic.w) + 0.5) / pic.w : (((i >> 1) % pic.w) + 0.5) / pic.w)),
    );
    this.order = Int32Array.from({ length: n }, (_, i) => i);
    this.rng.shuffle(this.order);
  }

  /**
   * Network inputs for positions given as x, y pairs, both in units of the picture's width (so x
   * runs from 0 to 1 and y from 0 to height ÷ width).
   */
  features(xy: Float32Array): Float32Array {
    const n = xy.length / 2;
    const F = 2 * FREQS;
    const out = new Float32Array(n * F);
    for (let i = 0; i < n; i++) {
      const u = 2 * xy[2 * i] - 1;
      const v = 2 * xy[2 * i + 1] - this.pic.h / this.pic.w;
      for (let k = 0; k < FREQS; k++) {
        const a = this.freq[2 * k] * u + this.freq[2 * k + 1] * v;
        out[i * F + 2 * k] = Math.sin(a);
        out[i * F + 2 * k + 1] = Math.cos(a);
      }
    }
    return out;
  }

  /** From here on, take small steps. */
  settle(): void {
    this.opt.lr = FINE_RATE;
  }

  /** Trains on `batches` mini-batches of pixels, in shuffled passes over the picture. */
  train(batches: number): void {
    const F = 2 * FREQS;
    const n = this.order.length;
    for (let b = 0; b < batches; b++) {
      this.net.zeroGrad();
      const m = Math.min(BATCH, n - this.cursor);
      for (let k = 0; k < m; k++) {
        const i = this.order[this.cursor++];
        this.net.forward(this.x.subarray(i * F, (i + 1) * F));
        this.net.backward(this.pic.ink[i]);
      }
      this.opt.step(1 / m);
      this.seen += m;
      if (this.cursor >= n) {
        this.cursor = 0;
        this.rng.shuffle(this.order);
      }
    }
  }

  /** Probability of ink for positions [from, to) of a feature array made by features(). */
  ink(features: Float32Array, out: Float32Array, from = 0, to = out.length): void {
    const F = 2 * FREQS;
    for (let i = from; i < to; i++) out[i] = this.net.forward(features.subarray(i * F, (i + 1) * F))[1];
  }

  /** Share of the picture's pixels the network gets right, or of every so many of them. */
  accuracy(every = 1): number {
    const F = 2 * FREQS;
    const n = this.pic.ink.length;
    let ok = 0;
    for (let i = 0; i < n; i += every) if (argmax(this.net.forward(this.x.subarray(i * F, (i + 1) * F))) === this.pic.ink[i]) ok++;
    return ok / Math.ceil(n / every);
  }
}
