import { generate } from '../data/synthetic';
import { Network, argmax } from '../nn/network';
import { Optimizer } from '../nn/optim';
import { Rng } from '../nn/rng';

/**
 * The network on the front page. The position of a spot goes in, and out comes how sure the network
 * is that the spot belongs to the red spiral. It runs on the lab's own engine (src/nn): three hidden
 * layers of sixteen leaky ReLU units, softmax, cross-entropy, Adam.
 */

/** Two interlocked spirals: 500 points to learn from, and 500 new ones to be tested on. */
export const POINTS = generate({ id: 'spiral', count: 1000, noise: 0.05, trainRatio: 0.5, seed: 1 });
/** The spiral that is printed in red. */
export const RED = 1;

const BATCH = 10;
/** Of the ten examples in a batch, this many are the reader's own, once there are any. */
const YOURS = 3;

export class Spirals {
  readonly net: Network;
  private opt: Optimizer;
  private rng: Rng;
  private order: Int32Array;
  private cursor = 0;
  private spot = new Float32Array(2);
  private yours: { x: number; y: number; cls: number }[] = [];
  /** Training examples used so far. */
  seen = 0;

  constructor(seed: number) {
    const hidden = Array.from({ length: 3 }, () => ({ kind: 'dense' as const, units: 16, act: 'leaky' as const }));
    this.net = new Network({ input: { c: 2, h: 1, w: 1 }, layers: hidden, classes: 2 }, seed);
    this.opt = new Optimizer(this.net, 'adam', 0.01);
    this.rng = new Rng(seed + 1);
    this.order = Int32Array.from(POINTS.train.labels, (_, i) => i);
    this.rng.shuffle(this.order);
  }

  /** One more example, from the reader: this spot is red, or it is not. */
  add(x: number, y: number, red: boolean): void {
    this.yours.push({ x, y, cls: red ? RED : 1 - RED });
  }

  /** One step of training: ten examples, forward and backward, then the update. */
  learn(): void {
    const { net, yours, spot } = this;
    const { coords, labels } = POINTS.train;
    net.zeroGrad();
    for (let k = 0; k < BATCH; k++) {
      if (k < YOURS && yours.length) {
        const p = yours[Math.floor(this.rng.next() * yours.length)];
        spot[0] = p.x;
        spot[1] = p.y;
        net.forward(spot);
        net.backward(p.cls);
        continue;
      }
      if (this.cursor === this.order.length) {
        this.cursor = 0;
        this.rng.shuffle(this.order);
      }
      const i = this.order[this.cursor++];
      net.forward(coords.subarray(2 * i, 2 * i + 2));
      net.backward(labels[i]);
    }
    this.opt.step(1 / BATCH);
    this.seen += BATCH;
  }

  /** How sure the network is of red, 0 to 1, at spots [from, to) of a list of x, y pairs. */
  look(spots: Float32Array, sure: Float32Array, from = 0, to = sure.length): void {
    for (let i = from; i < to; i++) sure[i] = this.net.forward(spots.subarray(2 * i, 2 * i + 2))[RED];
  }

  /** Share of the 500 new points it gets right. */
  right(): number {
    const { coords, labels } = POINTS.test;
    let ok = 0;
    for (let i = 0; i < labels.length; i++) if (argmax(this.net.forward(coords.subarray(2 * i, 2 * i + 2))) === labels[i]) ok++;
    return ok / labels.length;
  }

  /** How many of the reader's points it gets right. */
  agrees(): number {
    return this.yours.filter((p) => argmax(this.net.forward(Float32Array.of(p.x, p.y))) === p.cls).length;
  }
}
