import type { SyntheticConfig } from '../data/synthetic';
import type { Act, Hyper, LayerSpec } from '../nn/types';

/**
 * What each step of the tour trains: data, network and settings. tests/tour.test.ts trains the
 * same scenes from many random starts and checks what the steps say about them.
 */
export interface Scene {
  data: SyntheticConfig;
  spec: LayerSpec[];
  hyper: Hyper;
  /** Training examples per second: slow enough to watch. */
  pace: number;
  /** Examples after which the training rests. */
  rest: number;
}

const dense = (act: Act, ...units: number[]): LayerSpec[] => units.map((u) => ({ kind: 'dense', units: u, act }));
const adam = (lr: number): Hyper => ({ optimizer: 'adam', lr, batchSize: 10 });

/** The cover: two interlocked spirals, three layers of sixteen units. */
export const SPIRAL: Scene = {
  data: { id: 'spiral', count: 1000, noise: 0.05, trainRatio: 0.5, seed: 1 },
  spec: dense('leaky', 16, 16, 16),
  hyper: adam(0.01),
  pace: 2500,
  rest: 30_000,
};

/** Step 1: two clouds of points, no hidden layer. */
export const LINE: Scene = {
  data: { id: 'gauss', count: 600, noise: 0.1, trainRatio: 0.5, seed: 1 },
  spec: [],
  hyper: adam(0.03),
  pace: 220,
  rest: 6_000,
};

/** Step 2: the same network on XOR. */
export const XOR_LINE: Scene = { ...LINE, data: { ...LINE.data, id: 'xor' }, pace: 900, rest: 18_000 };

/** Step 3: a hidden layer of six units, with its activation function or without one. */
export const XOR_BENT: Scene = { ...XOR_LINE, spec: dense('tanh', 6), rest: 18_000 };
export const XOR_FLAT: Scene = { ...XOR_BENT, spec: dense('linear', 6) };

/** Step 5: a network with far more weights than examples, then the same one with ten times as many. */
export const FEW: Scene = {
  data: { id: 'circle', count: 600, noise: 0.7, trainRatio: 0.1, seed: 1 },
  spec: dense('tanh', 16, 16),
  hyper: adam(0.03),
  pace: 2000,
  rest: 15_000,
};
export const MANY: Scene = { ...FEW, data: { ...FEW.data, count: 2000, trainRatio: 0.3 } };
