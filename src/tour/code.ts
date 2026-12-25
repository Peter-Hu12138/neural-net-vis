import activations from '../nn/activations.ts?raw';
import network from '../nn/network.ts?raw';
import optim from '../nn/optim.ts?raw';
import rng from '../nn/rng.ts?raw';
import types from '../nn/types.ts?raw';
import trainer from '../train/trainer.ts?raw';
import line from './line.ts?raw';

/** The lines of the page's own source behind each step, cut out of the files between their markers. */

const FILES = {
  'src/nn/activations.ts': activations,
  'src/nn/network.ts': network,
  'src/nn/optim.ts': optim,
  'src/train/trainer.ts': trainer,
  'src/tour/line.ts': line,
};

export interface Excerpt {
  file: keyof typeof FILES;
  /** Line numbers in the file, counted from 1. */
  from: number;
  to: number;
  text: string;
  /** What to look at. */
  note: string;
}

/** The lines between `// #region name` and the next `// #endregion`, without their common indent. */
export function excerpt(file: keyof typeof FILES, name: string, note: string): Excerpt {
  const lines = FILES[file].split('\n');
  const start = lines.findIndex((l) => l.trim() === `// #region ${name}`) + 1;
  const end = lines.findIndex((l, i) => i >= start && l.trim() === '// #endregion');
  if (!start || end < 0) throw new Error(`${file} has no region ${name}`);
  const cut = lines.slice(start, end);
  const indent = Math.min(...cut.filter((l) => l.trim()).map((l) => l.length - l.trimStart().length));
  return { file, from: start + 1, to: end, text: cut.map((l) => l.slice(indent)).join('\n'), note };
}

/** Lines of the whole engine: layers, activations, loss, gradients, optimisers, random numbers. */
export const ENGINE_LINES = [activations, network, optim, rng, types].reduce((n, s) => n + s.trimEnd().split('\n').length, 0);
