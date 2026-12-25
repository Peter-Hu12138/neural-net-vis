/**
 * Straight lines through two-class points: the line a network without hidden layers draws, and the
 * best line there is. Step 2 of the tour uses both to show that XOR is not a matter of patience.
 */

/** The line a·x₁ + b·x₂ + c = 0. Class 1 is on the side where the sum is positive. */
export interface Line {
  a: number;
  b: number;
  c: number;
}

const above = (l: Line, x1: number, x2: number): boolean => l.a * x1 + l.b * x2 + l.c > 0;

/** How many points a line puts on the side of their class. `xy` holds x₁, x₂ point after point. */
export function countRight(l: Line, xy: ArrayLike<number>, y: ArrayLike<number>): number {
  let right = 0;
  for (let i = 0; i < y.length; i++) if (above(l, xy[2 * i], xy[2 * i + 1]) === (y[i] === 1)) right++;
  return right;
}

/**
 * The best of all straight lines: no other gets more of these points right. Any line can be shifted
 * until it touches a point without changing sides with the others, so it is enough to turn a line
 * around every point in turn and count what it separates between one neighbour and the next.
 */
export function bestLine(xy: ArrayLike<number>, y: ArrayLike<number>): Line & { right: number } {
  const n = y.length;
  const best = { a: 1, b: 0, c: 0, right: -1 };
  // #region tour-best-line
  for (let p = 0; p < n; p++) {
    // The angle at which the turning line meets each other point, and which side it starts on.
    const others = [];
    let right = 0;
    for (let i = 0; i < n; i++) {
      if (i === p) continue;
      const angle = Math.atan2(xy[2 * i + 1] - xy[2 * p + 1], xy[2 * i] - xy[2 * p]);
      const left = angle > 0;
      if (left === (y[i] === 1)) right++;
      others.push({ i, left, turn: left ? angle : angle + Math.PI });
    }
    others.sort((s, t) => s.turn - t.turn);
    for (let k = 0; k <= others.length; k++) {
      // Between two neighbours nothing changes sides. Point p itself always lands right.
      const score = Math.max(right, others.length - right) + 1;
      if (score > best.right) Object.assign(best, lineAt(p, others, k, right), { right: score });
      const o = others[k];
      if (o) right += o.left === (y[o.i] === 1) ? -1 : 1;
    }
  }
  // #endregion
  return best;

  /** The line through point `p` halfway between neighbours k − 1 and k, nudged so `p` is right too. */
  function lineAt(p: number, others: { i: number; turn: number }[], k: number, right: number): Line {
    const from = k > 0 ? others[k - 1].turn : 0;
    const to = k < others.length ? others[k].turn : Math.PI;
    const t = (from + to) / 2;
    const s = right >= others.length - right ? 1 : -1; // which side is class 1
    const a = -s * Math.sin(t);
    const b = s * Math.cos(t);
    const c = -(a * xy[2 * p] + b * xy[2 * p + 1]);
    let gap = 1;
    for (const o of others) gap = Math.min(gap, Math.abs(a * xy[2 * o.i] + b * xy[2 * o.i + 1] + c));
    return { a, b, c: c + (y[p] === 1 ? 0.5 : -0.5) * gap };
  }
}

/** The line drawn by a network with two inputs, two classes and no hidden layer: where they tie. */
export function lineOf([W, b]: Float32Array[]): Line {
  return { a: W[2] - W[0], b: W[3] - W[1], c: b[1] - b[0] };
}

/** Weights that make such a network draw a line. `sharp`: how fast it gets sure away from it. */
export function weightsFor(l: Line, sharp = 12): Float32Array[] {
  const k = sharp / 2 / Math.hypot(l.a, l.b);
  return [Float32Array.of(-k * l.a, -k * l.b, k * l.a, k * l.b), Float32Array.of(-k * l.c, k * l.c)];
}
