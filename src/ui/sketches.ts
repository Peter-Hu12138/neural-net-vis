/**
 * Digits the drawing pad can draw by itself, as strokes a hand would make: points in the pad's
 * unit square, joined by a smooth curve. tests/sketches.test.ts has the pretrained network read them.
 */
export type SketchDigit = 2 | 3 | 5 | 7;

type Point = readonly [number, number];

export const SKETCHES: Record<SketchDigit, readonly (readonly Point[])[]> = {
  2: [[[0.3, 0.33], [0.37, 0.22], [0.52, 0.18], [0.66, 0.26], [0.66, 0.4], [0.54, 0.56], [0.4, 0.7], [0.29, 0.81]], [[0.29, 0.81], [0.45, 0.79], [0.6, 0.8], [0.74, 0.79]]],
  3: [[[0.31, 0.25], [0.45, 0.18], [0.61, 0.22], [0.65, 0.34], [0.56, 0.45], [0.44, 0.48]], [[0.44, 0.48], [0.6, 0.51], [0.68, 0.63], [0.62, 0.77], [0.46, 0.83], [0.3, 0.77]]],
  5: [[[0.68, 0.2], [0.53, 0.2], [0.38, 0.2]], [[0.38, 0.2], [0.36, 0.32], [0.34, 0.45]], [[0.34, 0.45], [0.48, 0.41], [0.62, 0.47], [0.68, 0.61], [0.6, 0.77], [0.44, 0.83], [0.3, 0.77]]],
  7: [[[0.28, 0.22], [0.45, 0.21], [0.6, 0.21], [0.71, 0.21]], [[0.71, 0.21], [0.61, 0.4], [0.51, 0.6], [0.44, 0.82]]],
};

/** A smooth path through the points (Catmull–Rom), `per` steps between neighbours. */
export function smoothPath(points: readonly Point[], per = 9): Point[] {
  const at = (i: number) => points[Math.max(0, Math.min(points.length - 1, i))];
  const out: Point[] = [points[0]];
  for (let i = 0; i < points.length - 1; i++) {
    const [p0, p1, p2, p3] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    for (let k = 1; k <= per; k++) {
      const t = k / per;
      const mix = (d: 0 | 1) => {
        const [a, b, c, e] = [p0[d], p1[d], p2[d], p3[d]];
        return b + (t * (c - a + t * (2 * a - 5 * b + 4 * c - e + t * (3 * b - a - 3 * c + e)))) / 2;
      };
      out.push([mix(0), mix(1)]);
    }
  }
  return out;
}
