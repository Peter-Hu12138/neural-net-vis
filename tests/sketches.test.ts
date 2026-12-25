import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { toMnist } from '../src/data/preprocess';
import { decodeModel } from '../src/models/format';
import { argmax } from '../src/nn/network';
import { SKETCHES, smoothPath, type SketchDigit } from '../src/ui/sketches';

/** The pad's own proportions: 280 units a side, a round brush 21 wide. */
const SIZE = 280;
const BRUSH = 21;

/** What the pad's canvas holds after the strokes: ink from 0 to 1 per pixel. */
function ink(d: SketchDigit): Float32Array {
  const out = new Float32Array(SIZE * SIZE);
  for (const line of SKETCHES[d]) {
    const path = smoothPath(line).map(([x, y]) => [x * SIZE, y * SIZE]);
    for (let i = 1; i < path.length; i++) {
      const [ax, ay] = path[i - 1];
      const [bx, by] = path[i];
      const len2 = (bx - ax) ** 2 + (by - ay) ** 2 || 1;
      const m = BRUSH / 2 + 1;
      for (let y = Math.floor(Math.min(ay, by) - m); y <= Math.max(ay, by) + m; y++) {
        for (let x = Math.floor(Math.min(ax, bx) - m); x <= Math.max(ax, bx) + m; x++) {
          const [px, py] = [x + 0.5, y + 0.5];
          const t = Math.max(0, Math.min(1, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / len2));
          const dist = Math.hypot(px - ax - t * (bx - ax), py - ay - t * (by - ay));
          out[y * SIZE + x] = Math.max(out[y * SIZE + x], Math.min(1, BRUSH / 2 + 0.5 - dist));
        }
      }
    }
  }
  return out;
}

describe('the digits the pad draws by itself', () => {
  const models = ['mnist-cnn', 'mnist-lenet'].map((id) => ({
    id,
    net: decodeModel(JSON.parse(readFileSync(`public/models/${id}.json`, 'utf8'))).net,
  }));

  it.each([2, 3, 5, 7] as const)('%i is read as what it is, with confidence', (d) => {
    const x = toMnist(ink(d), SIZE, SIZE)!;
    for (const { id, net } of models) {
      const p = net.forward(x);
      expect(argmax(p), id).toBe(d);
      expect(p[d], id).toBeGreaterThan(0.95);
    }
  });

  it('stays on the pad', () => {
    for (const lines of Object.values(SKETCHES)) for (const line of lines) for (const p of smoothPath(line)) for (const v of p) {
      expect(v).toBeGreaterThan(0.1);
      expect(v).toBeLessThan(0.9);
    }
  });

  it('goes through its points in order', () => {
    const line = SKETCHES[2][0];
    const path = smoothPath(line, 5);
    expect(path).toHaveLength(5 * (line.length - 1) + 1);
    line.forEach((p, i) => {
      expect(path[5 * i][0]).toBeCloseTo(p[0], 10);
      expect(path[5 * i][1]).toBeCloseTo(p[1], 10);
    });
  });
});
