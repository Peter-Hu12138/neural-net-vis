import { describe, expect, it } from 'vitest';
import { FREQS, HIDDEN, LogoNet, type Picture } from '../src/logo/logoNet';

/** A picture with letter-like detail: an E and an O, 3 pixels thick, on a 48 × 20 field. */
function letters(): Picture {
  const w = 48;
  const h = 20;
  const ink = new Uint8Array(w * h);
  const box = (x0: number, y0: number, x1: number, y1: number, v = 1) => {
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) ink[y * w + x] = v;
  };
  box(6, 3, 20, 17);
  box(9, 6, 20, 8, 0);
  box(9, 11, 20, 14, 0);
  box(27, 3, 42, 17);
  box(30, 6, 39, 14, 0);
  return { w, h, ink };
}

describe('the network behind the logo', () => {
  it('is an ordinary network of the lab: one hidden layer, two classes', () => {
    const l = new LogoNet(letters());
    expect(l.net.blocks.map((b) => b.kind)).toEqual(['dense', 'dense']);
    expect(l.net.paramCount).toBe(2 * FREQS * HIDDEN + HIDDEN + 2 * HIDDEN + 2);
    expect(l.net.paramCount).toBe(2146); // the figure the page quotes in its tooltip
  });

  it('learns to draw letters it could only guess at first', () => {
    for (const seed of [1, 2, 3]) {
      const l = new LogoNet(letters(), seed);
      expect(l.accuracy()).toBeLessThan(0.8);
      l.train(1500);
      l.settle();
      l.train(500);
      expect(l.accuracy()).toBeGreaterThan(0.99);
      expect(l.seen).toBeGreaterThan(60_000);
      expect(l.seen).toBeLessThanOrEqual(64_000); // 2,000 batches of 32, the last of each pass smaller
    }
  });

  it('draws at any resolution: twice as many dots as pixels give the same picture', () => {
    const pic = letters();
    const l = new LogoNet(pic);
    l.train(1500);
    l.settle();
    l.train(500);
    // Dots at the centre of each pixel, and at four spots inside it.
    const at = (n: number) => {
      const xy = new Float32Array(2 * n * n * pic.w * pic.h);
      let k = 0;
      for (let y = 0; y < pic.h; y++) for (let x = 0; x < pic.w; x++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        xy[k++] = (x + (i + 0.5) / n) / pic.w;
        xy[k++] = (y + (j + 0.5) / n) / pic.w;
      }
      const out = new Float32Array(xy.length / 2);
      l.ink(l.features(xy), out);
      return out;
    };
    const one = at(1);
    let ok = 0;
    one.forEach((p, i) => (ok += (p > 0.5 ? 1 : 0) === pic.ink[i] ? 1 : 0));
    expect(ok / one.length).toBeCloseTo(l.accuracy(), 6);
    const four = at(2);
    let same = 0;
    four.forEach((p, i) => (same += (p > 0.5 ? 1 : 0) === pic.ink[i >> 2] ? 1 : 0));
    expect(same / four.length).toBeGreaterThan(0.93);
  });

  it('is repeatable for a seed and different for another', () => {
    const run = (seed: number) => {
      const l = new LogoNet(letters(), seed);
      l.train(50);
      return Array.from(l.net.blocks[0].W.slice(0, 8));
    };
    expect(run(4)).toEqual(run(4));
    expect(run(4)).not.toEqual(run(5));
  });
});
