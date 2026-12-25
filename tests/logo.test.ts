import { describe, expect, it } from 'vitest';
import { Learner, Studio, type Drawing, type Lesson } from '../src/logo/learner';
import { FREQS, HIDDEN, LogoNet, WEIGHTS, type Picture } from '../src/logo/logoNet';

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
    expect(l.net.paramCount).toBe(2146);
    expect(WEIGHTS).toBe(2146); // the figure the page quotes in its tooltip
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

/** Dots at the centre of every pixel. */
function centres({ w, h }: Picture): Float32Array {
  const xy = new Float32Array(2 * w * h);
  for (let i = 0; i < w * h; i++) {
    xy[2 * i] = ((i % w) + 0.5) / w;
    xy[2 * i + 1] = (Math.floor(i / w) + 0.5) / w;
  }
  return xy;
}
const lesson = (over: Partial<Lesson> = {}): Lesson => ({ picture: letters(), seed: 1, dots: centres(letters()), quiet: false, ...over });
/** Share of the pixels a drawing gets right. */
const right = (d: Drawing) => {
  const { ink } = letters();
  let ok = 0;
  d.prob.forEach((p, i) => (ok += (p > 0.5 ? 1 : 0) === ink[i] ? 1 : 0));
  return ok / ink.length;
};

describe('the lessons behind the logo', () => {
  it('shows the drawing as it gets better, and the finished one last', () => {
    const learner = new Learner(lesson());
    const shown: { right: number; acc: number; done: boolean }[] = [];
    for (let i = 0; i < 100_000 && !learner.done; i++) {
      const d = learner.turn(5);
      if (d) shown.push({ right: right(d), acc: d.acc, done: d.done });
    }
    expect(shown.length).toBeGreaterThan(5);
    expect(shown[0].right).toBeLessThan(0.8);
    expect(shown.filter((s) => s.done)).toHaveLength(1);
    const end = shown.at(-1)!;
    expect(end.done).toBe(true);
    expect(end.right).toBeGreaterThan(0.99);
    expect(end.acc).toBeCloseTo(end.right, 6); // measured on the very same pixels
  });

  it('shows only the finished drawing when asked to be quiet, and draws it again at other dots', () => {
    const learner = new Learner(lesson({ quiet: true }));
    const shown: Drawing[] = [];
    while (!learner.done) {
      const d = learner.turn(50);
      if (d) shown.push(d);
    }
    expect(shown).toHaveLength(1);
    expect(right(shown[0])).toBeGreaterThan(0.99);
    const first = Array.from(shown[0].prob);
    const some = learner.at(centres(letters()).slice(0, 200));
    expect(some.done).toBe(true);
    expect(Array.from(some.prob)).toEqual(first.slice(0, 100));
  });

  /** A studio whose turns come when the test says so. */
  function studio() {
    const turns: (() => void)[] = [];
    const sent: { id: number; done: boolean }[] = [];
    const s = new Studio((id, d) => sent.push({ id, done: d.done }), (turn) => void turns.push(turn), 50);
    const run = (n: number) => {
      for (let i = 0; i < n && turns.length; i++) turns.shift()!();
    };
    return { s, turns, sent, run };
  }

  it('drops a lesson for a newer one, with one turn on its way at any time', () => {
    const { s, turns, sent, run } = studio();
    s.handle({ type: 'learn', id: 1, lesson: lesson() });
    run(6);
    s.handle({ type: 'learn', id: 2, lesson: lesson({ seed: 2 }) });
    expect(turns).toHaveLength(1);
    const before = sent.length;
    run(100_000);
    expect(sent.slice(0, before).every((d) => d.id === 1 && !d.done)).toBe(true);
    expect(sent.slice(before).every((d) => d.id === 2)).toBe(true);
    expect(sent.at(-1)).toEqual({ id: 2, done: true });
    expect(turns).toHaveLength(0); // nothing goes on behind a finished drawing
  });

  it('rests while nobody can see it, and carries on afterwards', () => {
    const { s, turns, sent, run } = studio();
    s.handle({ type: 'learn', id: 1, lesson: lesson() });
    run(4);
    s.handle({ type: 'awake', on: false });
    run(10);
    const before = sent.length;
    expect(turns).toHaveLength(0);
    run(10);
    expect(sent).toHaveLength(before);
    s.handle({ type: 'awake', on: true });
    run(100_000);
    expect(sent.at(-1)).toEqual({ id: 1, done: true });
    // A finished drawing still answers to other dots, asleep or awake.
    s.handle({ type: 'awake', on: false });
    s.handle({ type: 'dots', dots: centres(letters()).slice(0, 20) });
    expect(sent.at(-1)).toEqual({ id: 1, done: true });
    expect(turns).toHaveLength(0);
  });
});
