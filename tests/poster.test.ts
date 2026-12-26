import { describe, expect, it, vi } from 'vitest';
import { dotRadius, screen } from '../src/poster/halftone';
import { Learner, Studio, type Lesson, type Picture } from '../src/poster/learner';
import { POINTS, RED, Spirals } from '../src/poster/spirals';

const spots = (xy: ArrayLike<number>) => Float32Array.from(xy);
/** The network after so many examples, from random start `seed`. */
function after(examples: number, seed: number): Spirals {
  const s = new Spirals(seed);
  while (s.seen < examples) s.learn();
  return s;
}

describe('the network that prints the poster', () => {
  it('is an ordinary network of the lab: three hidden layers of sixteen units', () => {
    const { net } = new Spirals(1);
    expect(net.blocks.map((b) => b.kind)).toEqual(['dense', 'dense', 'dense', 'dense']);
    expect(net.paramCount).toBe(3 * 16 + 17 * 16 + 17 * 16 + 17 * 2);
  });

  it('tells the spirals apart from every one of 30 random starts, before the lesson is half over', () => {
    const right = Array.from({ length: 30 }, (_, i) => after(12_000, i + 1).right());
    expect(Math.min(...right)).toBeGreaterThan(0.97);
    // It does not begin there: at first it is little better than a guess.
    const start = Array.from({ length: 30 }, (_, i) => new Spirals(i + 1).right());
    expect(start.reduce((a, b) => a + b) / 30).toBeLessThan(0.62);
  }, 30_000);

  it('prints red where the red points are, and paper where the others are', () => {
    const s = after(20_000, 5);
    const { coords, labels } = POINTS.test;
    const sure = new Float32Array(labels.length);
    s.look(coords, sure);
    let ok = 0;
    sure.forEach((p, i) => (ok += p > 0.5 === (labels[i] === RED) ? 1 : 0));
    expect(ok / labels.length).toBeCloseTo(s.right(), 9);
    const mean = (cls: number) => sure.filter((_, i) => labels[i] === cls).reduce((a, b) => a + b) / labels.filter((l) => l === cls).length;
    expect(mean(RED)).toBeGreaterThan(0.95);
    expect(mean(1 - RED)).toBeLessThan(0.05);
  });

  it('changes its mind about a point the reader adds, and keeps nearly everything else', () => {
    let agreed = 0;
    for (let seed = 1; seed <= 12; seed++) {
      const s = after(20_000, seed);
      // A test point of one spiral, now said to belong to the other.
      const { coords, labels } = POINTS.test;
      s.add(coords[2 * seed], coords[2 * seed + 1], labels[seed] !== RED);
      const before = s.agrees();
      for (let i = 0; i < 900; i++) s.learn();
      expect(before).toBe(0);
      agreed += s.agrees();
      expect(s.right()).toBeGreaterThan(0.85);
    }
    expect(agreed).toBeGreaterThanOrEqual(10);
  }, 30_000);

  it('is repeatable for a seed and different for another', () => {
    const first = (seed: number) => Array.from(after(500, seed).net.blocks[0].W);
    expect(first(4)).toEqual(first(4));
    expect(first(4)).not.toEqual(first(5));
  });
});

describe('the halftone', () => {
  it('covers as much of a cell as the network is sure', () => {
    // Measured on a fine grid over one cell of the 45° screen, with its neighbours reaching in.
    const cell = 40;
    const cover = (p: number) => {
      const r = dotRadius(p, cell);
      const at = screen(3 * cell, 3 * cell, cell);
      let on = 0;
      for (let y = cell + 0.5; y < 2 * cell; y++) {
        for (let x = cell + 0.5; x < 2 * cell; x++) {
          let hit = false;
          for (let i = 0; i < at.length && !hit; i += 2) hit = (x - at[i]) ** 2 + (y - at[i + 1]) ** 2 < r * r;
          if (hit) on++;
        }
      }
      return on / (cell * cell);
    };
    for (const p of [0.05, 0.2, 0.5, 0.7]) expect(cover(p)).toBeCloseTo(p, 1);
    expect(cover(0)).toBe(0);
    expect(cover(1)).toBe(1); // no pinholes in solid red
    for (let p = 0; p < 1; p += 0.05) expect(dotRadius(p + 0.05, cell)).toBeGreaterThan(dotRadius(p, cell));
  });
});

const lesson = (over: Partial<Lesson> = {}): Lesson => ({ seed: 1, dots: POINTS.test.coords.slice(0, 800), quiet: false, ...over });
/** Share of the first 400 new points that a picture shows on the right side. */
const shows = (p: Picture) => {
  let ok = 0;
  p.sure.forEach((v, i) => (ok += v > 0.5 === (POINTS.test.labels[i] === RED) ? 1 : 0));
  return ok / p.sure.length;
};
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

describe('the lessons behind the poster', () => {
  it('keeps to a pace one can watch, whatever the machine could do', async () => {
    const learner = new Learner(lesson());
    const pictures: Picture[] = [];
    const t0 = performance.now();
    while (performance.now() - t0 < 1000) {
      const p = learner.turn(20);
      if (p) pictures.push({ ...p, sure: p.sure.slice() });
      await sleep(10);
    }
    const seen = pictures.at(-1)!.seen;
    expect(seen).toBeGreaterThan(1000);
    expect(seen).toBeLessThan(3600);
    expect(pictures.every((p, i) => !i || p.seen >= pictures[i - 1].seen)).toBe(true);
    expect(pictures.every((p) => !p.done)).toBe(true);
  });

  it('shows only the finished picture when asked to be quiet, and the same network at other dots', () => {
    const learner = new Learner(lesson({ quiet: true }));
    const pictures: Picture[] = [];
    while (learner.busy) {
      const p = learner.turn(50);
      if (p) pictures.push(p);
    }
    expect(pictures).toHaveLength(1);
    expect(pictures[0].done).toBe(true);
    expect(shows(pictures[0])).toBeGreaterThan(0.97);
    const first = Array.from(pictures[0].sure);
    learner.move(POINTS.test.coords.slice(0, 200));
    expect(learner.busy).toBe(true);
    const again = learner.turn(50)!;
    expect(again.done).toBe(true);
    expect(Array.from(again.sure)).toEqual(first.slice(0, 100));
    expect(learner.busy).toBe(false);
  });

  it('ends with the finished picture, also on a machine so busy that a turn hardly gets anything done', () => {
    let clock = 0;
    const now = vi.spyOn(performance, 'now').mockImplementation(() => (clock += 8));
    try {
      const learner = new Learner(lesson());
      let last: Picture | null = null;
      for (let turns = 0; learner.busy && turns < 100_000; turns++) last = learner.turn(20) ?? last;
      expect(learner.busy).toBe(false);
      expect([last!.done, last!.seen]).toEqual([true, 25_000]);
    } finally {
      now.mockRestore();
    }
  });

  it('learns on when the reader adds a point, and stops while they pause it', () => {
    const learner = new Learner(lesson({ quiet: true }));
    while (learner.busy) learner.turn(50);
    learner.add(0.2, 0.2, true);
    expect(learner.busy).toBe(true);
    let p: Picture | null = null;
    while (learner.busy) p = learner.turn(50) ?? p;
    expect(p!.seen).toBeGreaterThan(30_000);
    expect(p!.yours).toBe(1);
    const other = new Learner(lesson());
    while (!other.turn(20)) { /* the first picture */ }
    other.paused = true;
    expect(other.busy).toBe(false);
    other.move(spots([0, 0, 0.5, 0.5]));
    expect(other.busy).toBe(true); // the window's size may change meanwhile
    expect(other.turn(20)!.sure).toHaveLength(2);
    expect(other.busy).toBe(false);
  });

  /** A studio whose turns come when the test says so, and a page that draws at once unless told otherwise. */
  function studio(draws = true) {
    const turns: (() => void)[] = [];
    const sent: { id: number; done: boolean }[] = [];
    const s: Studio = new Studio(
      (id, p) => {
        sent.push({ id, done: p.done });
        if (draws) s.handle({ type: 'drawn' });
      },
      (turn) => void turns.push(turn),
      50,
    );
    const run = (n: number) => {
      for (let i = 0; i < n && turns.length; i++) turns.shift()!();
    };
    return { s, turns, sent, run };
  }

  it('drops a lesson for a newer one, with one turn on its way at any time', () => {
    const { s, turns, sent, run } = studio();
    s.handle({ type: 'learn', id: 1, lesson: lesson() });
    run(3);
    s.handle({ type: 'learn', id: 2, lesson: lesson({ seed: 2, quiet: true }) });
    expect(turns).toHaveLength(1);
    const before = sent.length;
    run(100_000);
    expect(before).toBeGreaterThan(0);
    expect(sent.slice(0, before).every((p) => p.id === 1 && !p.done)).toBe(true);
    expect(sent.slice(before)).toEqual([{ id: 2, done: true }]);
    expect(turns).toHaveLength(0); // nothing goes on behind a finished picture
  });

  it('rests while nobody can see it, and carries on afterwards', () => {
    const { s, turns, sent, run } = studio();
    s.handle({ type: 'learn', id: 1, lesson: lesson({ quiet: true }) });
    run(1);
    s.handle({ type: 'awake', on: false });
    run(10);
    expect(turns).toHaveLength(0);
    expect(sent).toHaveLength(0);
    s.handle({ type: 'awake', on: true });
    run(100_000);
    expect(sent).toEqual([{ id: 1, done: true }]);
    s.handle({ type: 'dots', dots: spots([0, 0]) });
    run(10);
    expect(sent).toHaveLength(2);
  });

  it('waits until the page has drawn a picture before it sends the next', () => {
    const { s, turns, sent, run } = studio(false);
    s.handle({ type: 'learn', id: 1, lesson: lesson() });
    run(50);
    expect(sent).toHaveLength(1);
    expect(turns).toHaveLength(0);
    s.handle({ type: 'drawn' });
    run(1);
    expect(sent).toHaveLength(2);
  });
});
