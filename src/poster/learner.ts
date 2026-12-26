import { Spirals } from './spirals';

/** Examples a second: slow enough to watch the spirals come apart. */
const PACE = 2500;
/** Examples in a lesson, and in the extra one that follows every point the reader adds. */
const LESSON = 25_000;
const EXTRA = 9_000;
/** Milliseconds between two pictures. */
const REST = 40;

/** What the poster's network is asked for: a random start, and the spots where dots are printed. */
export interface Lesson {
  seed: number;
  /** x, y pairs, in the coordinates of the points it learns from. */
  dots: Float32Array;
  /** Only the finished picture is wanted. */
  quiet: boolean;
}

/** One state of the network: how sure it is of red at every dot, and how far it has come. */
export interface Picture {
  sure: Float32Array;
  /** Share of the 500 new points it gets right, and how many of the reader's own. */
  right: number;
  yours: number;
  /** Training examples so far. */
  seen: number;
  done: boolean;
}

export type ToPoster =
  | { type: 'learn'; id: number; lesson: Lesson }
  | { type: 'dots'; dots: Float32Array }
  | { type: 'add'; x: number; y: number; red: boolean }
  /** The reader's pause: no more training, but the picture still follows the window's size. */
  | { type: 'pause'; on: boolean }
  /** Nobody can see the poster: nothing happens at all. */
  | { type: 'awake'; on: boolean }
  /** The last picture is on the page: the next may come. */
  | { type: 'drawn' };
export type FromPoster = { type: 'ready' } | { type: 'picture'; id: number; picture: Picture };

/** One lesson, a short turn at a time: a little training, then a look at every dot. */
export class Learner {
  private net: Spirals;
  private sure: Float32Array;
  /** The first dot that still shows an earlier state, and whether the last picture shows this one. */
  private from = 0;
  private fresh = false;
  private owed = 0;
  private last = performance.now();
  private end = LESSON;
  paused = false;

  constructor(private lesson: Lesson) {
    this.net = new Spirals(lesson.seed);
    this.sure = new Float32Array(lesson.dots.length / 2);
  }

  private get learning(): boolean {
    return !this.paused && this.net.seen < this.end;
  }

  /** Whether there is anything left to learn or to show. */
  get busy(): boolean {
    return this.learning || !this.fresh;
  }

  /** The poster has changed its shape: the same network, looked at in other places. */
  move(dots: Float32Array): void {
    this.lesson.dots = dots;
    this.sure = new Float32Array(dots.length / 2);
    this.from = 0;
    this.fresh = false;
  }

  add(x: number, y: number, red: boolean): void {
    this.net.add(x, y, red);
    this.end = Math.max(this.end, this.net.seen + EXTRA);
    this.paused = false;
  }

  /** Works for about `ms`. Returns a picture whenever all of its dots show the same state. */
  turn(ms: number): Picture | null {
    const { net, lesson } = this;
    const t0 = performance.now();
    const spent = () => performance.now() - t0;
    // Between two pictures only, so that every picture shows one state of the network.
    if (this.from === 0 && this.learning) {
      // The clock does not make up for time spent asleep.
      this.owed = Math.min(this.owed + PACE * Math.min(0.1, (t0 - this.last) / 1000), PACE / 4);
      while (this.learning && (lesson.quiet || this.owed >= 10) && spent() < ms) {
        net.learn();
        this.owed -= 10;
        this.fresh = false; // the last picture shows an earlier state now
      }
      if (lesson.quiet && this.learning) return null;
    }
    this.last = t0;
    const n = this.sure.length;
    do {
      const to = Math.min(n, this.from + 200);
      net.look(lesson.dots, this.sure, this.from, to);
      this.from = to;
    } while (this.from < n && spent() < ms);
    if (this.from < n) return null;
    this.from = 0;
    this.fresh = true;
    return { sure: this.sure, right: net.right(), yours: net.agrees(), seen: net.seen, done: net.seen >= this.end };
  }
}

/** Runs lessons turn after turn: in the worker, or on the page itself where workers are blocked. */
export class Studio {
  private learner: Learner | null = null;
  private id = 0;
  private awake = true;
  private waiting = false;
  private drawn = true;
  private due = 0;

  constructor(
    private send: (id: number, picture: Picture) => void,
    /** Calls back for the next turn, `wait` milliseconds from now. */
    private next: (turn: () => void, wait: number) => void,
    /** Milliseconds of work per turn. */
    private ms: number,
  ) {}

  handle(m: ToPoster): void {
    const l = this.learner;
    if (m.type === 'learn') {
      this.learner = new Learner(m.lesson);
      this.id = m.id;
      this.drawn = true;
    } else if (m.type === 'awake') this.awake = m.on;
    else if (m.type === 'drawn') this.drawn = true;
    else if (m.type === 'dots') l?.move(m.dots);
    else if (m.type === 'add') l?.add(m.x, m.y, m.red);
    else if (l) l.paused = m.on;
    this.go();
  }

  private go(): void {
    if (this.waiting || !this.awake || !this.drawn || !this.learner?.busy) return;
    this.waiting = true;
    this.next(
      () => {
        this.waiting = false;
        if (!this.awake || !this.learner?.busy) return;
        const picture = this.learner.turn(this.ms);
        if (picture) {
          this.drawn = false;
          this.due = performance.now() + REST;
          this.send(this.id, picture);
        }
        this.go();
      },
      Math.max(0, this.due - performance.now()),
    );
  }
}
