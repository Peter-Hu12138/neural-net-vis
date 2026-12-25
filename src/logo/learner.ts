import { LogoNet, type Picture } from './logoNet';

/** Training examples after which the drawing is done, and the share of them after which the steps get small. */
const EXAMPLES = 200_000;
const SETTLE = 0.6;

/** What the logo's network is given: a picture to learn, and the spots at which to draw it. */
export interface Lesson {
  picture: Picture;
  seed: number;
  /** x, y pairs, in units of the picture's width. */
  dots: Float32Array;
  /** Only the finished drawing is wanted. */
  quiet: boolean;
}

/** What comes back: how sure the network is of ink at every dot, and how far it has come. */
export interface Drawing {
  prob: Float32Array;
  /** Share of the picture's pixels it gets right (on some of them, now and then; on all at the end). */
  acc: number;
  /** Milliseconds of training so far. */
  spent: number;
  done: boolean;
}

export type ToLogo = { type: 'learn'; id: number; lesson: Lesson } | { type: 'dots'; dots: Float32Array } | { type: 'awake'; on: boolean };
export type FromLogo = { type: 'ready' } | { type: 'drawing'; id: number; drawing: Drawing };

/** One lesson, a short turn at a time: a little training, and a look at a third of the dots. */
export class Learner {
  private logo: LogoNet;
  private feats: Float32Array;
  private prob: Float32Array;
  private from = 0;
  private drawings = 0;
  private acc = 0;
  private spent = 0;
  done = false;

  constructor(private lesson: Lesson) {
    this.logo = new LogoNet(lesson.picture, lesson.seed);
    this.feats = this.logo.features(lesson.dots);
    this.prob = new Float32Array(lesson.dots.length / 2);
  }

  /** Trains for up to `ms`. Returns the drawing whenever all its dots are fresh. */
  turn(ms: number): Drawing | null {
    const { logo } = this;
    const t0 = performance.now();
    if (logo.seen > SETTLE * EXAMPLES) logo.settle();
    // Slowly at first, so the grey field, the first smudges and the letters can be seen in turn.
    const most = this.lesson.quiet ? Infinity : Math.max(1, Math.round(logo.seen / 700));
    let b = 0;
    do {
      logo.train(1);
      b++;
    } while (b < most && logo.seen < EXAMPLES && performance.now() - t0 < ms);
    this.spent += performance.now() - t0;
    if (logo.seen >= EXAMPLES) {
      this.done = true;
      return this.drawing();
    }
    if (this.lesson.quiet) return null;
    const n = this.prob.length;
    const to = Math.min(n, this.from + Math.ceil(n / 3));
    logo.ink(this.feats, this.prob, this.from, to);
    this.from = to < n ? to : 0;
    if (to < n) return null;
    if (this.drawings++ % 3 === 0) this.acc = logo.accuracy(7);
    return this.report();
  }

  /** The drawing at other dots: the heading has changed its shape. */
  at(dots: Float32Array): Drawing {
    this.feats = this.logo.features(dots);
    this.prob = new Float32Array(dots.length / 2);
    this.from = 0;
    return this.drawing();
  }

  private drawing(): Drawing {
    this.logo.ink(this.feats, this.prob);
    this.acc = this.logo.accuracy();
    return this.report();
  }

  private report(): Drawing {
    return { prob: this.prob, acc: this.acc, spent: this.spent, done: this.done };
  }
}

/** Runs lessons turn after turn: in the worker, or on the page itself where workers are blocked. */
export class Studio {
  private learner: Learner | null = null;
  private id = 0;
  private awake = true;
  private waiting = false;

  constructor(
    private send: (id: number, drawing: Drawing) => void,
    /** Calls back for the next turn. */
    private next: (turn: () => void) => void,
    /** Milliseconds of training per turn. */
    private ms: number,
  ) {}

  handle(m: ToLogo): void {
    if (m.type === 'learn') {
      this.learner = new Learner(m.lesson);
      this.id = m.id;
    } else if (m.type === 'awake') this.awake = m.on;
    else if (this.learner && (this.learner.done || this.awake)) this.send(this.id, this.learner.at(m.dots));
    this.go();
  }

  private go(): void {
    if (this.waiting || !this.awake || !this.learner || this.learner.done) return;
    this.waiting = true;
    this.next(() => {
      this.waiting = false;
      if (!this.awake || !this.learner || this.learner.done) return;
      const drawing = this.learner.turn(this.ms);
      if (drawing) this.send(this.id, drawing);
      this.go();
    });
  }
}
