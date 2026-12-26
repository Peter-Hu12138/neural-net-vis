import './poster.css';
import { PosterClient } from '../poster/client';
import { dotRadius, screen } from '../poster/halftone';
import type { Picture } from '../poster/learner';
import { $, int, pct } from './dom';
import { fitCanvas } from './draw';
import { onThemeChange } from './theme';

/**
 * The front page is a poster in two inks, and a small network prints it while it learns (see
 * src/poster/). Every dot covers as much of its cell as the network is sure that the spot belongs to
 * the red spiral: where it is sure of red the dots run together, where it is sure of the opposite
 * there are none.
 */

/** Dots across the poster, and the smallest and largest distance between them, in pixels. */
const ACROSS = 84;
const CELL = [12, 24] as const;
/** Share of the way each picture goes towards the network's latest state: changes flow, nothing jumps. */
const FLOW = 0.45;
/** Milliseconds a finished picture stays before another random start. */
const STAY = 7000;

/** Where the picture lies: `unit` is the length of 1 in the coordinates of the points, (x, y) their origin. */
interface Place {
  w: number;
  h: number;
  cell: number;
  x: number;
  y: number;
  unit: number;
}

export function mountPoster(): void {
  const root = $('poster');
  const name = $('poster-name');
  const words = $('poster-words');
  const now = $('poster-now');
  const run = $('poster-run') as HTMLButtonElement;
  const canvas = $('poster-raster') as HTMLCanvasElement;
  const calm = matchMedia('(prefers-reduced-motion: reduce)');

  let place: Place;
  /** Where the dots are, in pixels, and how sure the drawing says the network is at each. */
  let at: Float32Array = new Float32Array(0);
  let shown: Float32Array = new Float32Array(0);
  let latest: Picture | null = null;
  /** Points the reader has added, in the coordinates of the data. */
  let yours: { x: number; y: number; red: boolean }[] = [];
  let paused = false;
  let seen = true;
  let encore: ReturnType<typeof setTimeout> | null = null;

  // ── Layout ──
  const locate = (): Place => {
    const o = root.getBoundingClientRect();
    const box = words.getBoundingClientRect();
    const [w, h] = [o.width, o.height];
    const cell = Math.max(CELL[0], Math.min(CELL[1], w / ACROSS));
    // Beside the words, or, on a narrow screen, between the name and the words.
    if (box.width < 0.7 * w) return { w, h, cell, x: 0.675 * w, y: 0.52 * h, unit: 0.62 * h };
    const [top, bottom] = [name.getBoundingClientRect().bottom - o.top, box.top - o.top];
    return { w, h, cell, x: 0.6 * w, y: (top + bottom) / 2, unit: Math.max(0.62 * w, 0.56 * (bottom - top)) };
  };
  /** Lays out the dots, and returns the spots they stand for. */
  const layout = (): Float32Array => {
    place = locate();
    const { w, h, cell, x, y, unit } = place;
    const o = root.getBoundingClientRect();
    const box = words.getBoundingClientRect();
    // No dots under the words: nobody would see them.
    const hidden = (px: number, py: number) => px > box.left - o.left + cell && px < box.right - o.left - cell && py > box.top - o.top + cell && py < box.bottom - o.top - cell;
    at = screen(w, h, cell, hidden);
    return at.map((v, i) => (i % 2 ? y - v : v - x) / unit);
  };

  // ── Printing ──
  const paint = () => {
    const { w, h, cell, x, y, unit } = place;
    const ink = getComputedStyle(root);
    const ctx = fitCanvas(canvas, w, h);
    ctx.fillStyle = ink.getPropertyValue('--poster-paper');
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = ink.getPropertyValue('--poster-red');
    ctx.beginPath();
    for (let i = 0; i < shown.length; i++) {
      const r = dotRadius(shown[i], cell);
      if (r < 0.4) continue;
      ctx.moveTo(at[2 * i] + r, at[2 * i + 1]);
      ctx.arc(at[2 * i], at[2 * i + 1], r, 0, 7);
    }
    ctx.fill();
    for (const p of yours) {
      const [px, py] = [x + p.x * unit, y - p.y * unit];
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, 7);
      ctx.fillStyle = ink.getPropertyValue(p.red ? '--poster-red' : '--poster-paper');
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = ink.getPropertyValue('--poster-type');
      ctx.stroke();
    }
    root.classList.add('is-printed');
  };
  /** Moves the drawing towards the latest state. Returns whether it has arrived. */
  const flow = (share: number): boolean => {
    const to = latest!.sure;
    let far = 0;
    for (let i = 0; i < to.length; i++) {
      const d = to[i] - shown[i];
      far = Math.max(far, Math.abs(d));
      shown[i] += share * d;
    }
    return far < 0.02;
  };
  let settling: ReturnType<typeof setTimeout> | null = null;
  const stride = () => (calm.matches ? 1 : FLOW);
  /** After the last picture of a lesson the drawing still has a little way to go: a few more prints. */
  const settle = () => {
    settling = null;
    if (!latest || latest.sure.length !== shown.length) return;
    const there = flow(stride());
    paint();
    if (!there) settling = setTimeout(settle, 40);
  };

  const net = new PosterClient((p) => {
    latest = p;
    if (shown.length !== p.sure.length) shown = p.sure.slice();
    const there = flow(stride());
    paint();
    if (settling) clearTimeout(settling);
    settling = !there && (p.done || paused) ? setTimeout(settle, 40) : null;
    report();
    if (p.done) rest();
  });

  // ── In words ──
  const report = () => {
    if (latest) {
      const own = yours.length ? `, and ${latest.yours} of your ${yours.length}` : '';
      now.textContent = `${int(latest.seen)} examples so far. It gets ${pct(latest.right)} of 500 new points right${own}.`;
      canvas.dataset.yours = `${latest.yours}/${yours.length}`;
      canvas.dataset.seen = String(latest.seen);
      canvas.dataset.right = latest.right.toFixed(3);
    }
    const done = !!latest?.done;
    canvas.dataset.state = paused ? 'paused' : done ? 'done' : 'learning';
    run.textContent = done ? 'Again' : paused ? 'Go on' : 'Pause';
    run.hidden = !latest || (calm.matches && !done);
  };

  // ── Lessons ──
  const learn = () => {
    if (encore) clearTimeout(encore);
    encore = null;
    yours = [];
    paused = false;
    latest = null;
    canvas.dataset.state = 'learning';
    net.learn({ seed: 1 + Math.floor(Math.random() * 99_999), dots: layout(), quiet: calm.matches });
  };
  /** A finished picture stays for a while; then the network starts over, from other random numbers. */
  const rest = () => {
    if (encore || calm.matches || yours.length) return;
    encore = setTimeout(() => {
      encore = null;
      if (seen && !document.hidden && latest?.done && !yours.length) learn();
      else if (latest?.done) rest();
    }, STAY);
  };
  run.addEventListener('click', () => {
    if (latest?.done) return learn();
    paused = !paused;
    net.post({ type: 'pause', on: paused });
    report();
  });

  // A click is one more example: this spot belongs to the other side than the network thinks.
  canvas.addEventListener('click', (e) => {
    if (!latest) return;
    const o = canvas.getBoundingClientRect();
    const [px, py] = [e.clientX - o.left, e.clientY - o.top];
    let near = 0;
    let best = Infinity;
    for (let i = 0; i < shown.length; i++) {
      const d = (at[2 * i] - px) ** 2 + (at[2 * i + 1] - py) ** 2;
      if (d < best) [near, best] = [i, d];
    }
    const p = { x: (px - place.x) / place.unit, y: (place.y - py) / place.unit, red: latest.sure[near] < 0.5 };
    yours.push(p);
    if (encore) clearTimeout(encore);
    encore = null;
    paused = false;
    latest = { ...latest, done: false };
    net.post({ type: 'add', ...p });
    paint();
    report();
  });

  // ── The window ──
  let size = '';
  const resized = new ResizeObserver(() => {
    const now = [root, words].map((e) => `${e.clientWidth}×${e.clientHeight}`).join();
    if (now === size || !root.clientWidth) return; // the tour takes the poster off the page
    const first = !size;
    size = now;
    if (first) learn();
    else net.post({ type: 'dots', dots: layout() });
  });
  resized.observe(root);
  resized.observe(words);
  const wake = () => net.post({ type: 'awake', on: seen && !document.hidden });
  // Less a pixel: with the lab at the top of the window the poster ends where the window begins,
  // and that would count as in sight.
  new IntersectionObserver(
    (es) => {
      seen = es[es.length - 1].isIntersecting;
      wake();
    },
    { rootMargin: '-1px' },
  ).observe(root);
  document.addEventListener('visibilitychange', wake);
  onThemeChange(() => latest && shown.length * 2 === at.length && paint());
}
