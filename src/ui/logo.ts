import './logo.css';
import { fixed } from '../analysis/stats';
import { LogoClient } from '../logo/client';
import type { Drawing } from '../logo/learner';
import { WEIGHTS, type Picture } from '../logo/logoNet';
import { $, h, int } from './dom';
import { fitCanvas } from './draw';
import { onThemeChange, palette } from './theme';

/**
 * The wordmark draws itself: a small network learns the word "Raster" while the page opens (see
 * src/logo/), and every dot is as large as the network is sure there is ink. The real
 * heading stays in the page underneath, transparent, so the layout, search engines and screen
 * readers see ordinary text; without a canvas, or before the font has loaded, it is simply shown.
 */

/** Height of the drawn band above the baseline, and a margin on every side, in font sizes. */
const RISE = 0.735;
const MARGIN = 0.03;
/** Dots across the word, and pixels across the picture it learns from. */
const DOTS = 150;
const PIXELS = 160;

interface Box {
  left: number;
  top: number;
  w: number;
  h: number;
  /** Baseline, text start and text width inside the box. */
  base: number;
  x0: number;
  tw: number;
}

/** Where the word sits inside the heading. The square after it stands on the baseline. */
export function measure(head: HTMLElement, text: HTMLElement, dot: HTMLElement): Box {
  const size = parseFloat(getComputedStyle(text).fontSize);
  const o = head.getBoundingClientRect();
  const t = text.getBoundingClientRect();
  const m = MARGIN * size;
  const base = dot.getBoundingClientRect().bottom - o.top;
  // Tight letter spacing also applies after the last letter, which therefore ends past the text box.
  const past = Math.max(0, -(parseFloat(getComputedStyle(text).letterSpacing) || 0));
  return { left: t.left - o.left - m, top: base - RISE * size - m, w: t.width + past + 2 * m, h: RISE * size + 2 * m, base: RISE * size + m, x0: m, tw: t.width };
}

/** The picture to learn: the heading's own text in its own font, `PIXELS` wide. */
export function picture(text: HTMLElement, box: Box, w = PIXELS): Picture | null {
  const hgt = Math.max(1, Math.round((w * box.h) / box.w));
  const over = 4; // average 4×4 samples per pixel
  const c = document.createElement('canvas');
  c.width = w * over;
  c.height = hgt * over;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  const st = getComputedStyle(text);
  const s = (w * over) / box.w;
  ctx.scale(s, s);
  ctx.font = `${st.fontWeight} ${st.fontSize} ${st.fontFamily}`;
  // Width and spacing of the letters, where the browser supports them on a canvas…
  if ('fontStretch' in ctx) ctx.fontStretch = 'semi-expanded';
  if ('letterSpacing' in ctx) ctx.letterSpacing = st.letterSpacing;
  const word = text.textContent ?? '';
  const drawn = ctx.measureText(word).width;
  if (!(drawn > 0)) return null;
  // …and in any case stretched to the width the heading really has.
  ctx.translate(box.x0, box.base);
  ctx.scale(box.tw / drawn, 1);
  ctx.fillText(word, 0, 0);
  const a = ctx.getImageData(0, 0, c.width, c.height).data;
  const ink = new Uint8Array(w * hgt);
  let any = 0;
  for (let y = 0; y < hgt; y++) {
    for (let x = 0; x < w; x++) {
      let sum = 0;
      for (let j = 0; j < over; j++) for (let i = 0; i < over; i++) sum += a[4 * ((y * over + j) * c.width + x * over + i) + 3];
      any += ink[y * w + x] = sum > 127.5 * over * over ? 1 : 0;
    }
  }
  return any ? { w, h: hgt, ink } : null;
}

export function mountLogo(): void {
  const head = document.querySelector<HTMLElement>('.wordmark');
  const text = document.querySelector<HTMLElement>('.wordmark-text');
  const dot = document.querySelector<HTMLElement>('.wordmark-dot');
  const fact = $('fact-logo');
  if (!head || !text || !dot || !fact) return;
  const canvas = h('canvas', { class: 'wordmark-net', 'aria-hidden': 'true', title: 'Drawn by a neural network. Click to watch it learn again' }) as HTMLCanvasElement;
  const again = h('button', { type: 'button', class: 'logo-again', hidden: true, 'aria-label': 'Watch the logo learn again' }, 'Again');
  const say = h('span', null, 'Loading…');
  fact.replaceChildren(say, again);
  const calm = matchMedia('(prefers-reduced-motion: reduce)');

  let seed = 1;
  let box: Box | null = null;
  let drawing: Drawing | null = null;
  let cols = 0;
  let rows = 0;
  let pitch = 1;
  let visible = true;

  /** Places the canvas over the word and lays out its dots. */
  const layout = () => {
    box = measure(head, text, dot);
    pitch = box.w / DOTS;
    cols = DOTS;
    rows = Math.max(1, Math.floor(box.h / pitch));
    canvas.style.left = `${box.left}px`;
    canvas.style.top = `${box.top}px`;
  };
  /** Where the dots are: a staggered screen, as in print, so edges in every direction look alike. */
  const dots = () => {
    const xy = new Float32Array(2 * cols * rows);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = 2 * (r * cols + c);
        xy[i] = (c + (r % 2 ? 0.75 : 0.25)) / cols;
        xy[i + 1] = (r + 0.5) / cols;
      }
    }
    return xy;
  };

  const paint = () => {
    if (!box || !drawing || drawing.prob.length !== cols * rows) return;
    const { prob } = drawing;
    const ctx = fitCanvas(canvas, box.w, box.h);
    ctx.clearRect(0, 0, box.w, box.h);
    ctx.fillStyle = palette().ink;
    // Sure of ink: dots large enough to merge into solid black. Unsure: a grey of small dots.
    const full = 0.66 * pitch;
    ctx.beginPath();
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const p = prob[r * cols + c];
        if (p < 0.04) continue;
        const rad = full * Math.sqrt(p);
        const x = (c + (r % 2 ? 0.75 : 0.25)) * pitch;
        const y = (r + 0.5) * pitch;
        ctx.moveTo(x + rad, y);
        ctx.arc(x, y, rad, 0, 2 * Math.PI);
      }
    }
    ctx.fill();
  };

  const net = new LogoClient((d) => {
    drawing = d;
    paint();
    head.classList.add('is-drawn');
    if (!d.done) {
      say.textContent = `a neural network learning to draw, ${fixed(100 * d.acc, 0)}%`;
      return;
    }
    say.textContent = `a neural network, trained in ${fixed(d.spent / 1000, 1)} s`;
    fact.title = `${int(WEIGHTS)} weights. In goes the position of a dot, out comes how sure the network is that there is ink. It uses the same code as the lab below.`;
    again.hidden = false;
    canvas.dataset.state = 'done';
    canvas.dataset.acc = d.acc.toFixed(4);
  });

  const start = () => {
    const b = measure(head, text, dot);
    const pic = picture(text, b);
    if (!pic) {
      fact.parentElement!.hidden = true;
      return;
    }
    again.hidden = true;
    canvas.dataset.state = 'learning';
    layout();
    if (!canvas.isConnected) head.append(canvas);
    // Without animation, the network learns out of sight and only the finished drawing is shown.
    net.learn({ picture: pic, seed, dots: dots(), quiet: calm.matches });
  };

  const replay = () => {
    seed++;
    start();
  };
  again.addEventListener('click', replay);
  canvas.addEventListener('click', replay);
  onThemeChange(paint);
  let width = 0;
  new ResizeObserver(() => {
    const w = text.getBoundingClientRect().width;
    if (!box || Math.abs(w - width) < 0.5) return;
    width = w;
    const before = rows;
    layout();
    // The word only changes its size: the same dots, drawn larger or smaller.
    if (rows !== before) net.dots(dots());
    else paint();
  }).observe(head);
  const wake = () => net.awake(visible && !document.hidden);
  new IntersectionObserver((es) => {
    visible = es[es.length - 1].isIntersecting;
    wake();
  }).observe(head);
  document.addEventListener('visibilitychange', wake);

  // The word is learned in the page's own font: wait for it, but not for long.
  const font = `900 ${getComputedStyle(text).fontSize} Archivo`;
  const ready = document.fonts ? Promise.race([document.fonts.load(font, 'Raster'), new Promise((r) => setTimeout(r, 1500))]) : Promise.resolve();
  ready.catch(() => {}).then(start);
}
