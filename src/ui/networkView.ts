import './networkView.css';
import { select, setProbe, testProbe } from '../actions';
import { fixed } from '../analysis/stats';
import { noun, type Data, type DatasetInfo } from '../data/datasets';
import { featureDefs, featurize } from '../data/features';
import { gridCoords, pointDomain } from '../data/grid';
import type { Block, Network } from '../nn/network';
import { store } from '../store';
import { layerName } from './builder';
import { ACTIVATIONS, type LayerSpec } from '../nn/types';
import { axisName, featureScale, robustScale } from './boundaryMath';
import { Cost, Evaluator, GridJob, Live, netFits, probeCrosses, sliceMs, type Budget } from './boundary2d';
import { onCurrentSlice, onSlice, slice, sliceAxes } from './boundary3d';
import { $, clear, h } from './dom';
import { drawMap, drawSample, fitCanvas, hasNegative, maxAbs, paintSample } from './draw';
import { drawMark } from './marks';
import { css, diverging, onThemeChange, palette, type RGB, SANS, sequential } from './theme';
import { hideTip, showTip } from './tip';

/**
 * The Network section: the network for one input. Image datasets show every feature map and unit as
 * activations for the current input; point datasets show, as in the TensorFlow Playground, what
 * every feature and unit computes over the whole input plane.
 */

interface Item {
  x: number;
  y: number;
  s: number;
  /** Height of the words under a tile (0 = none). */
  lab: number;
}

interface Hit {
  x: number;
  y: number;
  w: number;
  h: number;
  block: number; // -1 = input
  unit: number | null;
  text: string;
}

/** Two short caption lines for a column header; a frozen layer says so on the second. */
function headerLines(spec: LayerSpec | null, info: DatasetInfo, frozen = false): [string, string] {
  const tag = frozen ? ' · frozen' : '';
  if (!spec) return [info.id === 'mnist' ? '10 digits' : `${info.classes.length} classes`, `softmax${tag}`];
  const act = ACTIVATIONS.find((a) => a.id === spec.act)!.label;
  if (spec.kind === 'conv') return [`${spec.filters} × ${spec.kernel}×${spec.kernel}`, `${act}${spec.pool ? ' · pool' : ''}${tag}`];
  return [`${spec.units} units`, `${act}${tag}`];
}

/** What a column of the drawing holds, and how much of the width it would like. */
interface Want {
  n: number;
  share: number;
  /** Largest tile. */
  max: number;
  /** Height for words under each tile. */
  lab?: number;
  /** One stack only: words stand beside its tiles. */
  single?: boolean;
}

interface Col {
  x: number;
  w: number;
  items: Item[];
}

/** Room for a name such as “Dense 3” in the smallest type, and a space after it. */
const NAME = 56;

/** Below this a tile is too narrow for the number under it. */
const WORDS_FROM = 30;

/** The largest tiles with which n of them fit into w × h, in as few stacks as that takes. */
function fitTiles({ n, max, lab = 0, single }: Want, w: number, h: number): { k: number; s: number; g: number; lab: number } {
  let best = { k: 1, s: 0, g: 6, lab: 0 };
  for (let k = 1; k <= (single ? 1 : 12); k++) {
    const rows = Math.ceil(n / k);
    const g = k > 3 || rows > 20 ? 3 : 6;
    const size = (words: number) => Math.min(max, (w - (k - 1) * g) / k, (h - (rows - 1) * g) / rows - words);
    const words = size(lab) < WORDS_FROM && !single ? 0 : lab;
    const s = size(words);
    if (s > best.s + 0.5) best = { k, s, g, lab: words };
  }
  best.s = Math.max(3, Math.floor(best.s));
  return best;
}

/**
 * Lays the columns out from the left edge to the right one (less `extra`, for the words beside the
 * last), with equal gaps for the connections between them, wider after a slim column whose name
 * needs the room. A stack that does not fill the height is opened up a little and centred.
 */
function layOut(wants: Want[], W: number, extra: number, minGap: number, top: number, h: number): Col[] {
  const end = W - extra - 1; // the frames stand 1 px around the tiles
  const room = end - 1 - (wants.length - 1) * minGap;
  const shares = wants.reduce((a, c) => a + c.share, 0);
  const fits = wants.map((c) => fitTiles(c, (room * c.share) / shares, h));
  const widths = fits.map((f) => f.k * f.s + (f.k - 1) * f.g);
  const free = end - 1 - widths.reduce((a, b) => a + b, 0);
  const between = widths.slice(0, -1);
  const even = free / Math.max(1, between.length);
  // Water level: slim columns get NAME − w, the others share what is left.
  const slim = between.map((w) => (w + even < NAME ? NAME - w : 0));
  const left = (free - slim.reduce((a, b) => a + b, 0)) / Math.max(1, slim.filter((v) => !v).length);
  const gaps = left >= 0.5 * even ? slim.map((v) => v || left) : slim.map(() => even);
  let x = 1;
  return wants.map(({ n }, i) => {
    const { k, s, g, lab } = fits[i];
    const rows = Math.ceil(n / k);
    const tall = s + lab;
    const pitch = rows > 1 ? Math.max(tall + g, Math.min((h - tall) / (rows - 1), tall * 1.4)) : 0;
    const y0 = top + (h - tall - (rows - 1) * pitch) / 2;
    const col = { x, w: widths[i], items: Array.from({ length: n }, (_, j) => ({ x: x + Math.floor(j / rows) * (s + g), y: y0 + (j % rows) * pitch, s, lab })) };
    x += widths[i] + (gaps[i] ?? 0);
    return col;
  });
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Where the tiles begin: above them stand a name and two lines. */
const HEAD = 72;

/** Signed connection strengths between the units drawn in two consecutive columns, [target][source]. */
function strengths(b: Block): Float32Array[] {
  const out: Float32Array[] = [];
  if (b.kind === 'conv') {
    const C = b.inShape.c;
    const kk = b.k * b.k;
    for (let f = 0; f < b.spec.filters; f++) {
      const row = new Float32Array(C);
      for (let c = 0; c < C; c++) {
        let s = 0;
        const o = (f * C + c) * kk;
        for (let i = 0; i < kk; i++) s += b.W[o + i];
        row[c] = s;
      }
      out.push(row);
    }
  } else {
    const spatial = b.inShape.h > 1;
    const C = spatial ? b.inShape.c : b.inSize;
    const HW = spatial ? b.inShape.h * b.inShape.w : 1;
    for (let j = 0; j < b.spec.units; j++) {
      const row = new Float32Array(C);
      const o = j * b.inSize;
      for (let c = 0; c < C; c++) {
        let s = 0;
        for (let p = 0; p < HW; p++) s += b.W[o + c * HW + p];
        row[c] = s;
      }
      out.push(row);
    }
  }
  return out;
}

/** Sets `ctx.font` to the largest size from `size` down to `min` at which `text` fits in `maxW`; false when none does. */
function fitFont(ctx: CanvasRenderingContext2D, text: string, weight: number, size: number, min: number, maxW: number): boolean {
  for (let px = size; px >= min; px -= 0.5) {
    ctx.font = `${weight} ${px}px ${SANS}`;
    if (ctx.measureText(text).width <= maxW) return true;
  }
  return false;
}

/**
 * The head of a column, flush with its left edge: the layer's name and two lines, under a bar when
 * it is the selected one. In a narrow column the words shrink a little, then lose their last part.
 */
function drawHeader(ctx: CanvasRenderingContext2D, x: number, name: string, lines: [string, string], selected: boolean, maxW: number): void {
  const p = palette();
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.fillStyle = selected ? p.accent : p.ink;
  if (!fitFont(ctx, name, 800, 15, 11, maxW)) name = name.replace(/^(\w)\w* (\d+)$/, '$1$2');
  ctx.fillText(name, x, 20);
  if (selected) ctx.fillRect(x, 0, Math.min(maxW, ctx.measureText(name).width), 4);
  ctx.fillStyle = p.muted;
  lines.forEach((line, i) => {
    while (!fitFont(ctx, line, 400, 13, 11, maxW) && line.includes(' · ')) line = line.slice(0, line.lastIndexOf(' · '));
    if (ctx.measureText(line).width <= maxW) ctx.fillText(line, x, 38 + 16 * i);
  });
}

/** Not known yet: the even screen of dots that the poster starts from (.unknown in styles.css). */
function screen(ctx: CanvasRenderingContext2D, { x, y, s }: Item): void {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, s, s);
  ctx.clip();
  ctx.beginPath();
  for (let r = 0; 4 * r < s; r++) {
    for (let c = r % 2; 4 * c < s; c += 2) {
      ctx.moveTo(x + 4 * c + 3.4, y + 4 * r + 2);
      ctx.arc(x + 4 * c + 2, y + 4 * r + 2, 1.4, 0, 2 * Math.PI);
    }
  }
  ctx.fillStyle = palette().hair;
  ctx.fill();
  ctx.restore();
}

/** Frames tiles: a hairline, since a tile that is all zero is as white as the paper; ink around the selected one. */
function frames(ctx: CanvasRenderingContext2D, items: Item[], selected: Item | null): void {
  const p = palette();
  ctx.beginPath();
  for (const it of items) if (it.s >= 8) ctx.rect(it.x - 0.5, it.y - 0.5, it.s + 1, it.s + 1);
  ctx.strokeStyle = p.hair;
  ctx.lineWidth = 1;
  ctx.stroke();
  if (!selected) return;
  ctx.strokeStyle = p.ink;
  ctx.lineWidth = 3;
  ctx.strokeRect(selected.x - 1.5, selected.y - 1.5, selected.s + 3, selected.s + 3);
}

/** The column of the layer that Backpropagation is at: a tinted field under a bar. */
function band(ctx: CanvasRenderingContext2D, x: number, w: number, H: number, fwd: boolean): void {
  const p = palette();
  ctx.fillStyle = p.hair;
  ctx.globalAlpha = 0.4;
  ctx.fillRect(x, 0, w, H);
  ctx.globalAlpha = 1;
  ctx.fillStyle = fwd ? p.ink : p.accent;
  ctx.fillRect(x, 0, w, 4);
}

/** Points at the true class, from the right. */
function pointer(ctx: CanvasRenderingContext2D, x: number, y: number): void {
  ctx.fillStyle = palette().ink;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x + 7, y - 4.5);
  ctx.lineTo(x + 7, y + 4.5);
  ctx.fill();
}

/** Hatches a frozen layer's column, as Architecture hatches its card: its weights stay as they are. */
function hatch(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, hgt: number): void {
  const p = palette();
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, hgt);
  ctx.clip();
  ctx.beginPath();
  for (let t = -hgt; t < w; t += 9) {
    ctx.moveTo(x + t, y + hgt);
    ctx.lineTo(x + t + hgt, y);
  }
  ctx.strokeStyle = p.hair;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.restore();
}

const frozenNames = (n: number) => {
  const out: string[] = [];
  for (let i = 0; i < n; i++) if (store.isFrozen(i)) out.push(layerName(i === n - 1 ? null : store.spec[i], i));
  return out;
};

/**
 * Grid sides of the point-data unit maps. While training: a pass of about 8 ms. Paused: 32². A
 * slow network gets coarser maps rather than a long pass (see Budget).
 */
export const BUDGET_TILES: { running: Budget; paused: Budget } = {
  running: { budget: 8, min: 16, max: 32, cap: 30, floor: 8 },
  paused: { budget: 40, min: 32, max: 32, cap: 150, floor: 12 },
};

interface Tiles {
  res: number;
  r: number;
  dims: 2 | 3;
  axes: [number, number];
  /** Slice position (3-D data). */
  pos: number;
  sliceAxis: number;
  /** Feature values over the plane, n × F. */
  feats: Float32Array;
  /** Per block, n × units (hidden activations, then output logits). */
  acts: Float32Array[];
  probs: Float32Array;
  /** The page network these maps were computed for. */
  net: Network;
  features: string;
  rev: number;
}

/** Colour look-up tables of the current theme: diverging over [−1, 1], sequential over [0, 1]. */
function luts(): { div: Uint8ClampedArray; seq: Uint8ClampedArray } {
  const div = new Uint8ClampedArray(511 * 3);
  const seq = new Uint8ClampedArray(256 * 3);
  const c: RGB = [0, 0, 0];
  for (let i = 0; i < 511; i++) {
    diverging(i / 255 - 1, c);
    div.set(c, 3 * i);
  }
  for (let i = 0; i < 256; i++) {
    sequential(i / 255, c);
    seq.set(c, 3 * i);
  }
  return { div, seq };
}

export function mountNetworkView(): void {
  const root = $('netview');
  const strip = h('div', { class: 'probe-strip', role: 'group', 'aria-label': 'Choose the input digit' });
  const caption = h('span', { class: 'probe-caption' });
  const randomBtn = h('button', { type: 'button', class: 'btn btn-sm', disabled: true }, 'Random test digit');
  const canvas = h('canvas', { role: 'img', 'aria-label': 'Network diagram with activations' }) as HTMLCanvasElement;
  const box = h('div', { class: 'canvas-box nv-box' }, canvas);
  const ramp = (signed: boolean) => {
    const c = h('canvas', { class: 'ramp', 'aria-hidden': 'true' }) as HTMLCanvasElement;
    const paint = () => {
      const ctx = fitCanvas(c, 96, 10);
      for (let i = 0; i < 96; i++) {
        const t = i / 95;
        ctx.fillStyle = css(signed ? diverging(t * 2 - 1) : sequential(t));
        ctx.fillRect(i, 0, 1, 10);
      }
    };
    paint();
    onThemeChange(paint);
    return c;
  };
  const legendNote = h('p', { class: 'hint nv-note' });
  const trueKey = h('span', { class: 'legend-item' });
  const wLabel = h('span', null, 'Weight');
  const aLabel = h('span', null, 'Activation');
  const frozenKey = h('span', { class: 'legend-item nv-frozen-key', hidden: true }, h('i', { class: 'nv-hatch', 'aria-hidden': 'true' }), 'Frozen layer');
  const legend = h(
    'div',
    { class: 'legend' },
    h('span', { class: 'legend-item' }, wLabel, h('span', null, '−'), ramp(true), h('span', null, '+')),
    h('span', { class: 'legend-item' }, aLabel, h('span', null, '0'), ramp(false), h('span', null, 'max')),
    trueKey,
    frozenKey,
  );
  const planeNote = h('p', { class: 'hint nv-plane-note', hidden: true });
  const resNote = h('p', { class: 'hint nv-res-note', hidden: true });
  root.append(h('div', { class: 'probe-row' }, strip, h('div', { class: 'probe-pick' }, randomBtn, caption)), box, legend, legendNote, planeNote, resNote);

  // ── Input picker ──
  const thumbs = new Map<string, HTMLButtonElement>();
  const buildStrip = () => {
    clear(strip);
    thumbs.clear();
    const d = store.data;
    const info = store.info;
    strip.classList.toggle('is-wide', info.kind === 'image');
    strip.setAttribute('aria-label', `Choose the input ${noun(info)}`);
    randomBtn.textContent = `Random test ${noun(info)}`;
    if (!d) {
      // Empty frames keep the place, so that nothing below moves when the pictures come.
      strip.append(...info.classes.map(() => h('span', { class: 'thumb', 'aria-hidden': 'true' }, h('i', { class: 'nv-thumb-blank unknown' }), h('span', { class: 'thumb-label' }, '\u00a0'))));
      randomBtn.disabled = true;
      return;
    }
    for (let k = 0; k < info.classes.length; k++) {
      const i = d.testY.indexOf(k);
      if (i < 0) continue;
      const name = info.classes[k];
      const c = document.createElement('canvas');
      let title: string;
      if (info.kind === 'points') {
        const ctx = fitCanvas(c, 44, 44);
        const p = palette();
        ctx.fillStyle = p.surface;
        ctx.fillRect(0, 0, 44, 44);
        // The class's own mark (shape and colour), as in Decision boundary and Data.
        drawMark(ctx, k, 'train', 22, 22, 8, { color: p.cat[k % 10], ink: p.ink, surface: p.surface });
        title = `Test point #${i} (${name})`;
      } else {
        const x = new Float32Array(d.inputSize);
        for (let j = 0; j < d.inputSize; j++) x[j] = d.testX[i * d.inputSize + j] * d.scale;
        paintSample(c, x, d.input, 2 * d.input.w); // twice its pixels: the strip scales it to its column
        title = info.id === 'mnist' ? `Test digit #${i} (a ${k})` : `Test image #${i} (${name})`;
      }
      const b = h('button', { type: 'button', class: 'thumb', title, 'aria-label': title, 'aria-pressed': 'false' }, c, h('span', { class: 'thumb-label' }, info.glyphs[k])) as HTMLButtonElement;
      b.addEventListener('click', () => setProbe(testProbe(d, i)));
      thumbs.set(`test:${i}`, b);
      strip.append(b);
    }
    randomBtn.disabled = false;
    syncStrip();
  };
  randomBtn.addEventListener('click', () => {
    const d = store.data;
    if (!d) return;
    setProbe(testProbe(d, Math.floor(Math.random() * d.testY.length)));
  });
  const syncStrip = () => {
    const key = store.probe?.key;
    for (const [k, b] of thumbs) b.setAttribute('aria-pressed', String(k === key));
    caption.textContent = store.probe?.caption ?? (store.data ? '' : 'Loading…');
  };

  let hits: Hit[] = [];
  /** Point data: the network has more weights than LINES, and only the strongest are drawn. */
  let linesCapped = false;
  const LINES = 1200;

  /** Frozen layers' tooltips and labels. */
  const FROZEN_TIP = '\nFrozen: training leaves this layer’s weights alone.';
  const syncFrozenKey = (n: number) => {
    frozenKey.hidden = !frozenNames(n).length;
  };

  /** Fills the box; a network of many layers on a phone gets a wider drawing, to scroll. */
  const size = (cols: number, wish: (w: number) => number) => {
    const avail = box.clientWidth || 400;
    // The section may be taller than the drawing asks for (the pad beside it is): then it grows.
    const min = `${Math.round(wish(avail))}px`;
    if (box.style.minHeight !== min) box.style.minHeight = min;
    return { W: Math.max(avail, cols * 42), H: box.clientHeight };
  };
  /** Fields behind the columns: the layer that Backpropagation is at, and the frozen ones. */
  const marks = (ctx: CanvasRenderingContext2D, cols: Col[], extra: number, H: number) => {
    const last = cols.length - 1;
    const area = (i: number): [number, number] => [cols[i].x - 8, cols[i].w + 16 + (i === last ? extra : 0)];
    const hl = store.highlight;
    if (hl) band(ctx, ...area(Math.min(last, hl.block + 1)), H, hl.dir === 'fwd');
    for (let i = 0; i < last; i++) {
      if (!store.isFrozen(i)) continue;
      const [x, w] = area(i + 1);
      hatch(ctx, x, HEAD - 6, w, H - HEAD + 6);
    }
  };
  /** The heads of the columns; a click on one shows that layer in Weights. */
  const heads = (ctx: CanvasRenderingContext2D, cols: Col[], extra: number, input: [string, [string, string]], info: DatasetInfo) => {
    cols.forEach((c, i) => {
      const w = (i < cols.length - 1 ? cols[i + 1].x : c.x + c.w + extra) - c.x - (i < cols.length - 1 ? 8 : 0);
      if (i === 0) {
        drawHeader(ctx, c.x, ...input, false, w);
        return;
      }
      const block = i - 1;
      const spec = i === cols.length - 1 ? null : store.spec[block];
      const name = layerName(spec, block);
      drawHeader(ctx, c.x, name, headerLines(spec, info, store.isFrozen(block)), store.selected === block, w);
      hits.push({ x: c.x, y: 0, w: Math.min(w, 110), h: HEAD - 12, block, unit: null, text: `${name}: show its weights` });
    });
  };

  // ── Images ──
  const renderImages = () => {
    const p = palette();
    const info = store.info;
    const net = store.net;
    const blocks = net.blocks;
    const probe = store.probe;
    const shape = net.arch.input;
    const K = net.classes;
    const fits = !!probe && probe.x.length === net.inputSize;
    if (fits) net.forward(probe.x);
    const named = info.id !== 'mnist';
    const { W, H } = size(blocks.length + 1, (w) => clamp(1.1 * w, 420, 560));
    const ctx = fitCanvas(canvas, W, H);
    hits = [];
    canvas.dataset.view = 'image';
    const frozen = frozenNames(blocks.length);
    canvas.dataset.frozen = frozen.join(',');
    syncFrozenKey(blocks.length);
    canvas.setAttribute(
      'aria-label',
      `Network diagram: the ${shape.h}×${shape.w} ${shape.c === 3 ? 'colour' : 'grey'} input, the activations of every layer for it, and the output probabilities for ${K} classes.${frozen.length ? ` Frozen: ${frozen.join(', ')}.` : ''}`,
    );

    // Beside the output tiles: the class and how sure the network is of it.
    const extra = named ? clamp(0.17 * W, 72, 130) : clamp(0.16 * W, 48, 130);
    const upTo = (n: number, steps: [number, number][], more: number) => steps.find(([m]) => n <= m)?.[1] ?? more;
    const cols = layOut(
      [
        { n: 1, share: 1.5, max: 190 },
        ...blocks.map((b, i): Want => {
          if (b.kind === 'conv') return { n: b.spec.filters, share: upTo(b.spec.filters, [[10, 1], [20, 1.6], [40, 2.1]], 2.6), max: 90 };
          if (i === blocks.length - 1) return { n: K, share: 0.6, max: 44, single: true };
          return { n: b.spec.units, share: upTo(b.spec.units, [[16, 0.5], [32, 0.85], [64, 1.1]], 1.6), max: 40 };
        }),
      ],
      W, extra, clamp(0.07 * W, 16, 60), HEAD, H - HEAD - 4,
    );
    const layouts = cols.map((c) => c.items);
    marks(ctx, cols, extra, H);

    // Connections run between column edges so they never cross a neighbouring map.
    const left = cols.map((c) => c.x);
    const right = cols.map((c) => c.x + c.w);
    const maxLines = 3500;
    for (let i = 0; i < blocks.length; i++) {
      const b = blocks[i];
      const src = layouts[i];
      const dst = layouts[i + 1];
      const st = strengths(b);
      let m = 0;
      const all: number[] = [];
      for (const row of st) for (const v of row) {
        const a = Math.abs(v);
        if (a > m) m = a;
        all.push(a);
      }
      if (m === 0) continue;
      let thresh = 0;
      if (all.length > maxLines) {
        all.sort((a, b2) => b2 - a);
        thresh = all[maxLines];
      }
      const buckets = 6;
      for (const sign of [1, -1]) {
        for (let q = 0; q < buckets; q++) {
          ctx.beginPath();
          let any = false;
          for (let j = 0; j < st.length; j++) {
            const row = st[j];
            const t = dst[j];
            if (!t) continue;
            for (let c = 0; c < row.length; c++) {
              const v = row[c];
              if (sign > 0 ? v <= 0 : v >= 0) continue;
              const a = Math.abs(v);
              if (a < thresh) continue;
              const bucket = Math.min(buckets - 1, Math.floor((a / m) * buckets));
              if (bucket !== q) continue;
              const s = src[Math.min(c, src.length - 1)];
              ctx.moveTo(right[i] + 2, s.y + s.s / 2);
              ctx.lineTo(left[i + 1] - 2, t.y + t.s / 2);
              any = true;
            }
          }
          if (!any) continue;
          ctx.strokeStyle = sign > 0 ? p.accent : p.neg;
          ctx.globalAlpha = 0.05 + 0.6 * Math.pow((q + 1) / buckets, 1.6);
          ctx.lineWidth = q >= buckets - 2 ? 1.4 : 1;
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1;
    }

    heads(ctx, cols, extra, ['Input', [`${shape.h}×${shape.w}`, shape.c === 3 ? 'colour' : 'grey']], info);

    // Input
    const inItem = layouts[0][0];
    if (fits) drawSample(ctx, probe!.x, shape, inItem.x, inItem.y, inItem.s, inItem.s);
    else screen(ctx, inItem);
    frames(ctx, [inItem], null);
    hits.push({ x: inItem.x, y: inItem.y, w: inItem.s, h: inItem.s, block: -1, unit: null, text: `Input · ${shape.h}×${shape.w}${shape.c === 3 ? ' colour' : ''} pixels\n${probe?.caption ?? ''}` });

    // Signed activations (tanh, linear, Leaky ReLU layers) use the red/blue ramp: the legend says so.
    let anySigned = false;
    blocks.forEach((b, i) => {
      const items = layouts[i + 1];
      const out = b.out;
      const signed = hasNegative(out);
      const max = maxAbs(out) || 1;
      const isOut = i === blocks.length - 1;
      if (!isOut && signed) anySigned = true;
      const name = layerName(isOut ? null : store.spec[i], i);
      const fz = store.isFrozen(i) ? FROZEN_TIP : '';
      if (b.kind === 'conv') {
        const { h: Hh, w: Ww } = b.outShape;
        const HW = Hh * Ww;
        items.forEach((it, f) => {
          if (fits) drawMap(ctx, out, f * HW, Hh, Ww, it.x, it.y, it.s, it.s, signed, max);
          else screen(ctx, it);
          let mx = -Infinity;
          let mean = 0;
          for (let k = 0; k < HW; k++) {
            const v = out[f * HW + k];
            mean += v;
            if (v > mx) mx = v;
          }
          hits.push({
            x: it.x, y: it.y, w: it.s, h: it.s, block: i, unit: f,
            text: `${name} · filter ${f + 1}\n${Hh}×${Ww} map · max ${fixed(mx, 3)} · mean ${fixed(mean / HW, 3)}\nColour scale: ${signed ? '±' : '0 … '}${fixed(max, 3)}, shared by this layer${fz}`,
          });
        });
      } else if (isOut) {
        const probs = net.probs;
        let best = 0;
        for (let k = 1; k < K; k++) if (probs[k] > probs[best]) best = k;
        const s = items[0].s;
        const nameX = items[0].x + s + 10;
        const barX = named ? nameX : nameX + 18;
        const barW = Math.max(12, W - barX - 13);
        items.forEach((it, k) => {
          const pk = fits ? probs[k] : 0;
          const top = k === best && fits;
          const mid = it.y + s / 2;
          if (fits) {
            ctx.fillStyle = css(sequential(pk));
            ctx.fillRect(it.x, it.y, s, s);
          } else screen(ctx, it);
          ctx.textAlign = 'left';
          ctx.fillStyle = top ? p.ink : p.muted;
          const by = named ? mid + 5 : mid - 4;
          if (named) {
            ctx.textBaseline = 'alphabetic';
            fitFont(ctx, info.classes[k], top ? 800 : 500, 13, 11, barW + 13);
            ctx.fillText(info.classes[k], nameX, mid, barW + 13);
          } else {
            ctx.textBaseline = 'middle';
            ctx.font = `${top ? 800 : 500} 15px ${SANS}`;
            ctx.fillText(info.glyphs[k], nameX, mid + 1);
          }
          const bh = named ? 5 : 8;
          ctx.fillStyle = p.hair;
          ctx.fillRect(barX, by, barW, bh);
          ctx.fillStyle = p.ink;
          ctx.fillRect(barX, by, barW * pk, bh);
          if (probe?.label === k) pointer(ctx, barX + barW + 4, by + bh / 2);
          const what = info.id === 'mnist' ? `digit ${k}` : info.classes[k];
          hits.push({
            x: it.x, y: it.y, w: W - it.x, h: it.s, block: i, unit: k,
            text: `Output · ${what}${probe?.label === k ? ' (true label)' : ''}\nlogit ${fits ? fixed(b.z[k], 3) : '—'} · p = ${fits ? (probs[k] * 100).toFixed(1) : '—'}%${fz}`,
          });
        });
      } else {
        const z = b.z;
        items.forEach((it, j) => {
          if (fits) {
            const v = out[j] / max;
            ctx.fillStyle = css(signed ? diverging(v) : sequential(v));
            ctx.fillRect(it.x, it.y, it.s, it.s);
          } else screen(ctx, it);
          hits.push({ x: it.x, y: it.y, w: it.s, h: it.s, block: i, unit: j, text: `${name} · unit ${j + 1}\nz = ${fixed(z[j], 3)} · a = ${fixed(out[j], 3)}\nColour scale: ${signed ? '±' : '0 … '}${fixed(max, 3)}, shared by this layer${fz}` });
        });
      }
      frames(ctx, items, store.selected === i && store.selectedUnit !== null ? (items[store.selectedUnit] ?? null) : null);
    });
    wLabel.textContent = anySigned ? 'Weight or activation' : 'Weight';
    aLabel.textContent = anySigned ? 'Activation ≥ 0' : 'Activation';
    legend.dataset.signed = String(anySigned);
  };

  // ── Points: every unit over the plane ──
  const ev = new Evaluator();
  const cost = new Cost();
  let tiles: Tiles | null = null;
  let tileRev = 0;
  let job: { job: GridJob; coords: Float32Array; res: number; r: number; dims: 2 | 3; axes: [number, number]; pos: number; sliceAxis: number } | null = null;
  /** Main-thread time of the pass under way (evaluation, painting the maps, drawing). */
  let passMs = 0;

  /** The maps of the current network, or null while they are being computed for a new one. */
  const currentTiles = () => (tiles && tiles.net === store.net && tiles.features === store.features.join() ? tiles : null);

  const startTiles = (d: Data) => {
    const dims = d.points!.dims;
    const r = pointDomain(d);
    const axes: [number, number] = dims === 2 ? [0, 1] : sliceAxes(slice.axis);
    const fixedAt = [0, 0, 0];
    if (dims === 3) fixedAt[slice.axis] = slice.pos;
    // A network that takes long per point gets coarser maps.
    const res = cost.res(store.running ? BUDGET_TILES.running : BUDGET_TILES.paused, 2);
    ev.sync();
    const coords = gridCoords(dims, res, r, axes, fixedAt);
    job = { job: new GridJob(ev.ev, coords, dims, true), coords, res, r, dims, axes, pos: slice.pos, sliceAxis: slice.axis };
  };

  /** Runs one slice of the tile pass; true when the maps are done. */
  const stepTiles = (): boolean => {
    if (!job) return false;
    if (!job.job.step(sliceMs(), cost.perPoint)) return false;
    const J = job;
    job = null;
    cost.add(J.job.busy, J.res * J.res);
    tiles = {
      res: J.res, r: J.r, dims: J.dims, axes: J.axes, pos: J.pos, sliceAxis: J.sliceAxis,
      feats: featurize(J.coords, J.dims, store.features),
      acts: J.job.acts!,
      probs: J.job.probs!,
      net: store.net,
      features: store.features.join(),
      rev: ++tileRev,
    };
    canvas.dataset.weights = String(store.weightsRev);
    canvas.dataset.res = String(J.res);
    return true;
  };

  // ── One picture holding every map (an atlas), repainted only when the maps change ──
  const atlas = document.createElement('canvas');
  let atlasKey = '';
  let atlasCols = 1;
  /** Colour scale of each map, for the tooltips: [feature, hidden layer 0, …]. */
  let scales: { max: number; signed: boolean }[][] = [];
  const paintAtlas = (T: Tiles) => {
    const p = palette();
    const key = `${T.rev}:${p.surface}:${p.ink}:${p.accent}:${p.neg}:${p.cat.join()}`;
    if (key === atlasKey) return;
    atlasKey = key;
    const net = T.net;
    const blocks = net.blocks;
    const F = store.features.length;
    const K = net.classes;
    const hidden = blocks.slice(0, -1).map((b) => b.out.length);
    const N = F + hidden.reduce((a, b) => a + b, 0) + K;
    const R = T.res;
    const S = R + 2; // one pixel of padding around each map (edge copied), so smoothing never bleeds
    atlasCols = Math.max(1, Math.ceil(Math.sqrt(N)));
    const rows = Math.ceil(N / atlasCols);
    atlas.width = atlasCols * S;
    atlas.height = rows * S;
    const actx = atlas.getContext('2d')!;
    const img = actx.createImageData(atlas.width, atlas.height);
    const px = img.data;
    const AW = atlas.width;
    const { div, seq } = luts();
    let t = 0;
    const put = (colour: (q: number, out: Uint8ClampedArray, o: number) => void) => {
      const ox = (t % atlasCols) * S;
      const oy = Math.floor(t / atlasCols) * S;
      t++;
      for (let yy = 0; yy < S; yy++) {
        const sy = Math.min(R - 1, Math.max(0, yy - 1));
        for (let xx = 0; xx < S; xx++) {
          const sx = Math.min(R - 1, Math.max(0, xx - 1));
          const o = 4 * ((oy + yy) * AW + ox + xx);
          colour(sy * R + sx, px, o);
          px[o + 3] = 255;
        }
      }
    };
    const ramp = (v: number, signed: boolean, out: Uint8ClampedArray, o: number) => {
      if (signed) {
        const i = 3 * Math.round(255 * (Math.max(-1, Math.min(1, v)) + 1));
        out[o] = div[i];
        out[o + 1] = div[i + 1];
        out[o + 2] = div[i + 2];
      } else {
        const i = 3 * Math.round(255 * Math.max(0, Math.min(1, v)));
        out[o] = seq[i];
        out[o + 1] = seq[i + 1];
        out[o + 2] = seq[i + 2];
      }
    };
    scales = [];
    // Features: each on its own range over the whole domain (a constant slice shows its value).
    const fsc = store.features.map((id) => featureScale(id, T.r));
    scales.push(fsc);
    for (let f = 0; f < F; f++) {
      const { max, signed } = fsc[f];
      const inv = 1 / (max || 1);
      put((q, out, o) => ramp(T.feats[q * F + f] * inv, signed, out, o));
    }
    // Hidden units: one scale per layer.
    hidden.forEach((units, i) => {
      const A = T.acts[i];
      const signed = hasNegative(A);
      const max = robustScale(A);
      scales.push([{ max, signed }]);
      const inv = 1 / max;
      for (let j = 0; j < units; j++) put((q, out, o) => ramp(A[q * units + j] * inv, signed, out, o));
    });
    // Classes: probability, from the surface toward the class colour.
    const rgb = p.rgb;
    for (let k = 0; k < K; k++) {
      const c = rgb.cat[k % 10];
      put((q, out, o) => {
        const a = 0.85 * T.probs[q * K + k];
        out[o] = rgb.surface[0] + (c[0] - rgb.surface[0]) * a;
        out[o + 1] = rgb.surface[1] + (c[1] - rgb.surface[1]) * a;
        out[o + 2] = rgb.surface[2] + (c[2] - rgb.surface[2]) * a;
      });
    }
    actx.putImageData(img, 0, 0);
  };
  /** Draws map number `t` of the atlas into `it`. */
  const blit = (ctx: CanvasRenderingContext2D, T: Tiles, t: number, it: Item) => {
    const S = T.res + 2;
    ctx.drawImage(atlas, (t % atlasCols) * S + 1, Math.floor(t / atlasCols) * S + 1, T.res, T.res, it.x, it.y, it.s, it.s);
  };

  const renderPoints = () => {
    const d = store.data;
    const p = palette();
    const info = store.info;
    const net = store.net;
    const blocks = net.blocks;
    const K = net.classes;
    const probe = store.probe;
    const fits = netFits() && !!d?.points;
    const pfits = fits && !!probe && probe.x.length === net.inputSize;
    if (pfits) net.forward(probe!.x);
    hits = [];
    canvas.dataset.view = 'points';
    const T = fits ? currentTiles() : null;
    box.classList.toggle('unknown', !T);
    if (!T) {
      const { W, H } = size(1, (w) => clamp(1.1 * w, 420, 560));
      fitCanvas(canvas, W, H);
      return;
    }
    paintAtlas(T);
    const F = store.features.length;
    const defs = featureDefs(T.dims, store.features);
    const counts = [F, ...blocks.map((b) => (b.kind === 'dense' ? b.spec.units : 0))];
    // Tiles half as far apart as they are wide; a layer of more than 8 units folds into stacks.
    const N = counts.length;
    const unit = (box.clientWidth || 400) / (1.5 * N - 0.5);
    const { W, H } = size(N, (w) => clamp(HEAD + Math.min(8, Math.max(...counts)) * (Math.min(unit, 64) + 26), 300, Math.max(460, 1.5 * w)));
    const wants = counts.map((n, i): Want => ({ n, share: n <= 8 || i === 0 ? 1 : n <= 16 ? 1.7 : n <= 32 ? 2.2 : 3, max: 104, lab: i === N - 1 ? 38 : 18, single: i === N - 1 }));
    const minGap = (0.5 * W) / (1.5 * N - 0.5);
    let cols = layOut(wants, W, 0, minGap, HEAD, H - HEAD - 2);
    // One size of tile for all hidden layers that stand in a single stack.
    const alike = wants.map((w, i) => i > 0 && i < N - 1 && w.n <= 8);
    const s0 = Math.min(...cols.filter((_, i) => alike[i]).map((c) => c.items[0].s));
    if (s0 >= WORDS_FROM) cols = layOut(wants.map((w, i) => (alike[i] ? { ...w, max: s0 } : w)), W, 0, minGap, HEAD, H - HEAD - 2);
    const layouts = cols.map((c) => c.items);
    const ctx = fitCanvas(canvas, W, H);
    const nTiles = counts.reduce((a, b) => a + b, 0);
    canvas.dataset.tiles = String(nTiles);
    const sliceName = `${axisName(T.sliceAxis)} = ${fixed(T.pos, 2)}`;
    const planeName = T.dims === 2 ? 'the input plane' : `the slice ${sliceName}`;
    const frozen = frozenNames(blocks.length);
    canvas.dataset.frozen = frozen.join(',');
    syncFrozenKey(blocks.length);
    canvas.setAttribute(
      'aria-label',
      `Network diagram: ${nTiles} small maps, one per input feature, hidden unit and class, each showing its value over ${planeName}; lines show the weights between them.${frozen.length ? ` Frozen: ${frozen.join(', ')}.` : ''}`,
    );

    marks(ctx, cols, 0, H);

    // Connections: one curve per weight, width and colour by sign and size, stroked in a few
    // batches of similar weights. Drawing them is most of the cost of a redraw (rasterising
    // thousands of curves), so a large network shows only its strongest LINES weights, shared
    // among the layers by size.
    const BUCKETS = 8;
    const totalW = blocks.reduce((a, b) => a + (b.kind === 'dense' ? b.W.length : 0), 0);
    linesCapped = totalW > LINES;
    for (let i = 0; i < blocks.length; i++) {
      const b = blocks[i];
      if (b.kind !== 'dense') continue;
      const src = layouts[i];
      const dst = layouts[i + 1];
      const n = b.inSize;
      const absW = new Float32Array(b.W.length);
      for (let q = 0; q < b.W.length; q++) absW[q] = Math.abs(b.W[q]);
      let m = 0;
      for (let q = 0; q < absW.length; q++) if (absW[q] > m) m = absW[q];
      if (m === 0) continue;
      let thresh = 0;
      const keep = linesCapped ? Math.max(48, Math.floor((LINES * absW.length) / totalW)) : absW.length;
      if (absW.length > keep) thresh = absW.slice().sort()[absW.length - keep];
      const paths: Path2D[][] = [[], []];
      for (let s = 0; s < 2; s++) for (let q = 0; q < BUCKETS; q++) paths[s].push(new Path2D());
      const used = new Uint8Array(2 * BUCKETS);
      for (let q = 0; q < b.W.length; q++) {
        if (absW[q] < thresh || absW[q] === 0) continue;
        const j = Math.floor(q / n);
        const c = q % n;
        const s = src[c];
        const t = dst[j];
        if (!s || !t) continue;
        const sign = b.W[q] >= 0 ? 0 : 1;
        const bucket = Math.min(BUCKETS - 1, Math.floor((absW[q] / m) * BUCKETS));
        const x1 = s.x + s.s + 1;
        const y1 = s.y + s.s / 2;
        const x2 = t.x - 1;
        const y2 = t.y + t.s / 2;
        const mx = (x1 + x2) / 2;
        const path = paths[sign][bucket];
        path.moveTo(x1, y1);
        path.bezierCurveTo(mx, y1, mx, y2, x2, y2);
        used[sign * BUCKETS + bucket] = 1;
      }
      for (let q = 0; q < BUCKETS; q++) {
        const a = (q + 0.5) / BUCKETS;
        for (let s = 0; s < 2; s++) {
          if (!used[s * BUCKETS + q]) continue;
          ctx.strokeStyle = s === 0 ? p.accent : p.neg;
          ctx.globalAlpha = 0.18 + 0.7 * a;
          ctx.lineWidth = 0.4 + 3.4 * a;
          ctx.stroke(paths[s][q]);
        }
      }
      ctx.globalAlpha = 1;
    }

    heads(ctx, cols, 0, ['Features', [`${F} input${F === 1 ? '' : 's'}`, T.dims === 2 ? `of ${axisName(0)}, ${axisName(1)}` : sliceName]], info);

    const r = T.r;
    const pc = probe?.coords;
    // The current input: an ink cross on a surface halo (it reads by its shape on any colour).
    const crosses = new Map<string, number[]>();
    // On the slice by the same rule as the slice map of Decision boundary.
    const probeOn = !!pc && pc.length === T.dims && (T.dims === 2 || onCurrentSlice(pc, r));
    canvas.dataset.probeOn = pc && pc.length === T.dims ? (probeOn ? '1' : '0') : '';
    const marker = (it: Item) => {
      if (!pc || pc.length !== T.dims || it.s < 18) return;
      const u = pc[T.axes[0]];
      const v = pc[T.axes[1]];
      const on = probeOn;
      const x = it.x + ((u + r) / (2 * r)) * it.s;
      const y = it.y + ((r - v) / (2 * r)) * it.s;
      if (x < it.x || x > it.x + it.s || y < it.y || y > it.y + it.s) return;
      const size = Math.round(2 * Math.max(3, Math.min(5, it.s / 12))) / 2;
      const key = `${size}:${on ? 1 : 0}`;
      let xy = crosses.get(key);
      if (!xy) crosses.set(key, (xy = []));
      xy.push(x, y);
    };
    /** Words under the tiles: what it is on the left, its value beside it or below. */
    const words: { it: Item; text: string; dy?: number; right?: boolean; strong?: boolean }[] = [];
    const planeTip = T.dims === 2 ? 'Map: its value over the plane' : `Map: its value over the slice ${sliceName}`;
    const scaleText = (sc: { max: number; signed: boolean }) => `${sc.signed ? '±' : '0 … '}${fixed(sc.max, 2)}`;

    // Feature tiles
    let t = 0;
    ctx.imageSmoothingEnabled = false;
    layouts[0].forEach((it, f) => {
      blit(ctx, T, t++, it);
      marker(it);
      const xv = pfits ? probe!.x[f] : NaN;
      words.push({ it, text: defs[f].label, strong: true });
      if (it.s >= 64 && pfits) words.push({ it, text: fixed(xv, 2), right: true });
      hits.push({
        x: it.x, y: it.y, w: it.s, h: it.s, block: -1, unit: f,
        text: `Feature ${defs[f].label}: ${defs[f].title}\nFor the current input: ${fixed(xv, 3)}\n${planeTip}\nColour scale: ${scaleText(scales[0][f])}, the feature’s range over the whole ${T.dims === 2 ? 'plane' : 'cube'}`,
      });
    });
    canvas.dataset.slice = T.dims === 3 ? `${T.sliceAxis}:${T.pos.toFixed(2)}` : '';
    canvas.dataset.featureTiles = layouts[0].map((it) => `${it.x} ${it.y} ${it.s}`).join(';');
    canvas.dataset.columns = cols.map((c) => `${c.x} ${c.w}`).join(';');
    frames(ctx, layouts[0], null);

    // Hidden units and output
    const chosen = (i: number, items: Item[]) => (store.selected === i && store.selectedUnit !== null ? (items[store.selectedUnit] ?? null) : null);
    blocks.forEach((b, i) => {
      const items = layouts[i + 1];
      const isOut = i === blocks.length - 1;
      const name = layerName(isOut ? null : store.spec[i], i);
      const fz = store.isFrozen(i) ? FROZEN_TIP : '';
      if (!isOut) {
        const sc = scales[1 + i][0];
        items.forEach((it, j) => {
          blit(ctx, T, t++, it);
          marker(it);
          if (pfits) words.push({ it, text: fixed(b.out[j], 2) });
          hits.push({
            x: it.x, y: it.y, w: it.s, h: it.s, block: i, unit: j,
            text: `${name} · unit ${j + 1}\nFor the current input: z = ${pfits ? fixed(b.z[j], 3) : '—'} · a = ${pfits ? fixed(b.out[j], 3) : '—'}\n${planeTip}\nColour scale: ${scaleText(sc)}, shared by this layer${fz}`,
          });
        });
        frames(ctx, items, chosen(i, items));
        return;
      }
      const probs = net.probs;
      let best = 0;
      for (let k = 1; k < K; k++) if (probs[k] > probs[best]) best = k;
      ctx.imageSmoothingEnabled = true;
      items.forEach((it, k) => {
        blit(ctx, T, t++, it);
        marker(it);
        const strong = pfits && k === best;
        words.push({ it, text: info.classes[k], strong });
        if (pfits) words.push({ it, text: `${(100 * probs[k]).toFixed(0)}%`, dy: 17, strong });
        if (probe?.label === k) pointer(ctx, it.x + it.s - 7, it.y + it.s + 26.5);
        hits.push({
          x: it.x, y: it.y, w: it.s, h: it.s, block: i, unit: k,
          text: `Output · ${info.classes[k]}${probe?.label === k ? ' (true class)' : ''}\nFor the current input: logit ${pfits ? fixed(b.z[k], 3) : '—'} · p = ${pfits ? (100 * probs[k]).toFixed(1) : '—'}%\nMap: probability of ${info.classes[k]} over ${T.dims === 2 ? 'the plane' : 'the slice'}, 0 to 100%${fz}`,
        });
      });
      frames(ctx, items, chosen(i, items));
    });
    ctx.imageSmoothingEnabled = true;
    for (const [key, xy] of crosses) {
      const [size, on] = key.split(':').map(Number);
      probeCrosses(ctx, xy, size, p.ink, p.surface, !on);
    }
    ctx.textBaseline = 'alphabetic';
    for (const { it, text, dy = 0, right, strong } of words) {
      if (!it.lab) continue;
      ctx.textAlign = right ? 'right' : 'left';
      ctx.fillStyle = strong ? p.ink : p.muted;
      fitFont(ctx, text, strong ? 700 : 500, 13, 11, it.s);
      ctx.fillText(text, right ? it.x + it.s : it.x, it.y + it.s + 14 + dy);
    }
    resNote.hidden = T.res >= 16;
    if (!resNote.hidden) resNote.textContent = `To keep the page responsive, the maps are computed on a coarse ${T.res} × ${T.res} grid${store.running ? ' while the network trains' : ''}.`;
  };

  const setText = (el: HTMLElement, t: string) => {
    if (el.textContent !== t) el.textContent = t;
  };
  const syncNotes = () => {
    const info = store.info;
    const pts = info.kind === 'points';
    planeNote.hidden = !pts;
    setText(trueKey, info.id === 'mnist' ? '◂ True digit' : '◂ True class');
    if (pts) {
      const where = info.dims === 3 ? `over the slice ${axisName(slice.axis)} = ${fixed(slice.pos, 2)} of the cube, which you can move in Decision boundary` : `over the whole plane, ${axisName(0)} across and ${axisName(1)} up`;
      setText(planeNote, `Each tile maps one feature, unit or class ${where}. The cross marks the current input, the number below is the value there. Features are coloured over their full range, the units of a layer on one scale. The output maps are different: they show how likely each class is, in the colour of that class.`);
      setText(legendNote, linesCapped ? `Lines are the strongest ${LINES.toLocaleString('en-US')} weights: thicker means larger.` : 'Lines are weights: thicker means larger.');
      setText(wLabel, 'Weight or unit’s value');
      setText(aLabel, 'Value ≥ 0');
    } else {
      box.classList.remove('unknown');
      setText(legendNote, 'Lines are weights, summed where they join whole maps.');
      setText(wLabel, 'Weight');
      setText(aLabel, 'Activation');
      resNote.hidden = true;
    }
  };

  const render = (evaluate: boolean, draw: boolean): boolean => {
    if (store.info.kind !== 'points') {
      job = null;
      renderImages();
      return false;
    }
    const d = store.data;
    if (!netFits() || !d?.points) {
      job = null;
      renderPoints();
      return false;
    }
    const t0 = performance.now();
    if (job && !ev.current) job = null; // made for a network that is gone
    if (!job && (evaluate || !currentTiles())) {
      startTiles(d);
      passMs = 0;
    }
    const inPass = !!job;
    const fresh = stepTiles();
    if (fresh || draw) {
      renderPoints();
      syncNotes();
      live.noteDraw(t0, performance.now() - t0);
    }
    // Every millisecond of a pass counts against the budget: evaluation, painting, drawing, and
    // the browser rasterising the drawing afterwards (Live.drawCost).
    if (inPass) passMs += performance.now() - t0;
    if (fresh) {
      live.gap = Math.max(100, 4 * (passMs + live.drawCost));
      canvas.dataset.ms = passMs.toFixed(1);
    }
    return job !== null;
  };
  const live = new Live(box, render);

  const hitAt = (e: MouseEvent) => {
    const r = canvas.getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    return hits.find((t) => x >= t.x - 2 && x <= t.x + t.w + 2 && y >= t.y - 2 && y <= t.y + t.h + 2) ?? null;
  };
  canvas.addEventListener('mousemove', (e) => {
    const t = hitAt(e);
    canvas.style.cursor = t && t.block >= 0 ? 'pointer' : 'default';
    if (t) showTip(t.text, e.clientX, e.clientY);
    else hideTip();
  });
  canvas.addEventListener('mouseleave', hideTip);
  canvas.addEventListener('click', (e) => {
    const t = hitAt(e);
    if (t && t.block >= 0) select(t.block, t.unit);
  });

  const again = () => live.request(true);
  const redraw = () => live.request(false);
  new ResizeObserver(redraw).observe(box);
  onThemeChange(() => {
    buildStrip();
    redraw();
  });
  store.on('weights', again);
  store.on('model', () => {
    job = null;
    live.restart();
  });
  store.on('data', () => {
    tiles = null;
    job = null;
    buildStrip();
    live.restart();
  });
  for (const ev2 of ['probe', 'select', 'highlight', 'frozen'] as const) store.on(ev2, redraw);
  store.on('probe', syncStrip);
  store.on('dataset', () => {
    tiles = null;
    job = null;
    syncNotes();
    buildStrip();
    redraw();
  });
  let wasRunning = false;
  store.on('status', () => {
    // Full-size maps again once training pauses.
    if (wasRunning && !store.running && store.info.kind === 'points') again();
    wasRunning = store.running;
  });
  onSlice(() => {
    syncNotes();
    if (store.info.kind === 'points' && store.info.dims === 3) again();
  });
  syncNotes();
  again();
}
