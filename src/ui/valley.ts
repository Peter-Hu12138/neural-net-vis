import './valley.css';
import { applyWeights, previewWeight } from '../actions';
import { fixed, sig } from '../analysis/stats';
import {
  allWeights,
  checkSlopes,
  finish,
  floorOf,
  gradientSliced,
  heaviest,
  largestDifference,
  lossCurve,
  lossSliced,
  niceRange,
  NUDGE,
  onCurve,
  slopeOf,
  slopeSliced,
  valleyRates,
  weightAt,
  type Batch,
  type SlopeCheck,
  type WeightRef,
} from '../analysis/valley';
import { noun, sampleInput } from '../data/datasets';
import { featureDefs } from '../data/features';
import { Network } from '../nn/network';
import { Rng } from '../nn/rng';
import { store } from '../store';
import { sliceMs } from './boundary2d';
import { layerName } from './builder';
import { clear, h, int, selectField } from './dom';
import { fitCanvas } from './draw';
import { keepFocus } from './focus';
import { drawUnknown } from './qq';
import { onThemeChange, palette, SANS } from './theme';

/**
 * One weight at a time: the loss for every value it could take, the slope backpropagation reports
 * at its present value, and the step gradient descent takes from there. The weight belongs to the
 * page's own network, so moving it here changes every other section.
 */


/** Examples the loss is measured on: all of a small point set, a few images (each costs far more). */
const POINTS = 400;
const IMAGES = { few: 20, some: 40 };
/** Weights from which a network gets the smaller number of images. */
const LARGE = 40_000;
/** Values along the curve, for a small and for a large network. */
const VALUES = { small: 81, large: 41 };
/** Weights compared in search of the most important one. */
const COMPARED = { small: 200, large: 16 };
/** Weights times examples up to which everything is measured at once, within a frame. */
const SMALL = 100_000;
/** Weights the gradient check covers: all of them up to this many, else a random sample. */
const CHECKED = 300;
const SAMPLED = 40;
/** Steps "Walk down" takes at most. */
const WALK_STEPS = 12;
const PAD = { l: 44, r: 14, t: 26, b: 44 };

export interface Valley {
  /** Turns to the weight that matters most in the network now on the page, and measures its curve. */
  heaviest(): Promise<void>;
  /** Moves the weight to a value, as a drag would. */
  moveTo(value: number): Promise<void>;
  setRate(which: Pace): void;
  /** Steps downhill until the floor is reached, as "Walk down" does. */
  walk(): Promise<void>;
  /** One step against the slope. `past`: it went beyond the lowest point of the curve. */
  step(): Promise<{ past: boolean }>;
  /** The weight's present value. */
  value(): number;
  /** Compares every slope of a small network (a sample of a large one) with a measured one. */
  check(): Promise<{ checked: number; places: number }>;
  /** The loss at the weight's present value (NaN until measured). */
  loss(): number;
  /** What came of the last move, in words. */
  report(): string;
}

type Pace = 'crawl' | 'walk' | 'leap';
const PACES: Pace[] = ['crawl', 'walk', 'leap'];

export function mountValley(root: HTMLElement): Valley {
  // ── Page elements ──
  const lead = h('p', { class: 'valley-lead' });
  const name = h('span', { class: 'valley-name', id: 'valley-name' }, '…');
  const layerWrap = h('span');
  const another = h('button', { type: 'button', class: 'btn btn-sm', id: 'valley-another', title: 'Look at another weight of this layer' }, 'Another weight');
  const key = h('button', { type: 'button', class: 'btn btn-sm', id: 'valley-key', title: 'The weight of this layer that would raise the loss most if it were 0' }, 'Most important');
  const canvas = h('canvas', {
    class: 'valley-plot',
    role: 'slider',
    tabindex: '0',
    'aria-label': 'Value of this weight. The plot shows the loss for every value',
  }) as HTMLCanvasElement;
  const box = h('div', { class: 'valley-plot-box' }, canvas);
  const kpi = (label: string, title: string) => {
    const b = h('b', null, '—');
    return { el: h('div', { class: 'kpi', title }, h('span', { class: 'label' }, label), b), b };
  };
  const kWeight = kpi('Weight', 'The present value of this weight');
  const kLoss = kpi('Loss', 'Mean cross-entropy loss of the whole network on these examples');
  const kSlope = kpi('Slope, backprop', '∂L/∂w, how fast the loss changes with this weight, computed by backpropagation');
  const kCheck = kpi('Slope, measured', `The same slope without backpropagation: the weight nudged by ±${NUDGE}, the loss measured both times`);
  const rates = h('div', { class: 'seg valley-rates', role: 'group', 'aria-labelledby': 'valley-rate-label' });
  const step = h('button', { type: 'button', class: 'btn btn-solid', id: 'valley-step' }, 'Take a step');
  const walk = h('button', { type: 'button', class: 'btn', id: 'valley-walk' }, 'Walk down');
  const wipe = h('button', { type: 'button', class: 'btn', id: 'valley-wipe', title: 'Set this weight to zero in the live network' }, 'Set to 0');
  const back = h('button', { type: 'button', class: 'btn', id: 'valley-back', title: 'Return this weight to the value it had' }, 'Put back');
  const work = h('p', { class: 'valley-work', id: 'valley-work' });
  const say = h('p', { class: 'valley-say', id: 'valley-say', role: 'status' });
  const scatter = h('canvas', { class: 'valley-scatter', role: 'img' }) as HTMLCanvasElement;
  const scatterBox = h('div', { class: 'valley-scatter-box' }, scatter);
  const verdict = h('p', { id: 'valley-verdict' });
  const cornerNote = h('p', { hidden: true }, 'ReLU and max-pooling put corners in the loss. A nudge that crosses one makes the two differ a little.');
  const checkBtn = h('button', { type: 'button', class: 'btn btn-sm', id: 'valley-check' }, 'Check the slopes');
  root.classList.add('valley');
  root.append(
    h('div', { class: 'valley-head' }, h('h3', { class: 'part-title' }, 'One weight at a time'), lead),
    h(
      'div',
      { class: 'valley-grid' },
      h(
        'div',
        { class: 'valley-main' },
        h('div', { class: 'valley-pick' }, layerWrap, name, h('div', { class: 'valley-buttons' }, key, another)),
        box,
        h('div', { class: 'valley-kpis' }, kWeight.el, kLoss.el, kSlope.el, kCheck.el),
        h('div', { class: 'valley-tools' }, h('div', { class: 'field' }, h('span', { class: 'label', id: 'valley-rate-label' }, 'Learning rate'), rates), h('div', { class: 'valley-buttons' }, step, walk, wipe, back)),
        work,
        say,
      ),
      h(
        'div',
        { class: 'valley-check' },
        h('h4', { class: 'panel-title' }, 'Is backpropagation right?'),
        h('p', null, 'It can be checked: nudge a weight, run every example again and see how far the loss moved. Each dot is one weight; on the line, both ways agree.'),
        scatterBox,
        verdict,
        cornerNote,
        h('div', null, checkBtn),
      ),
    ),
  );

  // ── State ──
  let batch: Batch | null = null;
  let ref: WeightRef | null = null;
  let layer = 0;
  /** The curve on display: the loss (NaN until measured) for each value. */
  let values = new Float64Array(0);
  let losses = new Float64Array(0);
  let measured = 0;
  let range = 1;
  /** The network the curve belongs to, all its weights and the value this one had. */
  let version = -1;
  let others: Float32Array[] = [];
  let home = 0;
  /** The network has moved on since: the curve is that of older weights. */
  let stale = true;
  /** What the readings say about the weight's present value. */
  let here = { loss: NaN, slope: NaN, check: NaN };
  let trail: number[] = [];
  let rate: [number, number, number] = [0.3, 3, 30];
  let chosen = 1;
  let checks: SlopeCheck[] = [];
  let visible = false;
  let dragging = false;
  let sliding = false;
  let walking = 0;
  let waiting: (() => void)[] = [];
  const pickRng = new Rng(11);

  const value = () => (ref ? weightAt(store.net, ref) : 0);
  const whole = () => measured > 0 && measured === values.length;
  const ready = () => !!ref && !!batch && whole() && !stale && version === store.version;
  const small = () => store.net.paramCount * (batch?.n ?? 0) <= SMALL;

  // Two private copies of the network, one for the readings and one for the curve: a paused
  // measurement holds a changed weight, which the page's own network must never see.
  const copies: Record<Job, Network | null> = { read: null, curve: null };
  const copy = (job: Job): Network => {
    const n = copies[job]?.arch === store.net.arch ? copies[job]! : new Network(store.net.arch, 0);
    n.setWeights(store.net.getWeights());
    return (copies[job] = n);
  };
  /** Examples between two looks at the clock. */
  const every = () => Math.max(1, Math.round(4000 / store.net.paramCount));

  /** The examples: from the training set, spread over it, inputs as the network gets them. */
  const makeBatch = (): Batch | null => {
    const d = store.data;
    if (!d || d.inputSize !== store.net.inputSize) return null;
    const N = d.trainY.length;
    const n = Math.min(N, d.info.kind === 'points' ? POINTS : store.net.paramCount > LARGE ? IMAGES.few : IMAGES.some);
    const x = new Float32Array(n * d.inputSize);
    const y = new Uint8Array(n);
    for (let k = 0; k < n; k++) {
      const i = Math.floor((k * N) / n);
      sampleInput(d, 'train', i, x.subarray(k * d.inputSize, (k + 1) * d.inputSize));
      y[k] = d.trainY[i];
    }
    return { x, y, n };
  };

  /** "Dense 1, unit 3, from x₂": which number of the network this is, in words. */
  const describe = (r: WeightRef): string => {
    const b = store.net.blocks[r.block];
    const last = r.block === store.net.blocks.length - 1;
    const label = layerName(last ? null : store.spec[r.block], r.block);
    const info = store.info;
    if (b.kind === 'conv') {
      const k = b.k;
      const C = b.inShape.c;
      const f = Math.floor(r.i / (C * k * k));
      const c = Math.floor(r.i / (k * k)) % C;
      const from = C === 1 ? '' : r.block === 0 && C === 3 ? `, ${['red', 'green', 'blue'][c]}` : `, channel ${c + 1}`;
      return `${label}, filter ${f + 1}${from}, row ${Math.floor((r.i % (k * k)) / k) + 1}, column ${(r.i % k) + 1}`;
    }
    const j = Math.floor(r.i / b.inSize);
    const i = r.i % b.inSize;
    const unit = last ? `“${info.classes[j]}”` : `unit ${j + 1}`;
    if (r.block === 0) return `${label}, ${unit}, from ${info.kind === 'points' ? featureDefs(info.dims!, store.features)[i].label : `pixel ${i + 1}`}`;
    const s = b.inShape;
    return `${label}, ${unit}, from ${s.h > 1 ? `map ${Math.floor(i / (s.h * s.w)) + 1}, spot ${(i % (s.h * s.w)) + 1}` : `unit ${i + 1}`}`;
  };

  /** Weights worth a look in a layer: all of a small one, the largest of a big one. */
  const candidates = (block: number, most: number): WeightRef[] => {
    const W = store.net.blocks[block].W;
    const all = Array.from(W, (_, i) => ({ block, bias: false, i }));
    if (all.length <= most) return all;
    return all.sort((a, b) => Math.abs(W[b.i]) - Math.abs(W[a.i])).slice(0, most);
  };
  /** The layer to start with: the first, unless it holds thousands of weights that hardly matter alone. */
  const firstLayer = () => (store.net.blocks[0].W.length <= 3000 ? 0 : store.net.blocks.length - 1);

  // ── Measuring, a few milliseconds per frame ──
  type Job = 'read' | 'curve';
  const jobs: Partial<Record<Job, { g: Generator<unknown>; done: (finished: boolean) => void }>> = {};
  let raf = 0;
  /** Starts a measurement in place of an older one of its kind; resolves to false if replaced itself. */
  const run = (job: Job, g: Generator<unknown>) =>
    new Promise<boolean>((done) => {
      jobs[job]?.done(false);
      jobs[job] = { g, done };
      kick();
    });
  const cancel = (job: Job) => {
    jobs[job]?.done(false);
    delete jobs[job];
  };
  const kick = () => {
    if (!raf && visible && (jobs.read || jobs.curve)) raf = requestAnimationFrame(tick);
  };
  const tick = () => {
    raf = 0;
    if (!visible) return;
    const until = performance.now() + sliceMs();
    for (const name of ['read', 'curve'] as const) {
      const job = jobs[name];
      while (job && jobs[name] === job && performance.now() < until) {
        if (!job.g.next().done) continue;
        delete jobs[name];
        job.done(true);
      }
    }
    draw();
    kick();
  };

  /** The loss and both slopes at the weight's present value, on a copy no other measurement uses. */
  function* reading(net: Network): Generator<unknown, void> {
    if (!batch || !ref) return;
    const n = every();
    const loss = yield* lossSliced(net, batch, n);
    const slope = slopeOf(yield* gradientSliced(net, batch, n), ref);
    here = { loss, slope, check: yield* slopeSliced(net, batch, ref, n) };
  }
  /** At once for a small network; over a few frames, after the reader has let go, for a large one. */
  const read = async () => {
    if (!small()) await run('read', reading(copy('read')));
    else {
      cancel('read');
      finish(reading(copy('read')));
    }
    sync();
  };

  /**
   * The curve of the network now on the page. `pick` chooses a weight first. The first curve of a
   * weight grows as it is measured; a newer one takes its place when it is complete.
   */
  function* measuring(pick: 'heaviest' | 'random' | null): Generator<unknown, void> {
    if (!batch) return;
    const net = copy('curve');
    const n = every();
    const size = small() ? 'small' : 'large';
    let r = ref;
    if (pick === 'heaviest' || !r) r = (yield* heaviest(net, batch, candidates(layer, COMPARED[size]), n)).ref;
    else if (pick === 'random') {
      const c = candidates(layer, 64).filter((q) => q.i !== ref!.i);
      if (c.length) r = c[pickRng.int(c.length)];
    }
    const from = weightAt(net, r);
    let big = 0;
    for (const v of net.blocks[r.block].W) big = Math.max(big, Math.abs(v));
    const fit = niceRange(Math.max(2.4 * Math.abs(from), 1.6 * big, 0.1));
    const fresh = r !== ref || !whole() || version !== store.version;
    // While training moves the weights, the axis stays put unless they outgrow it.
    const R = !fresh && store.running && fit <= range && fit > 0.4 * range ? range : fit;
    const v = Float64Array.from({ length: VALUES[size] }, (_, k) => -R + (2 * R * k) / (VALUES[size] - 1));
    const l = new Float64Array(VALUES[size]).fill(NaN);
    const all = net.getWeights();
    const show = (count: number) => {
      ref = r;
      [values, losses, measured, range, home, others, version] = [v, l, count, R, from, all, store.version];
    };
    if (fresh) {
      show(0);
      trail = [];
      name.textContent = describe(r);
      yield* reading(net);
      sync();
    }
    for (const k of lossCurve(net, batch, r, v, l, n)) {
      if (fresh) measured = k;
      yield;
    }
    show(v.length);
    stale = false;
    if (!store.running || fresh) {
      rate = valleyRates(values, losses, 0);
      renderRates();
    }
    sync();
    waiting.splice(0).forEach((f) => f());
    // The slopes of a small network are all checked on the way; those of a large one on request.
    if (net.paramCount * net.paramCount * batch.n < (store.running ? 1e6 : 2e7)) yield* checking();
    else if (checks.length) {
      checks = [];
      renderVerdict();
    }
    if (store.running && stale) later(120);
  }

  function* checking(): Generator<unknown, void> {
    if (!batch) return;
    const net = copy('curve');
    const all = allWeights(net);
    const rng = new Rng(3);
    const refs = all.length <= CHECKED ? all : Array.from({ length: SAMPLED }, () => all[rng.int(all.length)]);
    checks = yield* checkSlopes(net, batch, refs, every());
    renderVerdict();
  }

  // ── Drawing ──
  let plot = { x: 0, y: 0, w: 1, h: 1, low: 0, top: 1 };
  const X = (w: number) => plot.x + ((w + range) / (2 * range)) * plot.w;
  const Y = (l: number) => plot.y + (1 - (l - plot.low) / (plot.top - plot.low)) * plot.h;

  /** Drawn once before it is in view, so that the section is never empty. */
  let drawn = false;
  const draw = () => {
    if (!visible && drawn) return;
    drawn = true;
    const p = palette();
    const W = Math.max(260, box.clientWidth);
    const H = Math.max(200, box.clientHeight);
    const ctx = fitCanvas(canvas, W, H);
    if (!measured || !ref || !batch) return drawUnknown(ctx, { x: 0, y: 0, w: W, h: H });
    const guess = Math.log(store.classes);
    let most = 0;
    let least = Infinity;
    for (let k = 0; k < measured; k++) {
      most = Math.max(most, losses[k]);
      least = Math.min(least, losses[k]);
    }
    // From 0 to just above the curve, and to the loss of guessing unless the curve stays far below it.
    let low = 0;
    let top = 1.06 * Math.max(most, whole() && most < guess / 3 ? 0 : 1.12 * guess);
    let gap = niceRange(top / 5);
    if (whole() && most - least < 0.2 * most) {
      // One weight of an untrained or a large network hardly moves the loss: look closer.
      gap = niceRange((1.3 * (most - least) + 1e-6) / 5);
      low = gap * Math.floor(least / gap - 0.2);
      top = gap * Math.ceil(most / gap + 0.2);
    }
    plot = { x: PAD.l, y: PAD.t, w: W - PAD.l - PAD.r, h: H - PAD.t - PAD.b, low, top };
    const showGuess = guess > low && guess < top;
    // Grid and axes, as in the charts of Training.
    ctx.font = `400 11px ${SANS}`;
    ctx.fillStyle = p.muted;
    ctx.strokeStyle = p.hair;
    ctx.lineWidth = 1;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    const places = Math.max(0, -Math.floor(Math.log10(gap) + 1e-9));
    for (let k = 0; low + k * gap <= top * (1 + 1e-9); k++) {
      const v = low + k * gap;
      const y = Math.round(Y(v)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(plot.x, y);
      ctx.lineTo(plot.x + plot.w, y);
      ctx.stroke();
      ctx.fillText(v === 0 ? '0' : v.toFixed(places), plot.x - 7, y);
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i <= 4; i++) {
      const v = -range + (range * i) / 2;
      ctx.fillText(fixed(v, 2).replace(/\.?0+$/, ''), X(v), plot.y + plot.h + 7);
    }
    ctx.strokeStyle = p.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(plot.x, plot.y + plot.h);
    ctx.lineTo(plot.x + plot.w, plot.y + plot.h);
    ctx.stroke();
    ctx.font = `500 13px ${SANS}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('Loss', 0, 13);
    ctx.textAlign = 'right';
    ctx.fillText('Value of this weight', plot.x + plot.w, H - 5);
    // What guessing costs: ln(classes).
    const gy = Math.round(Y(guess)) + 0.5;
    if (showGuess) {
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = p.muted;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(plot.x, gy);
      ctx.lineTo(plot.x + plot.w, gy);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.x - 8, plot.y - 10, plot.w + 16, plot.h + 18);
    ctx.clip();
    // Grey while it is the curve of weights the network no longer has.
    const old = stale && !small();
    ctx.strokeStyle = old ? p.hair : p.ink;
    ctx.lineWidth = 3;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let k = 0; k < measured; k++) (k ? ctx.lineTo : ctx.moveTo).call(ctx, X(values[k]), Y(losses[k]));
    ctx.stroke();
    const w = value();
    if (whole() && !old) {
      // Where the weight was: a small mark on the axis.
      if (!store.running && Math.abs(w - home) > range / 200) {
        ctx.fillStyle = p.muted;
        ctx.beginPath();
        ctx.moveTo(X(home), plot.y + plot.h - 1);
        ctx.lineTo(X(home) - 5, plot.y + plot.h + 7);
        ctx.lineTo(X(home) + 5, plot.y + plot.h + 7);
        ctx.fill();
      }
      // The steps so far, from curve to curve.
      if (trail.length) {
        ctx.strokeStyle = p.accent;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        [...trail, w].forEach((v, i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, X(v), Y(onCurve(values, losses, v))));
        ctx.stroke();
        for (const v of trail) {
          ctx.fillStyle = p.surface;
          ctx.beginPath();
          ctx.arc(X(v), Y(onCurve(values, losses, v)), 3.4, 0, 2 * Math.PI);
          ctx.fill();
          ctx.stroke();
        }
      }
      const l = onCurve(values, losses, w);
      // The slope here, as a stretch of the tangent.
      if (Number.isFinite(here.slope)) {
        const dx = 0.13 * plot.w;
        const perPx = (here.slope * ((2 * range) / plot.w) * plot.h) / (plot.top - plot.low);
        const f = 1 / Math.sqrt(1 + perPx * perPx);
        ctx.strokeStyle = p.accent;
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(X(w) - dx * f, Y(l) + dx * f * perPx);
        ctx.lineTo(X(w) + dx * f, Y(l) - dx * f * perPx);
        ctx.stroke();
      }
      ctx.fillStyle = p.accent;
      ctx.strokeStyle = p.surface;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(X(w), Y(l), 8.5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
    if (!showGuess) return;
    // The label of the dashed line, on the side away from the dot, on a bit of background.
    ctx.font = `400 13px ${SANS}`;
    const text = `guessing ${fixed(guess, 2)}`;
    const tw = ctx.measureText(text).width;
    const left = X(w) > plot.x + plot.w / 2;
    const tx = left ? plot.x + 4 : plot.x + plot.w - tw - 4;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = p.bg;
    ctx.fillRect(tx - 3, gy - 10, tw + 6, 19);
    ctx.fillStyle = p.muted;
    ctx.fillText(text, tx, gy);
  };

  const drawScatter = () => {
    const p = palette();
    const W = Math.max(180, scatterBox.clientWidth);
    const H = Math.max(180, scatterBox.clientHeight);
    const ctx = fitCanvas(scatter, W, H);
    if (!checks.length) return drawUnknown(ctx, { x: 0, y: 0, w: W, h: H });
    // Both axes have the same range, so the slopes that agree lie on the diagonal of any box.
    const lim = checks.reduce((v, c) => Math.max(v, Math.abs(c.backprop), Math.abs(c.measured)), 1e-6) * 1.12;
    const sx = (v: number) => ((v + lim) / (2 * lim)) * W;
    const sy = (v: number) => H - ((v + lim) / (2 * lim)) * H;
    ctx.fillStyle = p.hair;
    ctx.fillRect(Math.round(W / 2), 0, 1, H);
    ctx.fillRect(0, Math.round(H / 2), W, 1);
    ctx.strokeStyle = p.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, H);
    ctx.lineTo(W, 0);
    ctx.stroke();
    ctx.fillStyle = p.accent;
    ctx.strokeStyle = p.surface;
    ctx.lineWidth = 1;
    for (const c of checks) {
      ctx.beginPath();
      ctx.arc(sx(c.measured), sy(c.backprop), 5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
    // Each axis is named at its upper end.
    ctx.fillStyle = p.muted;
    ctx.font = `500 13px ${SANS}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('Backpropagation ↑', 0, 2);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('Measured →', W, H / 2 - 8);
  };

  // ── Words ──
  /** Agreement in decimal places: the last one in which the two could differ by less than half. */
  const agreement = () => Math.max(0, Math.floor(-Math.log10(2 * Math.max(largestDifference(checks), 1e-9))));
  const renderVerdict = () => {
    drawScatter();
    const total = store.net.paramCount;
    const corners = store.spec.some((l) => l.act === 'relu' || l.act === 'leaky' || (l.kind === 'conv' && l.pool));
    cornerNote.hidden = !corners;
    checkBtn.textContent = checks.length ? 'Check again' : total <= CHECKED ? `Check all ${int(total)} slopes` : `Check ${SAMPLED} slopes`;
    if (!checks.length) {
      verdict.textContent = `Not checked for this network yet: each slope takes two more runs over all ${int(batch?.n ?? 0)} examples.`;
      scatter.setAttribute('aria-label', 'Empty plot: no slopes checked yet');
      return;
    }
    const worst = largestDifference(checks);
    const places = agreement();
    verdict.replaceChildren(
      h('b', null, checks.length === total ? `All ${int(total)} slopes` : `${int(checks.length)} of ${int(total)} slopes, picked at random,`),
      ` agree to ${places} decimal places. Largest difference: `,
      h('span', { class: 'num' }, worst < 1e-4 ? sig(worst, 1).replace(/^(.+)e−(\d+)$/, (_, a: string, e: string) => `${'0.'.padEnd(Number(e) + 1, '0')}${a}`) : fixed(worst, 4)),
      '.',
    );
    scatter.setAttribute('aria-label', `${checks.length} slopes, backpropagation against measurement: all within ${worst.toExponential(0)} of the diagonal`);
  };

  const renderRates = () => keepFocus(rates, () => {
    clear(rates);
    const words = ['A tenth of the walking pace: it crawls', 'Reaches the floor in a few steps', 'Ten times the walking pace: it leaps past the floor'];
    rate.forEach((r, i) => {
      const b = h('button', { type: 'button', 'aria-pressed': String(i === chosen), title: words[i], 'data-rate': PACES[i] }, String(r));
      b.addEventListener('click', () => {
        chosen = i;
        renderRates();
        sync();
      });
      rates.append(b);
    });
  });

  const renderLayers = () => {
    const opts = store.net.blocks.map((_, i) => ({ value: i, label: layerName(i === store.net.blocks.length - 1 ? null : store.spec[i], i) }));
    keepFocus(layerWrap, () =>
      layerWrap.replaceChildren(
        selectField('valley-layer', 'Weight in', opts, layer, (v) => {
          layer = v;
          refresh('heaviest');
        }),
      ),
    );
  };

  /** Readings, buttons and the sum for the next step. */
  const sync = () => {
    const on = ready() && !store.running;
    const w = value();
    for (const b of [step, walk, wipe, back, key, another]) b.disabled = !on || dragging || sliding;
    back.disabled ||= Math.abs(w - home) < 1e-6;
    wipe.disabled ||= w === 0;
    if (walking) {
      walk.disabled = false;
      step.disabled = wipe.disabled = back.disabled = true;
    }
    walk.textContent = walking ? 'Stop' : 'Walk down';
    canvas.setAttribute('aria-disabled', String(!on));
    canvas.setAttribute('aria-valuemin', String(-range));
    canvas.setAttribute('aria-valuemax', String(range));
    canvas.setAttribute('aria-valuenow', w.toFixed(3));
    canvas.setAttribute('aria-valuetext', `${fixed(w, 2)}, loss ${sig(here.loss)}`);
    kWeight.b.textContent = ref ? fixed(w, 3) : '—';
    kLoss.b.textContent = sig(here.loss);
    kSlope.b.textContent = fixed(here.slope, 4);
    kCheck.b.textContent = fixed(here.check, 4);
    const info = store.info;
    lead.textContent = batch
      ? `The curve is the loss on ${int(batch.n)} training ${noun(info, batch.n)} for every value this one weight could have, with all the others held still. Drag the dot: it moves the weight in the live network. The red line is the slope backpropagation reports there; training steps against it.`
      : `Waiting for ${info.name}…`;
    if (store.running) work.textContent = small() ? 'Training moves every weight, so the valley moves too. Pause to move this one.' : 'Training moves every weight now. Pause to measure this valley again.';
    else if (on && Number.isFinite(here.slope)) {
      const eta = rate[chosen];
      const move = -eta * here.slope;
      work.textContent = `w − η · ∂L/∂w = ${fixed(w, 2)} − ${eta} × ${here.slope < 0 ? `(${fixed(here.slope, 3)})` : fixed(here.slope, 3)} = ${fixed(w + move, 2)}`;
    } else work.textContent = ref ? 'Measuring…' : '';
    draw();
  };

  // ── Moving the weight ──
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  /** While the weight moves, a large network's loss is read off the curve; its slope waits. */
  const glance = () => {
    if (small()) return void read();
    here = { loss: onCurve(values, losses, value()), slope: NaN, check: NaN };
    sync();
  };
  /** The new weight goes to the trainer; then the readings. */
  const settle = async () => {
    applyWeights(store.net.getWeights());
    await read();
  };
  /** Slides the weight to a value over a moment; every view of the page follows. */
  const slide = async (to: number, ms = 260) => {
    const r = ref;
    if (!r || !ready()) return;
    const from = value();
    const net = store.version;
    const t0 = performance.now();
    sliding = true;
    for (let t = 0; t < 1; ) {
      t = calm.matches ? 1 : Math.min(1, (performance.now() - t0) / ms);
      const e = t < 0.5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2;
      previewWeight(r, t === 1 ? to : from + (to - from) * e);
      glance();
      if (t < 1) await new Promise(requestAnimationFrame);
      if (net !== store.version || r !== ref) break; // another network or weight took over
    }
    if (net === store.version && r === ref) await settle();
    sliding = false;
    sync();
  };
  /** A wider plot, when a leap lands outside this one. */
  const widen = (w: number) => {
    if (Math.abs(w) <= range || !batch || !ref) return;
    range = niceRange(Math.abs(w) * 1.05);
    const v = values.map((_, k) => -range + (2 * range * k) / (values.length - 1));
    const l = new Float64Array(v.length);
    finish(lossCurve(copy('curve'), batch, ref, v, l));
    [values, losses] = [v, l];
  };
  const oneStep = async () => {
    const w = value();
    // A leap in a large network may be enormous: the plot follows up to a point, or stays as it is.
    let to = Math.max(-64, Math.min(64, w - rate[chosen] * here.slope));
    if (small()) widen(to);
    else to = Math.max(-range, Math.min(range, to));
    trail.push(w);
    await slide(to);
  };
  const report = (start: number, steps: number) => {
    const height = start - floorOf(values, losses).loss;
    const down = Math.max(0, (start - here.loss) / height);
    const s = `${steps} step${steps === 1 ? '' : 's'}`;
    const change = `loss ${sig(start)} → ${sig(here.loss)}`;
    say.textContent =
      down > 0.92
        ? `At the floor after ${s}: ${change}.`
        : `${s}, and ${Math.round(100 * down)}% of the way down: ${change}.${chosen === 0 ? ' A small rate gets there, slowly.' : chosen === 2 ? ' A large rate leaps from wall to wall.' : ''}`;
  };

  const stepOnce = async () => {
    say.textContent = '';
    const start = here.loss;
    const bottom = floorOf(values, losses).w;
    const before = value();
    await oneStep();
    say.textContent = here.loss > start ? `The loss went up, ${sig(start)} → ${sig(here.loss)}: the step was too long and landed on the far wall.` : `Loss ${sig(start)} → ${sig(here.loss)}.`;
    return { past: (before - bottom) * (value() - bottom) < 0 };
  };
  step.addEventListener('click', () => void stepOnce());
  const walkDown = async () => {
    if (walking) {
      walking = 0;
      return;
    }
    const token = (walking = Math.random() + 1);
    say.textContent = '';
    const start = here.loss;
    let steps = 0;
    sync();
    for (; walking === token && ready() && steps < WALK_STEPS; steps++) {
      const f = floorOf(values, losses).loss;
      if (here.loss - f <= 0.05 * (start - f) + 1e-6) break;
      await oneStep();
      await new Promise((r) => setTimeout(r, calm.matches ? 0 : 160));
    }
    if (walking === token) walking = 0;
    sync();
    if (steps) report(start, steps);
    else say.textContent = 'It is at the floor already. Set the weight to 0 or drag it away first.';
  };
  walk.addEventListener('click', () => void walkDown());
  const move = async (to: number) => {
    trail = [];
    say.textContent = '';
    const start = here.loss;
    await slide(to, 420);
    if (to !== 0) return;
    say.textContent = here.loss > start ? `Without this weight the loss is ${sig(here.loss)} instead of ${sig(start)}. Now let the slope lead it back.` : `Without this weight the loss is ${sig(here.loss)}, no higher than with it (${sig(start)}).`;
  };
  wipe.addEventListener('click', () => void move(0));
  back.addEventListener('click', () => void move(home));
  another.addEventListener('click', () => refresh('random'));
  key.addEventListener('click', () => refresh('heaviest'));
  checkBtn.addEventListener('click', () => {
    if (!batch || jobs.curve) return;
    verdict.textContent = 'Checking…';
    void run('curve', checking());
  });

  // Dragging: anywhere on the plot, the dot goes to that value.
  const drag = (e: PointerEvent) => {
    const b = canvas.getBoundingClientRect();
    const w = Math.max(-range, Math.min(range, -range + (2 * range * (e.clientX - b.left - plot.x)) / plot.w));
    if (ref) previewWeight(ref, Math.round(w * 500) / 500);
    glance();
  };
  canvas.addEventListener('pointerdown', (e) => {
    if (!ready() || store.running || walking || sliding) return;
    canvas.setPointerCapture(e.pointerId);
    dragging = true;
    trail = [];
    say.textContent = '';
    drag(e);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (dragging) drag(e);
  });
  const drop = () => {
    if (!dragging) return;
    dragging = false;
    void settle();
  };
  canvas.addEventListener('pointerup', drop);
  canvas.addEventListener('pointercancel', drop);
  canvas.addEventListener('keydown', (e) => {
    if (!ready() || store.running || walking || sliding || !ref) return;
    const d = range / (e.shiftKey ? 8 : 80);
    const w = value();
    const to = e.key === 'ArrowLeft' || e.key === 'ArrowDown' ? w - d : e.key === 'ArrowRight' || e.key === 'ArrowUp' ? w + d : null;
    if (to === null) return;
    e.preventDefault();
    e.stopPropagation(); // the steps above in this section also listen to the arrow keys
    trail = [];
    previewWeight(ref, Math.max(-range, Math.min(range, to)));
    void settle();
  });

  // ── Following the page ──
  /** Measures the curve, for a new weight if `pick` says so, as soon as the section is in view. */
  const refresh = (pick: 'heaviest' | 'random' | null) => {
    walking = 0;
    if (pick) {
      stale = true;
      say.textContent = '';
    }
    if (visible && batch) void run('curve', measuring(pick));
    sync();
  };
  let timer: ReturnType<typeof setTimeout> | null = null;
  const later = (ms: number) => {
    timer ??= setTimeout(() => {
      timer = null;
      if (stale && visible && !jobs.curve) refresh(ref ? null : 'heaviest');
    }, ms);
  };
  /** Starts over, with the most important weight of the network now on the page. */
  const restart = () => {
    cancel('read');
    cancel('curve');
    ref = null;
    measured = 0;
    stale = true;
    here = { loss: NaN, slope: NaN, check: NaN };
    checks = [];
    say.textContent = '';
    layer = firstLayer();
    renderLayers();
    renderVerdict();
    name.textContent = '…';
    later(0);
    sync();
  };
  /** Another network or other data. */
  const reset = () => {
    batch = makeBatch();
    restart();
  };
  store.on('model', reset);
  store.on('data', reset);
  store.on('dataset', () => {
    if (!store.data) reset();
  });
  store.on('weights', () => {
    if (!ref || !whole() || version !== store.version || dragging || sliding) return;
    // Only this weight moved: the curve stands. Anything else moved: it is out of date.
    const now = store.net.getWeights();
    const list = 2 * ref.block + (ref.bias ? 1 : 0);
    const same = now.every((a, k) => a.every((v, i) => v === others[k][i] || (k === list && i === ref!.i)));
    if (!same) stale = true;
    if (!visible) return;
    if (same) void read();
    else if (small()) {
      void read();
      later(store.running ? 120 : 30);
    } else if (!store.running) later(30);
    else sync();
  });
  let ran = false;
  store.on('status', () => {
    if (ran === store.running) return;
    ran = store.running;
    if (stale && (!ran || small())) later(60);
    sync();
  });
  new IntersectionObserver(
    (es) => {
      visible = es[es.length - 1].isIntersecting;
      if (!visible) return;
      if (stale && !jobs.curve) refresh(ref ? null : 'heaviest');
      kick();
      drawScatter();
      sync();
    },
    { rootMargin: '120px' },
  ).observe(root);
  // The boxes, not the canvases, set the size: these lie loose in them, so drawing never resizes a box.
  const boxes = new ResizeObserver(() => {
    drawn = false;
    draw();
    drawScatter();
  });
  boxes.observe(box);
  boxes.observe(scatterBox);
  onThemeChange(() => {
    draw();
    drawScatter();
  });
  renderRates();
  reset();

  return {
    heaviest: () => {
      restart();
      return new Promise((r) => waiting.push(r));
    },
    moveTo: move,
    setRate: (which) => {
      chosen = PACES.indexOf(which);
      renderRates();
      sync();
    },
    walk: walkDown,
    step: stepOnce,
    value,
    check: async () => {
      if (visible && batch) await run('curve', checking());
      return { checked: checks.length, places: agreement() };
    },
    loss: () => here.loss,
    report: () => say.textContent ?? '',
  };
}
