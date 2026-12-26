import { play } from '../actions';
import { noun, type DatasetId } from '../data/datasets';
import { store } from '../store';
import { openTour } from '../tour/route';
import { $, h, pct } from './dom';
import type { ModelPanel } from './modelPanel';

/**
 * The first minute on the page: a way to try the drawing pad with a network that already works, and
 * a plain word in section 03 when the network's answers are only guesses.
 */

/** The pretrained model the page offers for each image dataset. */
const TRAINED: Partial<Record<DatasetId, string>> = { mnist: 'mnist-cnn', fashion: 'fashion-cnn', cifar10: 'cifar10-cnn' };
/** With ten classes, below this test accuracy an answer is little better than a guess. */
const GUESSING = 0.3;

let models: ModelPanel | null = null;

/** Loads the pretrained network for an image dataset. Resolves to null, or to what went wrong. */
export function loadTrained(dataset: DatasetId): Promise<string | null> {
  const id = TRAINED[dataset];
  return id && models ? models.loadPretrained(id) : Promise.resolve('There is no trained network for this data.');
}

let stopSettling: () => void = () => {};

/**
 * Scrolls to a section of the lab. Sections above it can change height on the way (a view that
 * draws itself once on screen, a model's name), so the target is checked again for a moment after
 * arriving, unless the reader starts scrolling themselves.
 */
export function goTo(id: string, atOnce = false): void {
  stopSettling();
  const el = $(id);
  const calm = atOnce || matchMedia('(prefers-reduced-motion: reduce)').matches;
  el.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' });
  let last = NaN;
  let still = 0;
  const timer = setInterval(() => {
    const y = window.scrollY;
    still = y === last ? still + 1 : 0;
    last = y;
    if (still < 2) return; // still moving
    const want = parseFloat(getComputedStyle(el).scrollMarginTop) || 0;
    const off = el.getBoundingClientRect().top - want;
    const end = document.documentElement.scrollHeight - innerHeight - y;
    if (Math.abs(off) > 8 && (off < 0 || end > 2)) el.scrollIntoView({ behavior: 'auto', block: 'start' });
    if (still > 12) stopSettling();
  }, 80);
  const yours = ['wheel', 'touchstart', 'pointerdown', 'keydown'] as const;
  stopSettling = () => {
    clearInterval(timer);
    for (const e of yours) removeEventListener(e, stopSettling);
    stopSettling = () => {};
  };
  for (const e of yours) addEventListener(e, stopSettling, { passive: true });
}

/** Says that the current image network is guessing, and offers a trained one. */
export function guessNotice(): HTMLElement {
  const text = h('p');
  const load = h('button', { type: 'button', class: 'btn btn-sm btn-solid', id: 'load-trained' }, 'Load a trained one');
  const train = h('button', { type: 'button', class: 'btn btn-sm', id: 'train-this' }, 'Train it');
  const row = h('div', { class: 'guess-actions' }, load, train);
  const box = h('div', { class: 'notice guess', 'data-ground': 'ink', id: 'guess', hidden: true }, text, row);
  let loading = false;
  let failed: string | null = null;
  const sync = () => {
    const last = store.evals[store.evals.length - 1];
    const guessing = store.info.kind === 'image' && !!last && last.acc < GUESSING;
    box.hidden = !guessing && !loading && !failed;
    if (box.hidden) return;
    const right = last ? `${pct(last.acc)} of the test ${noun(store.info, 2)} right` : '';
    text.textContent = loading
      ? 'Loading a trained network…'
      : failed
        ? failed
        : store.running
          ? `Still learning: ${right} so far.`
          : last.step === 0
            ? `This network is untrained. It gets ${right}, which is guessing.`
            : `This network has barely started to learn: ${right}.`;
    row.hidden = loading || (store.running && !failed);
    train.textContent = last?.step ? 'Train on' : 'Train it';
  };
  load.addEventListener('click', async () => {
    loading = true;
    failed = null;
    sync();
    failed = await loadTrained(store.dataset);
    loading = false;
    sync();
  });
  train.addEventListener('click', () => {
    failed = null;
    play();
  });
  store.on('dataset', () => {
    failed = null;
    sync();
  });
  for (const e of ['metrics', 'status', 'model'] as const) store.on(e, sync);
  return box;
}

/**
 * Goes to the pad with a network that reads digits. One that already does stays; anything else
 * makes way for the trained one.
 */
export async function drawDigits(atOnce = false): Promise<void> {
  goTo('draw', atOnce);
  const last = store.evals[store.evals.length - 1];
  if (store.dataset !== 'mnist' || !last || last.acc < 0.9) await loadTrained('mnist');
}

/**
 * The three ways in, on the poster. They are links of the page itself (index.html): their addresses
 * can be copied and opened anywhere, and a click before this script is there counts too.
 */
export function mountStart(panel: ModelPanel): void {
  models = panel;
  const bar = $('bar');
  // Sections stop below what stays of the bar when the page scrolls: all of it, or on a phone the row
  // with Play (controls.css).
  const row = bar.querySelector<HTMLElement>('.bar-group')!;
  const measure = () => document.documentElement.style.setProperty('--bar-h', `${Math.round(bar.offsetHeight || row.offsetHeight)}px`);
  measure();
  const size = new ResizeObserver(measure);
  size.observe(bar);
  size.observe(row);
  const follow = (id: string, go: () => void) =>
    $(id).addEventListener('click', (e) => {
      if (e.ctrlKey || e.metaKey || e.shiftKey) return;
      e.preventDefault();
      go();
    });
  follow('start-tour', () => void openTour());
  follow('start-lab', () => goTo('lab'));
  follow('start-draw', () => void drawDigits());
}
