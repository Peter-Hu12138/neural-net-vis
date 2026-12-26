import { setFeatures } from '../actions';
import { featureCatalog } from '../data/features';
import { store } from '../store';
import { clear, h, mathLabel } from './dom';

/**
 * What the network gets to see of a point: its coordinates and hand-made functions of them, as in
 * the TensorFlow Playground. Stands in the Architecture's Input card while the data are points.
 */
export function featurePicker(): HTMLElement {
  const feats = h('div', { class: 'feats', role: 'group', 'aria-label': 'Input features' });
  const featNote = h('p', { class: 'hint feat-note' });
  const note = (text: string) => {
    clear(featNote);
    featNote.append(mathLabel(text));
  };
  // The Playground's lesson, with an example in the current number of dimensions.
  const playground = () =>
    store.info.dims === 3
      ? 'With x₁², x₂² and x₃², a flat plane parts the two Shells: even the Linear preset solves them.'
      : 'With x₁² and x₂², a straight line parts the two classes of Circle: even the Linear preset solves it.';
  let featDims = 0;
  const featButtons: { id: string; title: string; b: HTMLButtonElement }[] = [];
  const renderFeatures = () => {
    const info = store.info;
    if (info.kind !== 'points') return;
    const dims = info.dims!;
    if (featDims !== dims) {
      // Built once per dimension, then updated in place, so a toggled chip keeps its focus.
      featDims = dims;
      clear(feats);
      featButtons.length = 0;
      // Two rows: the coordinates and their squares, then what mixes or bends them.
      const row = 2 * dims;
      featureCatalog(dims).forEach((f, i) => {
        if (i === row) feats.append(h('span', { class: 'feats-break' }));
        const b = h('button', { type: 'button', class: 'chip feat', 'aria-pressed': 'false', 'aria-label': f.label, 'data-feature': f.id }, mathLabel(f.label)) as HTMLButtonElement;
        b.addEventListener('click', () => {
          const now = new Set(store.features);
          if (now.has(f.id)) {
            if (now.size === 1) {
              note('Keep at least one feature on: the network needs an input.');
              return;
            }
            now.delete(f.id);
          } else now.add(f.id);
          // Keep the catalogue order, so the inputs always appear in the same order.
          setFeatures(featureCatalog(dims).map((d) => d.id).filter((id) => now.has(id)));
          note(playground());
        });
        featButtons.push({ id: f.id, title: f.title, b });
        feats.append(b);
      });
    }
    const on = new Set(store.features);
    for (const { id, title, b } of featButtons) {
      const pressed = on.has(id);
      const last = pressed && on.size === 1;
      b.setAttribute('aria-pressed', String(pressed));
      if (last) b.setAttribute('aria-disabled', 'true');
      else b.removeAttribute('aria-disabled');
      b.title = last ? `${title}. Keep at least one feature on.` : title;
    }
  };

  const sync = () => {
    if (store.info.kind !== 'points') return;
    renderFeatures();
    note(playground());
  };
  sync();
  for (const e of ['dataset', 'data'] as const) store.on(e, sync);
  return h('div', { class: 'feat-field' }, feats, featNote);
}
