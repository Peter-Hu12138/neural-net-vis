import './builder.css';
import { select, setFrozen, setKeepWeights, setSpec } from '../actions';
import { describe, matchBlocks, type LayerInfo } from '../nn/network';
import { ACTIVATIONS, fmtShape, size, type Act, type Arch, type ConvSpec, type DenseSpec, type LayerSpec } from '../nn/types';
import { presetsFor, store } from '../store';
import { $, clear, h, int, selectField } from './dom';
import { featurePicker } from './features';

const MAX_CONV = 4;
const MAX_DENSE = 3;
const FILTERS = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64];
const UNITS = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256];
/** Above these the builder warns that training in a browser tab will be slow. */
const BIG_PARAMS = 250_000;
const BIG_MACS = 4_000_000;
const actOptions = ACTIVATIONS.map((a) => ({ value: a.id, label: a.label }));

const LOCK_CLOSED =
  '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M4.5 7V5a3.5 3.5 0 0 1 7 0v2" fill="none" stroke="currentColor" stroke-width="1.8"/><rect x="2.5" y="7" width="11" height="8" fill="currentColor"/></svg>';
const LOCK_OPEN =
  '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M4.5 7V5a3.5 3.5 0 0 1 6.8-1.2" fill="none" stroke="currentColor" stroke-width="1.8"/><rect x="2.5" y="7" width="11" height="8" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>';

export function layerName(spec: LayerSpec | null, index: number): string {
  if (!spec) return 'Output';
  return `${spec.kind === 'conv' ? 'Conv' : 'Dense'} ${index + 1}`;
}

export function layerDetail(spec: LayerSpec | null): string {
  if (!spec) return `${store.classes} · softmax`;
  const act = ACTIVATIONS.find((a) => a.id === spec.act)!.label;
  if (spec.kind === 'conv') return `${spec.filters} × ${spec.kernel}×${spec.kernel} · ${act}${spec.pool ? ' · pool' : ''}`;
  return `${spec.units} · ${act}`;
}

/** The network's input in words: "28×28×1" and "grey image", or "5" and "features". */
function inputWords(): { shape: string; rest: string } {
  const s = store.input;
  const shape = fmtShape(s);
  if (store.info.kind === 'image') return { shape, rest: s.c === 1 ? ' grey image' : s.c === 3 ? ' colour image' : ` image, ${s.c} channels` };
  return { shape, rest: s.c === 1 ? ' feature' : ' features' };
}

/** Multiply-adds for one forward pass, a rough measure of training cost per sample. */
function multiplyAdds(info: LayerInfo[]): number {
  let n = 0;
  for (const l of info) {
    if (l.spec?.kind === 'conv') n += l.spec.filters * l.inShape.c * l.spec.kernel * l.spec.kernel * l.inShape.h * l.inShape.w;
    else n += size(l.inShape) * l.outShape.c;
  }
  return n;
}

/** Why a convolution cannot be added here, or null when it can. */
function convBlocked(arch: Arch): string | null {
  const probe: Arch = { ...arch, layers: [{ kind: 'conv', filters: 8, kernel: 3, act: 'relu', pool: false }] };
  return describe(probe)[0].error ?? null;
}

/**
 * Applies an edit of the hidden layers. With "keep trained weights" on, rebuild() keeps the freeze
 * setting of each block whose weights it keeps, read at that block's position; after an insert or
 * a removal the positions move, so the flags move with their layers first (matchBlocks says which
 * old block each new block continues, as it does for the weights).
 */
function editLayers(next: LayerSpec[]): void {
  const arch: Arch = { ...store.arch, layers: next };
  if (store.keepWeights && !describe(arch).some((l) => l.error)) {
    const from = matchBlocks(store.net.arch, arch);
    store.frozen = from.map((j) => j !== null && store.isFrozen(j));
  }
  setSpec(next);
}

const optionsWith = (values: number[], current: number) =>
  (values.includes(current) ? values : [...values, current].sort((a, b) => a - b)).map((v) => ({ value: v, label: String(v) }));

export function mountBuilder(): void {
  const root = $('builder');
  /** One for good: a re-render moves it into the new Input card, so a toggled feature keeps its focus. */
  const features = featurePicker();

  const freezeButton = (block: number, name: string) => {
    const on = store.isFrozen(block);
    const b = h('button', {
      type: 'button',
      id: `freeze-${block}`,
      class: 'btn btn-sm freeze',
      'aria-pressed': String(on),
      'aria-label': `Freeze ${name}`,
      title: on ? 'Frozen: training leaves these weights alone. Click to unfreeze them, so they learn again.' : 'Freeze: hold these weights fixed while the rest of the network trains.',
      onclick: () => setFrozen(block, !store.isFrozen(block)),
    });
    b.innerHTML = on ? LOCK_CLOSED : LOCK_OPEN;
    b.append(h('span', null, on ? 'Frozen' : 'Freeze'));
    return b;
  };

  /** The name of a layer with weights; a click shows them in Weights. */
  const title = (block: number, name: string) => {
    const t = h('span', { class: 'layer-title', role: 'button', tabindex: '0', title: 'Inspect weights' }, name);
    t.addEventListener('click', () => select(block));
    t.addEventListener('keydown', (e) => {
      if ((e as KeyboardEvent).key === 'Enter') select(block);
    });
    return t;
  };

  const card = (block: number, index: string, tools: (HTMLElement | null)[], ...rest: (HTMLElement | null)[]) =>
    h(
      'li',
      { class: `layer${store.selected === block ? ' is-selected' : ''}${store.isFrozen(block) ? ' is-frozen' : ''}`, 'data-block': String(block) },
      h('div', { class: 'layer-head' }, h('span', { class: 'layer-idx' }, index), ...tools),
      ...rest,
    );

  const render = () => {
    // Re-rendering replaces every control; keep keyboard focus on the one that was in use.
    const active = document.activeElement instanceof HTMLElement && root.contains(document.activeElement) ? document.activeElement : null;
    const focused = active?.id ?? '';
    clear(root);
    const spec = store.spec;
    const arch = store.arch;
    const info = describe(arch);
    const nConv = spec.filter((l) => l.kind === 'conv').length;
    const nDense = spec.length - nConv;
    const pointsData = store.info.kind === 'points';

    const update = (i: number, patch: Partial<ConvSpec> | Partial<DenseSpec>) => {
      // Only the edited layer gets a new spec object; the others keep theirs, which is how
      // matchBlocks tells which layer is which after the edit.
      editLayers(spec.map((l, j) => (j === i ? ({ ...l, ...patch } as LayerSpec) : l)));
    };
    const remove = (i: number) => editLayers(spec.filter((_, j) => j !== i));

    const presets = h('div', { class: 'presets', role: 'group', 'aria-label': 'Presets' });
    for (const p of presetsFor(store.info)) {
      presets.append(h('button', { type: 'button', class: 'btn btn-sm', onclick: () => editLayers(structuredClone(p.spec)) }, p.name));
    }

    const input = inputWords();
    const list = h('ol', { class: 'layers' });
    list.append(
      h(
        'li',
        { class: 'layer' },
        h('div', { class: 'layer-head' }, h('span', { class: 'layer-idx' }, 'In'), h('span', { class: 'layer-title' }, 'Input'), h('span', { class: 'layer-shape builder-input' }, h('b', null, input.shape), input.rest)),
        pointsData ? features : null,
      ),
    );

    spec.forEach((l, i) => {
      const li = info[i];
      const id = (n: string) => `l${i}-${n}`;
      const act = selectField(id('act'), 'Activation', actOptions, l.act, (a) => update(i, { act: a as Act }));
      let fields: HTMLElement[];
      if (l.kind === 'conv') {
        const pool = h('input', { type: 'checkbox', id: id('pool'), checked: l.pool }) as HTMLInputElement;
        pool.addEventListener('change', () => update(i, { pool: pool.checked }));
        fields = [
          selectField(id('filters'), 'Filters', optionsWith(FILTERS, l.filters), l.filters, (filters) => update(i, { filters })),
          selectField(id('kernel'), 'Kernel', [{ value: 3, label: '3×3' }, { value: 5, label: '5×5' }], l.kernel, (kernel) => update(i, { kernel: kernel as 3 | 5 })),
          act,
          h('div', { class: 'field' }, h('label', { class: 'label', for: id('pool') }, 'Max-pool'), h('label', { class: 'check', for: id('pool') }, pool, '2×2')),
        ];
      } else {
        fields = [selectField(id('units'), 'Units', optionsWith(UNITS, l.units), l.units, (units) => update(i, { units })), act];
      }
      const name = layerName(l, i);
      list.append(
        card(
          i,
          String(i + 1),
          [
            title(i, name),
            li.error ? null : freezeButton(i, name),
            h('button', { type: 'button', id: `remove-${i}`, class: 'btn btn-sm btn-icon', 'aria-label': `Remove ${name}`, title: 'Remove layer', onclick: () => remove(i) }, '×'),
          ],
          h('span', { class: 'layer-shape' }, '→ ', h('b', null, fmtShape(li.outShape)), ` · ${int(li.params)} params`),
          h('div', { class: `layer-fields is-${l.kind}` }, ...fields),
          li.error ? h('span', { class: 'layer-error' }, li.error) : null,
        ),
      );
    });

    const out = info[info.length - 1];
    const outIdx = spec.length;
    list.append(
      card(
        outIdx,
        'Out',
        [title(outIdx, 'Output'), store.valid ? freezeButton(outIdx, 'Output') : null],
        h('span', { class: 'layer-shape' }, 'Dense ', h('b', null, String(store.classes)), ` · softmax · ${int(out.params)} params`),
      ),
    );

    const blocked = convBlocked(arch);
    const addConv = h(
      'button',
      {
        type: 'button',
        class: 'btn',
        disabled: nConv >= MAX_CONV || !!blocked,
        'aria-describedby': blocked ? 'builder-conv-why' : undefined,
        onclick: () => {
          const next = spec.slice();
          next.splice(nConv, 0, { kind: 'conv', filters: 8, kernel: 3, act: 'relu', pool: true });
          editLayers(next);
        },
      },
      '+ Conv layer',
    );
    const addDense = h(
      'button',
      {
        type: 'button',
        class: 'btn',
        disabled: nDense >= MAX_DENSE,
        onclick: () => editLayers([...spec, { kind: 'dense', units: pointsData ? 8 : 32, act: pointsData ? 'tanh' : 'relu' }]),
      },
      '+ Dense layer',
    );

    const total = info.reduce((s, l) => s + l.params, 0);
    const frozenParams = info.reduce((s, l, i) => s + (store.isFrozen(i) ? l.params : 0), 0);
    const macs = multiplyAdds(info);
    const warnings: string[] = [];
    if (store.valid && total > BIG_PARAMS) {
      warnings.push(`${int(total)} parameters is a lot to train in a browser tab: each step is slow, and a saved model file would be about ${((total * 4 * 4) / 3 / 1e6).toFixed(1)} MB.`);
    }
    if (store.valid && macs > BIG_MACS) {
      warnings.push(`About ${(macs / 1e6).toFixed(1)} million multiply-adds per ${pointsData ? 'point' : 'image'}: expect slow training. Pooling earlier, or fewer filters in the first layers, makes it cheaper.`);
    }

    const keep = h('input', { type: 'checkbox', id: 'keep-weights', checked: store.keepWeights }) as HTMLInputElement;
    keep.addEventListener('change', () => setKeepWeights(keep.checked));

    root.append(
      presets,
      list,
      h('div', { class: 'builder-actions' }, addConv, addDense, blocked ? h('p', { class: 'hint builder-why', id: 'builder-conv-why' }, blocked) : null),
      ...warnings.map((w) => h('p', { class: 'notice builder-warn' }, w)),
      h(
        'div',
        { class: 'builder-foot' },
        h('span', { class: 'label' }, 'Parameters'),
        h('div', { class: 'builder-total' }, h('b', null, int(total)), frozenParams ? h('span', { class: 'builder-frozen' }, `${int(frozenParams)} frozen`) : null),
      ),
      h(
        'div',
        { class: 'builder-keep' },
        h('label', { class: 'check', for: 'keep-weights' }, keep, 'Keep trained weights when editing'),
        h(
          'p',
          { class: 'hint' },
          store.keepWeights
            ? 'On: a layer keeps its weights and its freeze setting as long as its size and the size of its input stay the same, even with a new activation. The others start from random weights.'
            : 'Off: every edit starts the whole network from random weights.',
        ),
        h('p', { class: 'hint' }, `${pointsData ? 'Every unit sees all values of the layer before it.' : 'Convolutions have stride 1 and same padding.'} An edit also clears the training curves.`),
      ),
    );

    if (focused) document.getElementById(focused)?.focus();
    else if (active && features.contains(active)) active.focus();
  };

  render();
  store.on('model', render);
  store.on('dataset', render);
  store.on('frozen', render);
  store.on('hyper', render);
  store.on('select', () => {
    root.querySelectorAll<HTMLElement>('.layer[data-block]').forEach((li) => li.classList.toggle('is-selected', Number(li.dataset.block) === store.selected));
  });
}
