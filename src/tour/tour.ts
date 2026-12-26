import './tour.css';
import { CALM } from './scenes';
import { pageUntouched, pause, play, restorePage, savePage, setHyper, setSpeed, type SavedPage } from '../actions';
import { AUTHOR, REPO } from '../site';
import { store } from '../store';
import { boundaryOpts, setBoundaryOpts } from '../ui/boundary2d';
import { $, h } from '../ui/dom';
import { goTo } from '../ui/quickstart';
import { hashOf } from './route';
import { begin, currentScene, makeSteps, rest, type Lab, type Step } from './steps';

/**
 * The guided tour: seven steps that put sections of the lab on stage next to a few sentences.
 * It has no pictures of its own. Every plot is the lab's, and every number is computed here and now.
 */
export interface Tour {
  /** Goes to a step, 1 to 7. */
  show(step: number): Promise<void>;
  /** Back to the lab, or to the place on the page that is given. `silent`: the address has changed already. */
  leave(opts?: { to?: string; silent?: boolean }): void;
}

/** The lab's sections, for the last page. */
const CONTENTS: [id: string, name: string, what: string][] = [
  ['architecture', 'Architecture', 'Add layers, choose activations, load trained networks, freeze layers'],
  ['network', 'Network', 'Every activation from input to answer'],
  ['draw', 'Draw', 'Draw a digit, try a photo, or place points of your own'],
  ['weights', 'Weights', 'Every weight as a heat map, a number or a histogram'],
  ['training', 'Training', 'Loss, accuracy and confusion, live'],
  ['backprop', 'Backpropagation', 'One example, one gradient at a time'],
  ['data', 'Data', 'Eleven point sets, three image sets, and your own pictures'],
  ['distributions', 'Distributions', 'Q–Q plots of every layer’s values'],
  ['units', 'Units', 'What excites each unit most'],
  ['attribution', 'Attribution', 'Which pixels decide, measured four ways'],
  ['embedding', 'Embedding', 'A layer’s view of 1,000 digits, by PCA or t-SNE'],
];

export function createTour(lab: Lab): Tour {
  const steps = makeSteps(lab);
  const last = steps.length;
  const root = document.documentElement;
  /** The step on show, 1 to 7; 0 while the tour is closed. */
  let at = 0;
  /** Where the page was scrolled to when the tour opened. */
  let scrolled = 0;
  let visit = 0;
  /** The lab as the reader left it, if they had done anything there, and its view options. */
  let saved: { page: SavedPage; remind: () => void } | null = null;
  let options = { ...boundaryOpts };
  let busy = false;

  // ── The panel ──
  const count = h('span', { class: 'tour-count' });
  const leaveBtn = h('button', { type: 'button', class: 'tour-leave', id: 'tour-leave' }, 'Open the lab');
  const title = h('h1', { class: 'tour-title', id: 'tour-title', tabindex: '-1' });
  const text = h('div', { class: 'tour-words' });
  const formula = h('p', { class: 'tour-formula' });
  const live = h('p', { class: 'tour-formula tour-now' });
  const readings = h('dl', { class: 'tour-readings', id: 'tour-readings' });
  const run = h('button', { type: 'button', class: 'btn btn-sm', id: 'tour-run' });
  const codeBtn = h('button', { type: 'button', class: 'btn btn-sm', id: 'tour-code-open', 'aria-expanded': 'false', 'aria-controls': 'tour-code' }, 'The code');
  const tries = h('div', { class: 'tour-tries', role: 'group', 'aria-label': 'Try it' });
  const say = h('p', { class: 'tour-say', id: 'tour-say', role: 'status' });
  const prev = h('button', { type: 'button', class: 'btn tour-prev', id: 'tour-prev', 'aria-label': 'Previous step' }, '←');
  const next = h('button', { type: 'button', class: 'btn btn-solid tour-next', id: 'tour-next' }, 'Next');
  const dots = h('ol', { class: 'tour-dots' });
  steps.forEach((s, i) => {
    const b = h('button', { type: 'button', 'aria-label': `Step ${i + 1}: ${s.title}`, title: s.title }, String(i + 1));
    b.addEventListener('click', () => void show(i + 1));
    dots.append(h('li', null, b));
  });
  const panel = h(
    'section',
    { class: 'tour', id: 'tour-panel', 'aria-label': 'Guided tour' },
    h('header', { class: 'tour-top' }, count, leaveBtn),
    h('div', { class: 'tour-text' }, title, text, formula, live),
    h('div', { class: 'tour-live' }, readings, tries, say),
    h('nav', { class: 'tour-nav', 'data-ground': 'ink', 'aria-label': 'Steps' }, prev, dots, next),
  );
  const code = h('section', { class: 'tour-code', id: 'tour-code', 'data-ground': 'ink', 'aria-label': 'The code of this step', hidden: true });
  const contents = h(
    'nav',
    { class: 'tour-contents', 'data-ground': 'paper', 'aria-label': 'Sections of the lab', hidden: true },
    h(
      'ol',
      null,
      ...CONTENTS.map(([id, name, what]) => {
        const a = h('a', { href: `#${id}` }, h('b', null, name), h('span', null, what));
        a.addEventListener('click', (e) => {
          e.preventDefault();
          leave({ to: id });
        });
        return h('li', null, a);
      }),
    ),
    h('p', { class: 'hint' }, AUTHOR ? `Made by ${AUTHOR}. ` : '', h('a', { href: REPO, target: '_blank', rel: 'noopener' }, 'Read the source on GitHub')),
  );

  // ── Live parts ──
  let queued = false;
  const refresh = () => {
    if (queued || !at) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      if (!at) return;
      const s = steps[at - 1];
      const now = s.live?.() ?? '';
      if (live.innerHTML !== now) live.innerHTML = now;
      live.hidden = !s.live;
      const r = s.readings();
      if (readings.children.length !== r.length) readings.replaceChildren(...r.map(() => h('div', null, h('dt'), h('dd'))));
      r.forEach((v, i) => {
        const [label, value] = readings.children[i].children;
        readings.children[i].classList.toggle('is-accent', !!v.accent);
        if (label.textContent !== v.label) label.textContent = v.label;
        if (value.textContent !== v.value) value.textContent = v.value;
      });
      syncRun();
    });
  };
  /** Pause, resume, or start again once the training has come to rest. */
  const syncRun = () => {
    const s = currentScene();
    run.hidden = !s;
    if (!s) return;
    const over = !store.running && (store.status?.seen ?? 0) >= s.rest;
    run.textContent = store.running ? 'Pause' : over ? 'Again' : 'Resume';
  };
  run.addEventListener('click', () => {
    const s = currentScene();
    if (!s) return;
    if (store.running) pause();
    else if ((store.status?.seen ?? 0) >= s.rest) void begin(s);
    else play();
  });

  const onStatus = () => {
    if (!at) return;
    const s = currentScene();
    if (s?.calm && store.running && (store.status?.seen ?? 0) >= s.calm && store.hyper.lr === s.hyper.lr) setHyper({ lr: s.hyper.lr * CALM });
    if (s && store.running && (store.status?.seen ?? 0) >= s.rest) pause();
    refresh();
  };
  store.on('status', onStatus);
  for (const e of ['weights', 'model', 'data', 'metrics', 'probe'] as const) store.on(e, refresh);

  // ── The code ──
  const showCode = (on: boolean) => {
    code.hidden = !on;
    codeBtn.setAttribute('aria-expanded', String(on));
    if (!on) return;
    const close = h('button', { type: 'button', class: 'btn btn-sm', id: 'tour-code-close' }, 'Close');
    close.addEventListener('click', () => {
      showCode(false);
      codeBtn.focus();
    });
    code.replaceChildren(
      close,
      ...steps[at - 1].code.map((c) => {
        const pre = h('pre', { tabindex: '0', 'aria-label': `Lines ${c.from} to ${c.to} of ${c.file}` });
        c.text.split('\n').forEach((l) => {
          const cut = l.search(/(^|\s)\/\/ /);
          pre.append(h('span', null, cut < 0 ? l || ' ' : l.slice(0, cut), cut < 0 ? null : h('i', null, l.slice(cut))));
        });
        pre.style.counterReset = `line ${c.from - 1}`;
        return h('div', { class: 'tour-excerpt' }, h('p', null, h('a', { class: 'mono', href: `${REPO}/blob/HEAD/${c.file}#L${c.from}-L${c.to}`, target: '_blank', rel: 'noopener', title: 'Open on GitHub' }, c.file), ' ', c.note), pre);
      }),
    );
    code.scrollTop = 0;
  };
  codeBtn.addEventListener('click', () => showCode(code.hidden));

  // ── Things to try ──
  const renderTries = () => {
    const s = steps[at - 1];
    const focused = document.activeElement?.id;
    tries.replaceChildren(
      ...s.tries.map((t) => {
        const b = h('button', { type: 'button', class: 'btn btn-sm', id: `try-${t.id}`, 'aria-pressed': t.on ? String(t.on()) : undefined }, t.label());
        b.disabled = busy;
        b.addEventListener('click', async () => {
          if (busy) return;
          const v = visit;
          const alive = () => v === visit;
          busy = true;
          say.textContent = '';
          // Quick ones finish before the buttons ever look disabled.
          const grey = setTimeout(renderTries, 120);
          let came: string | void = '';
          try {
            came = await t.run(alive);
          } finally {
            clearTimeout(grey);
            if (alive()) {
              busy = false;
              say.textContent = came || '';
              renderTries();
              refresh();
            }
          }
        });
        return b;
      }),
      run,
      ...(s.code.length ? [codeBtn] : []),
    );
    if (focused && tries.querySelector(`#${CSS.escape(focused)}`)) document.getElementById(focused)?.focus({ preventScroll: true });
  };

  // ── Moving through the steps ──
  const address = (hash: string, how: 'push' | 'replace') => {
    try {
      if (location.hash !== hash) history[how === 'push' ? 'pushState' : 'replaceState'](null, '', hash || location.pathname + location.search);
    } catch {
      // Inside some frames the address cannot change; the tour does without.
    }
  };

  const show = async (n: number): Promise<void> => {
    const from = at;
    at = Math.max(1, Math.min(last, n));
    if (from === at) return;
    const v = ++visit;
    const alive = () => v === visit;
    if (!from) open();
    busy = false;
    const s: Step = steps[at - 1];
    address(hashOf(at), 'push'); // so Back is one step back
    delete root.dataset.aside;
    root.dataset.stage = s.stage;
    root.dataset.step = String(at);
    setBoundaryOpts({ guide: null, discrete: false, adding: false, showTest: s.stage !== 'fit', full: true });
    panel.dataset.ground = s.stage === 'valley' || s.stage === 'contents' ? 'red' : 'ink';
    // Red is where something is put in: a digit, but not the plane, which brings its own colours.
    $('draw').dataset.ground = s.stage === 'digits' ? 'red' : 'paper';
    showCode(false);
    count.textContent = `${at} / ${last}`;
    title.textContent = s.title;
    text.replaceChildren(...s.text().map((p) => Object.assign(h('p'), { innerHTML: p })));
    formula.hidden = !s.formula;
    formula.innerHTML = s.formula ?? '';
    say.textContent = '';
    contents.hidden = s.stage !== 'contents';
    prev.setAttribute('aria-label', at === 1 ? 'Back to the front page' : 'Previous step');
    next.textContent = at === last ? 'Open the lab' : 'Next';
    leaveBtn.style.visibility = at === last ? 'hidden' : '';
    Array.from(dots.children).forEach((li, i) => {
      if (i + 1 === at) li.firstElementChild!.setAttribute('aria-current', 'step');
      else li.firstElementChild!.removeAttribute('aria-current');
      li.classList.toggle('is-done', i + 1 < at);
    });
    renderTries();
    refresh();
    document.querySelector('.page')!.scrollTop = 0;
    panel.querySelector('.tour-text')!.scrollTop = 0;
    window.scrollTo(0, 0);
    title.focus({ preventScroll: true });
    // The stage is laid out before anything on it is measured.
    await new Promise(requestAnimationFrame);
    if (!alive()) return;
    const set = s.enter(alive);
    if (!from && s.stage !== 'digits' && s.stage !== 'contents') arrive();
    const problem = await set;
    if (!alive()) return;
    if (problem) say.textContent = problem;
    renderTries();
    refresh();
  };

  /** On the way in, the stage stays empty until its own points are on it: the lab's data would flash by. */
  const arrive = () => {
    root.classList.add('is-arriving');
    const t0 = performance.now();
    const look = () => {
      const drawn = store.data?.points && document.querySelector<HTMLElement>('#boundary .bd-plane')?.dataset.res;
      if (!at || drawn || performance.now() - t0 > 2000) root.classList.remove('is-arriving');
      else requestAnimationFrame(look);
    };
    look();
  };

  const open = () => {
    // Whatever the reader has made on the page comes back when the tour is over.
    saved = pageUntouched() ? null : { page: savePage(), remind: lab.remember() };
    options = { ...boundaryOpts };
    scrolled = window.scrollY;
    pause();
    document.body.prepend(panel);
    $('tip').before(contents, code);
    root.classList.add('is-touring');
  };

  const leave: Tour['leave'] = ({ to, silent } = {}) => {
    if (!at) return;
    at = 0;
    visit++;
    busy = false;
    rest();
    showCode(false);
    root.classList.remove('is-touring', 'is-arriving');
    delete root.dataset.stage;
    delete root.dataset.step;
    delete root.dataset.aside;
    panel.remove();
    contents.remove();
    code.remove();
    $('draw').dataset.ground = 'red';
    setBoundaryOpts(options);
    lab.valley.setRate('walk');
    setSpeed('normal');
    if (!silent) address('', 'push');
    if (saved) void restorePage(saved.page).then(saved.remind);
    saved = null;
    if (silent) return window.scrollTo(0, scrolled);
    goTo(to ?? 'lab', true);
    if (!to) $('bar').querySelector<HTMLElement>('button:not(:disabled)')?.focus({ preventScroll: true });
  };
  /** From the first step, back is the front page. */
  const back = () => (at > 1 ? void show(at - 1) : leave({ to: 'poster' }));

  leaveBtn.addEventListener('click', () => leave());
  prev.addEventListener('click', back);
  next.addEventListener('click', () => (at === last ? leave() : void show(at + 1)));

  // Arrow keys and a presenter's remote turn the pages, except where a control or plot uses them.
  window.addEventListener('keydown', (e) => {
    if (!at || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    const el = e.target instanceof HTMLElement ? e.target : null;
    if (e.key === 'Escape') {
      if (!code.hidden) {
        showCode(false);
        codeBtn.focus();
      } else leave();
      return;
    }
    if (el?.closest('input, select, textarea, canvas, pre, [role="slider"], [role="application"]')) return;
    if (e.key === 'ArrowRight' || e.key === 'PageDown') {
      if (at < last) void show(at + 1);
    } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
      back();
    } else return;
    e.preventDefault();
  });

  return { show, leave };
}
