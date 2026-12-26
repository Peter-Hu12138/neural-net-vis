import { pause, play, setDataset, setPace, setProbe, setScene, setSpec } from '../actions';
import { fixed, sig } from '../analysis/stats';
import { argmax } from '../nn/network';
import { store } from '../store';
import { boundaryOpts, setBoundaryOpts } from '../ui/boundary2d';
import { int, pct } from '../ui/dom';
import { drawState, privateNetwork, type Drawpad } from '../ui/drawpad';
import type { SketchDigit } from '../ui/sketches';
import type { Valley } from '../ui/valley';
import { ENGINE_LINES, excerpt, type Excerpt } from './code';
import { bestLine, lineOf, type Line } from './line';
import { FEW, LINE, MANY, XOR_BENT, XOR_FLAT, XOR_LINE, type Scene } from './scenes';

/** The parts of the lab the tour puts to work. */
export interface Lab {
  pad: Drawpad;
  valley: Valley;
  /** Puts the trained reader of digits on the page. Resolves to null, or to what went wrong. */
  digits(): Promise<string | null>;
  /** Notes where the lab's weights come from; call the result once they are back. */
  remember(): () => void;
}

export interface Reading {
  value: string;
  label: string;
  accent?: boolean;
}

/** Something to try: a button, and what came of it in words. */
export interface Try {
  id: string;
  label(): string;
  run(alive: () => boolean): Promise<string | void> | string | void;
  /** For a switch: whether it is on. */
  on?(): boolean;
}

export interface Step {
  /** Which of the lab's sections are on stage (see tour.css). */
  stage: 'plane' | 'valley' | 'fit' | 'digits' | 'contents';
  title: string;
  /** Paragraphs, as HTML. */
  text(): string[];
  /** The step in one formula, as HTML. */
  formula?: string;
  /** The formula with the network's numbers of this moment. */
  live?(): string;
  readings(): Reading[];
  tries: Try[];
  code: Excerpt[];
  /** Sets the stage. `alive` turns false once the reader has moved on. */
  enter(alive: () => boolean): Promise<string | void>;
}

// ── What is running ──────────────────────────────────────────────────────

/** The scene on stage, if one is training. */
let scene: Scene | null = null;
export const currentScene = () => scene;

const newSeed = () => 1 + Math.floor(Math.random() * 99_999);

/** Puts a scene on stage and trains it, from another random start every time. */
export async function begin(s: Scene): Promise<void> {
  scene = s;
  await setScene(s, newSeed());
  setProbe(null); // no input yet: the crosses would only puzzle
  play();
}

/** Same data, other layers: the network starts over. */
function rebuildAs(s: Scene): void {
  scene = s;
  store.seed = newSeed();
  setSpec(structuredClone(s.spec));
  setPace(s.pace);
  play();
}

export function rest(): void {
  scene = null;
  pause();
}

// ── Readings ─────────────────────────────────────────────────────────────

const net = privateNetwork();
let known: { key: string; train: number; test: number } | null = null;

/**
 * Share of the training and test points the network now gets right. Points only: on the way into
 * the tour the page still holds the lab's images, thousands of them, each a thousand times the work.
 */
function accuracy(): { train: number; test: number } {
  const d = store.data;
  if (!d?.points || d.inputSize !== store.net.inputSize) return { train: NaN, test: NaN };
  const key = `${store.version}:${store.weightsRev}:${store.dataRev}`;
  if (known?.key === key) return known;
  const n = net();
  const share = (x: Float32Array | Uint8Array, y: Uint8Array) => {
    let right = 0;
    for (let i = 0; i < y.length; i++) if (argmax(n.forward(x.subarray(i * d.inputSize, (i + 1) * d.inputSize) as Float32Array)) === y[i]) right++;
    return right / y.length;
  };
  known = { key, train: share(d.trainX, d.trainY), test: share(d.testX, d.testY) };
  return known;
}

const share = (v: number) => (Number.isFinite(v) ? pct(v) : '–');
/** How many points of a split there are, in words (none while the lab's own data is still there). */
const many = (split: 'train' | 'test') => (store.data?.points ? `${int(store.data[`${split}Y`].length)} ` : '');
const newPoints = (): Reading => ({ value: share(accuracy().test), label: `of ${many('test')}new points right`, accent: true });

let best: (Line & { right: number }) | null = null;
/** The best straight line through step 2's new points, found once. */
function bestHere(): Line & { right: number } {
  return (best ??= bestLine(store.data!.testX, store.data!.testY));
}

/** The digit the network reads in the current input: a drawing, or a test digit before there is one. */
function read(): { digit: number; sure: number; drawn: boolean } | null {
  const p = store.probe;
  const drawn = p?.key === 'draw';
  if (!p || store.dataset !== 'mnist' || p.x.length !== store.net.inputSize || (drawn && !drawState.x)) return null;
  const probs = net().forward(p.x);
  const digit = argmax(probs);
  return { digit, sure: probs[digit], drawn };
}

const until = (ok: () => boolean, alive: () => boolean, ms = 20_000) =>
  new Promise<boolean>((done) => {
    const t0 = performance.now();
    const look = () => {
      if (ok()) done(true);
      else if (!alive() || performance.now() - t0 > ms) done(false);
      else setTimeout(look, 40);
    };
    look();
  });

const V = (name: string, sub = '') => `<var>${name}</var>${sub ? `<sub>${sub}</sub>` : ''}`;

// ── The steps ────────────────────────────────────────────────────────────

export function makeSteps(lab: Lab): Step[] {
  /** The loss of step 4's network before its weight was wiped. */
  let floor = NaN;
  /** Where step 4's buttons last left the weight: from there they start over, unlike from where the reader drags it. */
  let left = 0;
  const fromZero = async () => {
    if (lab.valley.value() === left) await lab.valley.moveTo(0);
  };
  let sketched = 0;
  /** The weights of step 6's network, once they are on the page. */
  let reader = '';
  const weightsNow = () => `${store.version}:${store.weightsRev}`;
  const DIGITS: SketchDigit[] = [3, 5, 2, 7];

  /** Step 4 needs a network that has learnt XOR: the one from step 3 if it has, or a new one, quickly. */
  const solved = () => store.dataset === 'xor' && JSON.stringify(store.spec) === JSON.stringify(XOR_BENT.spec) && accuracy().test > 0.96;
  const solve = async (alive: () => boolean): Promise<boolean> => {
    for (let tries = 0; !solved() && tries < 3; tries++) {
      await begin({ ...XOR_BENT, pace: 60_000 });
      if (!(await until(() => (store.status?.seen ?? 0) >= XOR_BENT.rest, alive))) return false;
    }
    rest();
    return (await until(() => !store.running, alive)) && alive();
  };
  const wipe = async (alive: () => boolean) => {
    // The curve was on stage while the network learnt, with a weight that mattered most before that.
    await lab.valley.heaviest();
    if (!alive()) return;
    floor = lab.valley.loss();
    await lab.valley.moveTo(0);
    left = 0;
  };

  return [
    {
      stage: 'plane',
      title: 'Draw a line',
      text: () => [
        'A network without hidden layers can do one thing: draw a straight line. It multiplies each coordinate by a weight, adds a bias, and answers red where the sum is positive.',
        'The weights start out random, and so does the line. After every ten points the network shifts them a little, to be less wrong. That is all training is.',
      ],
      formula: `${V('z')} = ${V('w', '1')}${V('x', '1')} + ${V('w', '2')}${V('x', '2')} + ${V('b')}`,
      live: () => {
        if (store.net.blocks.length !== 1) return '';
        const l = lineOf(store.net.getWeights());
        const add = (v: number) => (v < 0 ? ` − ${fixed(-v, 2)}` : ` + ${fixed(v, 2)}`);
        return `${V('z')} = ${fixed(l.a, 2)} ${V('x', '1')}${add(l.b)} ${V('x', '2')}${add(l.c)}`;
      },
      readings: () => [newPoints(), { value: int(store.status?.seen ?? 0), label: 'examples seen so far' }],
      tries: [{ id: 'again', label: () => 'Start from another line', run: () => begin(LINE) }],
      code: [
        excerpt('src/nn/network.ts', 'tour-forward', 'A dense layer: for every unit, a bias plus the weighted inputs. With two classes the network has two outputs, and only the difference between them decides. That difference is the sum z.'),
      ],
      enter: () => begin(LINE),
    },
    {
      stage: 'plane',
      title: 'No line will do',
      text: () => [
        'Same network, other data: opposite corners now belong together. The pattern is called XOR. Watch the line turn this way and that, and never get it.',
        'It is not a matter of patience. The page has tried every straight line there is, and the best of them gets seven points in ten right. In 1969 Marvin Minsky and Seymour Papert proved limits like this one in their book <cite>Perceptrons</cite>, and interest in neural networks cooled for years.',
      ],
      readings: () => {
        const ok = store.dataset === 'xor' && store.data;
        return [
          newPoints(),
          { value: ok ? pct(bestHere().right / store.data!.testY.length) : '–', label: 'with the best line there is' },
        ];
      },
      tries: [
        {
          id: 'best',
          label: () => 'Show the best line',
          on: () => !!boundaryOpts.guide,
          run: () => {
            setBoundaryOpts({ guide: boundaryOpts.guide ? null : bestHere() });
            return boundaryOpts.guide ? 'Dashed: the best line. Training does not even stop there, because it lowers the loss, not the number of mistakes.' : '';
          },
        },
        { id: 'again', label: () => 'Let it try again', run: () => begin(XOR_LINE) },
      ],
      code: [
        excerpt('src/tour/line.ts', 'tour-best-line', 'How to try every line: any line can be shifted until it touches a point without changing a single answer. So it is enough to turn a line around each point in turn, and count.'),
      ],
      enter: () => begin(XOR_LINE),
    },
    {
      stage: 'plane',
      title: 'Bend it',
      text: () => [
        'Put a layer of six units in between. Each draws a line of its own, then bends: tanh squeezes its sum into the range from −1 to 1. The last layer adds up the six bent pieces, and now the border can turn corners.',
        'The small maps show what each unit answers across the plane; the two for the output, how likely each class is there. The bend is what counts. Without it, two layers multiply out to one, W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂), and that is a straight line again.',
      ],
      formula: `${V('a')} = tanh(${V('W', '1')}${V('x')} + ${V('b', '1')})<br />${V('p')} = softmax(${V('W', '2')}${V('a')} + ${V('b', '2')})`,
      readings: () => [newPoints(), { value: int(store.net.paramCount), label: 'weights and biases' }],
      tries: [
        {
          id: 'flat',
          label: () => (store.spec[0]?.act === 'linear' ? 'Put the bend back' : 'Take out the bend'),
          run: async (alive) => {
            const flat = store.spec[0]?.act !== 'linear';
            rebuildAs(flat ? XOR_FLAT : XOR_BENT);
            if (!flat) return 'With the bend, the same six units get there.';
            await until(() => (store.status?.seen ?? 0) > 1500, alive);
            return 'Six units, 32 weights and biases, and still nothing but a straight line.';
          },
        },
        { id: 'again', label: () => 'Start over', run: () => rebuildAs(store.spec[0]?.act === 'linear' ? XOR_FLAT : XOR_BENT) },
      ],
      code: [excerpt('src/nn/activations.ts', 'tour-activate', 'The bends on offer. Each is applied to one unit’s sum at a time; “linear” is no bend at all.')],
      enter: () => begin(XOR_BENT),
    },
    {
      stage: 'valley',
      title: 'Walk downhill',
      text: () => [
        'How did training find those 32 numbers? It followed the loss, a single number that says how wrong the network is. The curve shows the loss for every value of one weight, the one that matters most in the first layer. It has just been set to 0, and the map shows the damage.',
        'The slope says which way is down. Training takes a small step that way, for all weights at once, again and again. Backpropagation finds the slopes: the chain rule, worked from the loss back to the first layer.',
      ],
      formula: `${V('w')} ← ${V('w')} − ${V('η')} · ∂${V('L')}/∂${V('w')}`,
      readings: () => [
        { value: Number.isFinite(lab.valley.loss()) ? fixed(lab.valley.loss(), 3) : '–', label: 'loss now', accent: true },
        { value: Number.isFinite(floor) ? fixed(floor, 3) : '–', label: 'loss as trained' },
      ],
      tries: [
        {
          id: 'walk',
          label: () => 'Walk down',
          run: async (alive) => {
            await fromZero();
            if (!alive()) return;
            lab.valley.setRate('walk');
            await lab.valley.walk();
            left = lab.valley.value();
            return lab.valley.report();
          },
        },
        {
          id: 'leap',
          label: () => 'A step ten times as big',
          run: async (alive) => {
            await fromZero();
            if (!alive()) return;
            lab.valley.setRate('leap');
            const from = lab.valley.loss();
            const { past } = await lab.valley.step();
            left = lab.valley.value();
            return `One step${past ? ', and it is past the floor and up the other side' : ''}: loss ${sig(from)} → ${sig(lab.valley.loss())}. The learning rate, η, was ten times as big, and a step is η times the slope.`;
          },
        },
        {
          id: 'check',
          label: () => 'Check the slopes',
          on: () => document.documentElement.dataset.aside === 'check',
          run: async () => {
            const root = document.documentElement;
            if (root.dataset.aside === 'check') {
              delete root.dataset.aside;
              return '';
            }
            root.dataset.aside = 'check';
            const { checked, places } = await lab.valley.check();
            return `Every weight nudged and the loss measured again: all ${int(checked)} slopes agree with backpropagation to ${places} decimal places.`;
          },
        },
      ],
      code: [
        excerpt('src/nn/network.ts', 'tour-backward', 'The chain rule for a dense layer. g says how the loss changes with a unit’s sum. Times the input it is the slope for a weight; times the weight it is passed on to the layer before.'),
        excerpt('src/nn/optim.ts', 'tour-step', 'The step itself: plain gradient descent. The networks of this tour use Adam, which also adapts the size of every weight’s step to the slopes it has seen.'),
      ],
      enter: async (alive) => {
        floor = NaN;
        lab.valley.setRate('walk');
        if (await solve(alive)) await wipe(alive);
      },
    },
    {
      stage: 'fit',
      title: 'Don’t memorise',
      text: () => [
        'A network can study too hard. This one starts with 354 weights and biases and only 60 examples, and the data is noisy: some points lie on the wrong side. It bends its border around single points to get those right too.',
        'New points have other noise, so all that detail is wasted: on those it does much worse. The gap is called overfitting, and it is why a network is always tested on examples it has never seen. The surest cure is more examples.',
      ],
      readings: () => {
        const a = accuracy();
        return [
          { value: share(a.train), label: `of its ${many('train')}examples right` },
          newPoints(),
        ];
      },
      tries: [
        {
          id: 'new',
          label: () => 'Show the new points',
          on: () => boundaryOpts.showTest,
          run: () => {
            setBoundaryOpts({ showTest: !boundaryOpts.showTest });
            return boundaryOpts.showTest ? 'Outlined: the points it has never seen. Many lie on the wrong side of the wiggles.' : '';
          },
        },
        {
          id: 'more',
          label: () => (store.data?.trainY.length === 600 ? 'Back to 60 examples' : 'Ten times the examples'),
          run: async (alive) => {
            const more = store.data?.trainY.length !== 600;
            const before = accuracy().test;
            await begin(more ? MANY : FEW);
            if (!more) return '';
            // The figures waver while it trains: say only what they show.
            const better = () => accuracy().test > before;
            await until(() => (store.status?.seen ?? 0) > 9000 && (better() || !store.running), alive);
            return `With 600 examples it no longer pays to bend around single points. The gap closes${better() ? ', and new points fare better' : ''}.`;
          },
        },
      ],
      code: [excerpt('src/train/trainer.ts', 'tour-train', 'One training step: a handful of examples forward and backward, then one update. Only training examples come through here. The new points are counted, never learnt from.')],
      enter: () => begin(FEW),
    },
    {
      stage: 'digits',
      title: 'Look for strokes',
      text: () => [
        'A picture is numbers too: 28 × 28 shades of grey. A unit wired to all 784 of them has to learn every stroke again for each place it can be.',
        'A convolutional layer slides one small filter, 3 × 3, across the whole picture instead. Eight filters take 80 weights and biases; eight ordinary units would take 6,280.',
        'This network learnt from 60,000 handwritten digits, using the engine on this page. Of 10,000 new ones it reads 98.7% correctly. Now draw one yourself.',
      ],
      readings: () => {
        const r = read();
        return [
          { value: r ? String(r.digit) : '–', label: !r ? 'nothing drawn yet' : r.drawn ? 'is what it reads in your drawing' : 'is what it reads in this test digit', accent: true },
          { value: r ? pct(r.sure) : '–', label: 'sure of it' },
        ];
      },
      tries: [
        {
          id: 'sketch',
          label: () => (sketched ? 'Draw another' : 'Draw one for me'),
          run: async () => {
            await lab.pad.sketch(DIGITS[sketched++ % DIGITS.length]);
          },
        },
        { id: 'clear', label: () => 'Clear', run: () => lab.pad.clear() },
      ],
      code: [excerpt('src/nn/network.ts', 'tour-conv', 'A convolution. im2col lays out every 3 × 3 patch as a column of a matrix, so that sliding the filters over the picture becomes one matrix product with shared weights.')],
      enter: async (alive) => {
        rest();
        sketched = 0;
        lab.pad.clear();
        // The text tells of one network: any other, however good, makes way for it (the reader's comes back).
        if (store.dataset === 'mnist' && reader === weightsNow()) return;
        // The pad comes on stage at once; the test digits and the network follow. Drawing works without the former.
        if (store.dataset !== 'mnist') setDataset('mnist').catch(console.error);
        const problem = await lab.digits();
        if (problem && alive()) return problem;
        if (!problem && alive()) reader = weightsNow();
      },
    },
    {
      stage: 'contents',
      title: 'That is the whole idea',
      text: () => [
        'Draw lines. Bend them. Measure how wrong the answer is, and step downhill. Test on examples it has never seen. Look for the same stroke everywhere.',
        'Bigger networks are made of the same parts: more weights, more layers, other ways to wire them up.',
        `Everything you saw ran in this page. The engine behind it, backpropagation included, is about ${int(Math.round(ENGINE_LINES / 50) * 50)} lines of TypeScript written for it, without a machine-learning library.`,
      ],
      readings: () => [],
      tries: [],
      code: [],
      enter: async () => rest(),
    },
  ];
}
