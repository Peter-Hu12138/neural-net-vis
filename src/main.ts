import './fonts.css';
import './tokens.css';
import './styles.css';
import * as actions from './actions';
import { client, loading, setDataset } from './actions';
import { breathe } from './breathe';
import { noun } from './data/datasets';
import { store } from './store';
import { mountBackprop } from './ui/backprop';
import { mountBoundary } from './ui/boundary';
import { mountBuilder } from './ui/builder';
import { mountCharts } from './ui/charts';
import { mountControls } from './ui/controls';
import { mountDataPanel } from './ui/dataPanel';
import { mountDatasetPicker } from './ui/datasetPicker';
import { $, int } from './ui/dom';
import { mountDrawpad } from './ui/drawpad';
import { mountInspector } from './ui/inspector';
import { mountModelPanel } from './ui/modelPanel';
import { mountNetworkView } from './ui/networkView';
import { mountPoster } from './ui/poster';
import { drawDigits, goTo, loadTrained, mountStart } from './ui/quickstart';
import { analysis } from './analysis/client';
import { DEFAULT_N, embedCount } from './analysis/embed';
import { mountAttribution } from './ui/attributionView';
import { mountDistributions } from './ui/distView';
import { mountEmbedding } from './ui/embeddingView';
import { mountUnits } from './ui/unitsView';
import { mountValley } from './ui/valley';
import { followAddress } from './tour/route';

/** Builds one section, then lets the browser paint and answer before the next. */
const build = async <T>(mount: () => T): Promise<T> => {
  const made = mount();
  await breathe();
  return made;
};
// The poster comes first. Until all sections are there, the lab stays blank (styles.css), so that nothing jumps.
await build(mountPoster);
await build(mountControls);
await build(mountDatasetPicker);
const models = await build(mountModelPanel);
await build(mountBuilder);
await build(mountNetworkView);
const pad = await build(mountDrawpad);
await build(mountBoundary);
await build(mountInspector);
await build(mountCharts);
await build(mountBackprop);
const valley = await build(() => mountValley($('valley')));
await build(mountDataPanel);
await build(mountDistributions);
await build(mountUnits);
await build(mountAttribution);
await build(mountEmbedding);

const engine = () => {
  $('fact-engine').textContent =
    client.mode === 'worker' ? 'In-browser, Web Worker' : client.mode === 'main-thread' ? 'In-browser, main thread' : 'Starting…';
};
engine();
const engineTimer = setInterval(() => {
  engine();
  if (client.mode !== 'starting') clearInterval(engineTimer);
}, 250);

const dataFact = () => {
  const info = store.info;
  const d = store.data;
  const el = $('fact-data');
  if (loading) el.textContent = `${info.name}, loading ${loading.done}/${loading.total}…`;
  else if (!d) el.textContent = `${info.name}, loading…`;
  else el.textContent = `${info.name} · ${int(d.trainY.length)} train · ${int(d.testY.length)} test`;
  const input = $('fact-input');
  const s = store.input;
  input.textContent = info.kind === 'image' ? `${s.h} × ${s.w} px, ${s.c === 1 ? 'grey' : 'colour'}` : `${s.c} feature${s.c === 1 ? '' : 's'} from ${info.dims}-D points`;
};
store.on('dataset', dataFact);
// Section 03 is about trying the model on your own input; what that means depends on the data.
const tryTitle = () => {
  const info = store.info;
  $('h-draw').textContent = info.kind === 'points' ? 'Decision boundary' : info.image!.shape.c === 3 ? 'Try a photo' : 'Draw';
  $('drawpad').hidden = info.kind === 'points';
  $('boundary').hidden = info.kind !== 'points';
};
store.on('dataset', tryTitle);
tryTitle();

// Section notes name the samples the way the dataset does ("digits", "images", "points").
const notes = () => {
  const info = store.info;
  const many = noun(info, 2);
  const pts = info.kind === 'points';
  $('note-data').textContent = pts
    ? 'Pick any point as the network’s input, and see the features it is turned into.'
    : `Pick any ${noun(info)} as the network's input, or add your own images to the training set.`;
  // 3-D data: the cards map a slice through the cube, not a plane of the data.
  $('note-units').textContent = pts
    ? `What each unit responds to: the test points that excite it most, and its response ${info.dims === 3 ? 'over a slice through the 3-D space' : 'across the plane'}.`
    : `What each filter and unit responds to: the test ${many} that excite it most, and an input synthesised to excite it.`;
  $('note-attr').textContent = pts
    ? 'Which input features drive the prediction for the current point, measured several ways.'
    : 'Which pixels drive the prediction for the current input, measured four different ways.';
  // Section 11 maps every test point when there are at most 1,000, else ⌊1,000 / classes⌋ of each
  // class (999 for three classes): the same count its map holds.
  const n = store.data ? embedCount(store.data.testY, DEFAULT_N, store.classes) : DEFAULT_N;
  $('note-embed').textContent = `How a layer arranges ${pts && !store.data ? 'the test points' : `${int(n)} test ${noun(info, n)}`}, flattened to two dimensions with PCA or t-SNE.`;
};
store.on('dataset', notes);
store.on('data', notes);
notes();
store.on('data', dataFact);

document.querySelector('.page')!.classList.add('is-ready');
await breathe();

setDataset('mnist').catch((err: unknown) => {
  $('fact-data').textContent = `${store.info.name} failed to load: ${err instanceof Error ? err.message : String(err)}. Reload to retry.`;
});

mountStart(models);
followAddress({ pad, valley, digits: () => loadTrained('mnist'), remember: () => models.remember() }, () => void drawDigits(true), () => goTo('lab', true));

// Exposed for the browser tests and for poking around in the console.
(window as unknown as { raster: unknown }).raster = { store, client, analysis, actions };
