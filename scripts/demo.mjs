/**
 * Films docs/demo.gif, the recording at the top of the README, on the running page: the poster printing
 * itself, a line learnt, XOR without and with a hidden layer, one weight walking downhill, and a digit
 * being drawn and read. Needs ffmpeg.
 *
 *   npm run build && npx vite preview --port 4173 &
 *   node scripts/demo.mjs http://localhost:4173/ docs/demo.gif [demo.mp4]
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '@playwright/test';

const [url = 'http://localhost:4173/', gif = 'docs/demo.gif', mp4] = process.argv.slice(2);
const SIZE = { width: 1280, height: 720 }; // the smallest at which every step fits without scrolling
const dir = mkdtempSync(join(process.env.DEMO_TMP ?? tmpdir(), 'demo-'));

const browser = await chromium.launch(process.env.E2E_CHROMIUM ? { executablePath: process.env.E2E_CHROMIUM } : {});
const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1, colorScheme: 'light' });

// Films do not show the pointer: draw one.
await page.addInitScript(() => {
  addEventListener('DOMContentLoaded', () => {
    const p = document.createElement('div');
    p.innerHTML = '<svg width="22" height="28" viewBox="0 0 22 28"><path d="M2 2v19l5-4.6 3.4 8 3.6-1.6-3.4-7.8H18z" fill="#0c0c0b" stroke="#fff" stroke-width="1.6"/></svg>';
    Object.assign(p.style, { position: 'fixed', left: 0, top: 0, zIndex: 9999, pointerEvents: 'none', transform: 'translate(900px, 700px)' });
    document.body.append(p);
    addEventListener('mousemove', (e) => (p.style.transform = `translate(${e.clientX - 2}px, ${e.clientY - 2}px)`), true);
  });
});

// ── Filming ──
const cdp = await page.context().newCDPSession(page);
const frames = [];
let rolling = false;
/** How much faster than life the scene plays. */
let speed = 1;
let clock = 0;
let before = 0;
cdp.on('Page.screencastFrame', async ({ data, metadata, sessionId }) => {
  if (rolling) {
    const t = metadata.timestamp;
    clock += before ? (t - before) / speed : 0;
    before = t;
    const file = join(dir, `${String(frames.length).padStart(5, '0')}.png`);
    writeFileSync(file, Buffer.from(data, 'base64'));
    frames.push({ file, at: clock });
  }
  await cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {});
});
await cdp.send('Page.startScreencast', { format: 'png', everyNthFrame: 1 });
const scene = async (rate, act) => {
  speed = rate;
  before = 0;
  rolling = true;
  await act();
  rolling = false;
};

let mouse = { x: 900, y: 700 };
const point = async (sel, ms = 350) => {
  const r = await page.locator(sel).boundingBox();
  const to = { x: r.x + r.width * 0.6, y: r.y + r.height * 0.6 };
  const n = Math.max(6, Math.round(ms / 16));
  for (let i = 1; i <= n; i++) {
    const k = 0.5 - 0.5 * Math.cos((Math.PI * i) / n);
    await page.mouse.move(mouse.x + (to.x - mouse.x) * k, mouse.y + (to.y - mouse.y) * k);
    await page.waitForTimeout(10);
  }
  mouse = to;
};
const click = async (sel, ms) => {
  await point(sel, ms);
  await page.waitForTimeout(120);
  await page.mouse.click(mouse.x, mouse.y);
};
const figure = (i) => page.locator('#tour-readings dd').nth(i).textContent().then((t) => parseFloat(t.replace(/[%,]/g, '')) || 0);
const until = async (i, ok, ms = 30_000) => {
  for (const t0 = Date.now(); Date.now() - t0 < ms; await page.waitForTimeout(60)) if (ok(await figure(i))) return;
};

await page.goto(url);
const poster = page.locator('#poster-raster[data-seen]');
await poster.waitFor();

await scene(2, async () => {
  for (const t0 = Date.now(); Date.now() - t0 < 40_000; await page.waitForTimeout(60)) if (Number(await poster.getAttribute('data-right')) > 0.99) return;
});
await scene(1, async () => {
  await page.waitForTimeout(700);
  await click('a:text-is("Take the tour")');
  await page.locator('#tour-title').waitFor();
});
await scene(1.6, () => until(0, (acc) => acc > 98.5));
await scene(1, () => click('#tour-next'));
await scene(1.6, () => page.waitForTimeout(2800));
await scene(1, () => click('#tour-next'));
await scene(2.4, () => until(0, (acc) => acc > 97.5));
await scene(1, () => page.waitForTimeout(900));
await scene(1, () => click('#tour-next'));
await page.locator('#try-walk:enabled').waitFor(); // the network of this step is found off camera
await page.waitForTimeout(1500);
await scene(1, async () => {
  await page.waitForTimeout(500);
  await click('#try-walk');
  await page.locator('#tour-say', { hasText: 'At the floor' }).waitFor();
  await page.waitForTimeout(900);
});
await page.goto(new URL('#tour-6', url).href);
await page.reload();
await page.locator('#tour-readings', { hasText: 'in this test digit' }).waitFor({ timeout: 60_000 });
await page.mouse.move(mouse.x, mouse.y);
await page.waitForTimeout(600);
await scene(1, async () => {
  await click('#try-sketch', 500);
  await page.locator('#try-sketch:enabled').waitFor();
  await page.waitForTimeout(1500);
  await click('#try-sketch', 100);
  await page.waitForTimeout(150);
  await page.locator('#try-sketch:enabled').waitFor();
  await page.waitForTimeout(2200);
});
await cdp.send('Page.stopScreencast');
await browser.close();

// ── Cutting ──
const end = clock + 0.4;
const list = frames.map((f, i) => `file '${f.file}'\nduration ${Math.max(0.001, (frames[i + 1]?.at ?? end) - f.at).toFixed(4)}`).join('\n');
writeFileSync(join(dir, 'list.txt'), `${list}\nfile '${frames.at(-1).file}'\n`);
const input = ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', join(dir, 'list.txt')];
execFileSync('ffmpeg', [...input, '-vf', `fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=72:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle`, '-loop', '0', gif]);
if (mp4) execFileSync('ffmpeg', [...input, '-vf', 'fps=30,format=yuv420p', '-c:v', 'libx264', '-crf', '18', '-preset', 'slow', '-movflags', '+faststart', mp4]);
console.log(`${frames.length} frames, ${end.toFixed(1)} s, in ${dir}`);
