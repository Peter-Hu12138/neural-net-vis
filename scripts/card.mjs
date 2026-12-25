/**
 * Draws public/card.png, the picture that chat apps and social networks show for a link to the page:
 * the logo and the spirals of the tour's cover, both as networks drew them on the running page.
 *
 *   npm run build && npx vite preview --port 4173 &
 *   node scripts/card.mjs http://localhost:4173/ public/card.png
 */
import { readFileSync } from 'node:fs';
import { chromium } from '@playwright/test';

const [url = 'http://localhost:4173/', out = 'public/card.png'] = process.argv.slice(2);
const font = (file) => `url(data:font/woff2;base64,${readFileSync(`node_modules/${file}`).toString('base64')}) format('woff2')`;
const data = (png) => `data:image/png;base64,${png.toString('base64')}`;

const browser = await chromium.launch(process.env.E2E_CHROMIUM ? { executablePath: process.env.E2E_CHROMIUM } : {});
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 2, colorScheme: 'light' });

// The spirals, once the network has them: the plane alone, without its axes.
await page.emulateMedia({ reducedMotion: 'reduce' }); // it learns once and rests
await page.goto(new URL('#tour', url).href);
await page.locator('#tour-run', { hasText: 'Again' }).waitFor({ timeout: 120_000 });
await page.waitForTimeout(800);
const plane = page.locator('.bd-plane').first();
const frame = await plane.evaluate((c) => {
  // The frame is the only long unbroken dark line of the drawing: look for it from each side.
  const { width: w, height: h } = c;
  const px = c.getContext('2d').getImageData(0, 0, w, h).data;
  const dark = (x, y) => px[(y * w + x) * 4] < 60 && px[(y * w + x) * 4 + 3] > 200;
  const col = (x) => { let n = 0; for (let y = 0; y < h; y++) n += dark(x, y); return n > 0.7 * h; };
  const row = (y) => { let n = 0; for (let x = 0; x < w; x++) n += dark(x, y); return n > 0.7 * w; };
  const first = (n, test) => { for (let i = 0; i < n; i++) if (test(i)) return i; return 0; };
  const last = (n, test) => { for (let i = n - 1; i >= 0; i--) if (test(i)) return i; return n - 1; };
  const r = c.getBoundingClientRect();
  const k = r.width / w;
  return { x: r.x + first(w, col) * k, y: r.y + first(h, row) * k, right: r.x + (last(w, col) + 1) * k, bottom: r.y + (last(h, row) + 1) * k };
});
const inset = 2;
const spirals = await page.screenshot({
  clip: { x: frame.x + inset, y: frame.y + inset, width: frame.right - frame.x - 2 * inset, height: frame.bottom - frame.y - 2 * inset },
});

// The logo, as the page draws it.
await page.goto(url);
await page.locator('.wordmark.is-drawn').waitFor({ timeout: 120_000 });
await page.waitForTimeout(500);
const box = await page.evaluate(() => {
  const n = document.querySelector('.wordmark-net').getBoundingClientRect();
  const d = document.querySelector('.wordmark-dot').getBoundingClientRect();
  return { x: n.x, y: n.y, width: d.right - n.x + 2, height: Math.max(n.bottom, d.bottom) - n.y + 2 };
});
const logo = await page.screenshot({ clip: box });

const card = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
await card.setContent(`<!doctype html><style>
  @font-face { font-family: Archivo; src: ${font('@fontsource-variable/archivo/files/archivo-latin-wdth-normal.woff2')}; font-weight: 100 900; font-stretch: 62% 125%; }
  @font-face { font-family: Plex; src: ${font('@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-500-normal.woff2')}; }
  * { margin: 0; box-sizing: border-box; }
  body { width: 1200px; height: 630px; background: #f5f5f2; color: #0c0c0b; position: relative; overflow: hidden; }
  .logo { position: absolute; left: 44px; top: 40px; width: 452px; }
  .plane { position: absolute; right: 0; top: 0; width: 630px; height: 630px; border-left: 6px solid #0c0c0b; object-fit: cover; }
  .words { position: absolute; left: 48px; width: 474px; bottom: 44px; border-top: 6px solid #0c0c0b; padding-top: 18px; }
  h1 { font: 800 55px/1.02 Archivo; font-stretch: 112%; letter-spacing: -0.03em; }
  p { font: 500 19px/1.4 Plex; margin-top: 20px; color: #3f3f3b; }
</style><img class="logo" src="${data(logo)}"><img class="plane" src="${data(spirals)}">
<div class="words"><h1>See how a neural network learns.</h1><p>Live in your browser.<br>No machine-learning library.</p></div>`);
await card.evaluate(() => document.fonts.ready);
await card.waitForTimeout(300);
await card.screenshot({ path: out });
await browser.close();
console.log(`wrote ${out}`);
