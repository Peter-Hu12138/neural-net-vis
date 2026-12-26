/**
 * Prints public/card.png, the picture that chat apps and social networks show for a link to the page:
 * the poster of the front page, as a network printed it on the running page, with a larger line of words.
 *
 *   npm run build && npx vite preview --port 4173 &
 *   node scripts/card.mjs http://localhost:4173/ public/card.png
 */
import { chromium } from '@playwright/test';

const [url = 'http://localhost:4173/', out = 'public/card.png'] = process.argv.slice(2);
const browser = await chromium.launch(process.env.E2E_CHROMIUM ? { executablePath: process.env.E2E_CHROMIUM } : {});
// With reduced motion the network learns out of sight, and the poster shows the finished picture only.
const page = await browser.newPage({ viewport: { width: 1200, height: 760 }, colorScheme: 'light', reducedMotion: 'reduce' });
await page.goto(url);
await page.addStyleTag({
  content: `
    .poster { height: 630px; min-height: 0; }
    .poster-name { font-size: 270px; }
    .poster-words { width: 480px; gap: 14px; padding: 30px 40px 34px 34px; font-size: 21px; }
    .poster-words > :not(.poster-claim) { display: none; }
    .poster-claim { font-size: 54px; line-height: 1; }
    .poster-words::after { content: 'Live in your browser.\\A No machine-learning library.'; white-space: pre; }`,
});
const raster = page.locator('#poster-raster');
await raster.and(page.locator('[height="630"]')).waitFor({ timeout: 60_000 });
await page.locator('#poster-raster[data-state="done"]').waitFor({ timeout: 60_000 });
await page.evaluate(() => document.fonts.ready);
await page.waitForTimeout(500);
await page.screenshot({ path: out, clip: { x: 0, y: 0, width: 1200, height: 630 } });
await browser.close();
console.log(`wrote ${out}`);
