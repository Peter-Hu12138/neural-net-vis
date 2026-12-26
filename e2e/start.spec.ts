import { expect, test, type Page } from '@playwright/test';

/** The first minute on the page: the poster that prints itself, the ways in, honest guesses. */

/** Draws a 3 on the pad with the mouse. */
async function drawThree(page: Page): Promise<void> {
  const r = (await page.locator('.pad').boundingBox())!;
  const at = ([x, y]: number[]) => [r.x + x * r.width, r.y + y * r.height] as const;
  const path = [[0.3, 0.25], [0.5, 0.17], [0.68, 0.3], [0.5, 0.46], [0.7, 0.62], [0.5, 0.82], [0.28, 0.74]];
  await page.mouse.move(...at(path[0]));
  await page.mouse.down();
  for (const q of path.slice(1)) await page.mouse.move(...at(q), { steps: 8 });
  await page.mouse.up();
}

/** How far the pad's section begins below the bar that stays on top (on a phone only its first line does). */
const underBar = (page: Page) =>
  page.evaluate(() => {
    const stuck = [...document.querySelectorAll<HTMLElement>('#bar, #bar .bar-group')].find((e) => e.offsetHeight)!;
    return Math.round(document.getElementById('draw')!.getBoundingClientRect().top - stuck.getBoundingClientRect().bottom) + 0; // never −0
  });

test('the page loads without an error, a failed request, or a request to any other server', async ({ page, baseURL }) => {
  const bad: string[] = [];
  page.on('console', (m) => m.type() === 'error' && bad.push(m.text()));
  page.on('pageerror', (e) => bad.push(String(e)));
  page.on('response', (r) => r.status() >= 400 && bad.push(`${r.status()} ${r.url()}`));
  page.on('request', (r) => /^(https?|wss?):/.test(r.url()) && !r.url().startsWith(baseURL!) && bad.push(`outside: ${r.url()}`));
  await page.goto('/');
  await expect(page.locator('#fact-data')).toContainText('20,000 train');
  expect((await page.request.get('/favicon.svg')).ok()).toBe(true);
  // The typefaces come with the page.
  await expect.poll(() => page.evaluate(() => [document.fonts.check('900 60px Archivo'), document.fonts.check('500 13px "IBM Plex Mono"')])).toEqual([true, true]);
  await page.waitForTimeout(500);
  expect(bad).toEqual([]);
});

const raster = (page: Page) => page.locator('#poster-raster');
const figure = async (page: Page, name: 'seen' | 'right') => Number(await raster(page).getAttribute(`data-${name}`));

/** Share of the poster's right half that is printed in red. */
const red = (page: Page) =>
  page.evaluate(() => {
    const c = document.querySelector<HTMLCanvasElement>('#poster-raster')!;
    const [w, h] = [c.width >> 1, c.height];
    const px = c.getContext('2d')!.getImageData(w, 0, w, h).data;
    let on = 0;
    for (let i = 0; i < px.length; i += 4) if (px[i] > 200 && px[i + 1] < 120) on++;
    return on / (w * h);
  });

test('a network prints the poster while it learns; it can be paused, and starts over', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1, name: 'Raster' })).toBeVisible();
  await expect(raster(page)).toHaveAttribute('data-state', 'learning');
  // At first it knows nothing: an even screen, about as much red as paper.
  await expect.poll(() => figure(page, 'seen')).toBeGreaterThan(0);
  expect(await red(page)).toBeGreaterThan(0.3);
  expect(await red(page)).toBeLessThan(0.7);
  await expect(page.locator('#poster-now')).toContainText(/^[\d,]+ examples so far\. It gets \d+\.\d% of 500 new points right\.$/);
  await expect.poll(() => figure(page, 'right'), { timeout: 60_000 }).toBeGreaterThan(0.97);

  await page.getByRole('button', { name: 'Pause' }).click();
  await expect(raster(page)).toHaveAttribute('data-state', 'paused');
  await page.waitForTimeout(400);
  const held = await figure(page, 'seen');
  await page.waitForTimeout(800);
  expect(await figure(page, 'seen')).toBe(held);
  await page.getByRole('button', { name: 'Go on' }).click();
  await expect(raster(page)).toHaveAttribute('data-state', 'done', { timeout: 60_000 });
  expect(await figure(page, 'seen')).toBe(25_000);
  await page.getByRole('button', { name: 'Again' }).click();
  await expect(raster(page)).toHaveAttribute('data-state', 'learning');
  await expect.poll(() => figure(page, 'seen')).toBeLessThan(20_000);
});

test('a click on the poster is one more example, and the network changes its mind', async ({ page }) => {
  await page.goto('/');
  await expect(raster(page)).toHaveAttribute('data-state', 'done', { timeout: 60_000 });
  const box = (await raster(page).boundingBox())!;
  // Every score it shows for the reader's points, however briefly.
  await raster(page).evaluate((c) => {
    const w = window as unknown as { scores: string[] };
    w.scores = [];
    new MutationObserver(() => w.scores.push((c as HTMLElement).dataset.yours!)).observe(c, { attributeFilter: ['data-yours'] });
  });
  await raster(page).click({ position: { x: 0.675 * box.width, y: 0.5 * box.height } });
  await expect(raster(page)).toHaveAttribute('data-yours', '1/1', { timeout: 60_000 });
  expect(await page.evaluate(() => (window as unknown as { scores: string[] }).scores)).toContain('0/1');
  await expect(page.locator('#poster-now')).toContainText('and 1 of your 1.');
  // What was learnt before is not forgotten for it, and the poster does not start over by itself.
  await expect(raster(page)).toHaveAttribute('data-state', 'done', { timeout: 60_000 });
  expect(await figure(page, 'right')).toBeGreaterThan(0.85);
  await page.waitForTimeout(8000);
  await expect(raster(page)).toHaveAttribute('data-yours', '1/1');
});

test('the poster rests out of sight, and follows the window', async ({ page }) => {
  await page.goto('/');
  await expect.poll(() => figure(page, 'seen')).toBeGreaterThan(0);
  await page.getByRole('link', { name: 'Open the lab' }).click();
  await expect.poll(() => page.evaluate(() => Math.round(document.querySelector('#bar')!.getBoundingClientRect().top))).toBe(0);
  await page.waitForTimeout(400);
  const left = await figure(page, 'seen');
  await page.waitForTimeout(1000);
  expect(await figure(page, 'seen')).toBe(left);
  await page.evaluate(() => scrollTo(0, 0));
  await expect.poll(() => figure(page, 'seen')).toBeGreaterThan(left);
  await page.setViewportSize({ width: 820, height: 1000 });
  await expect.poll(async () => Math.round((await raster(page).boundingBox())!.width)).toBe(820);
});

test('with reduced motion the poster appears finished', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/');
  const states = new Set<string | null>();
  await expect
    .poll(async () => {
      states.add(await raster(page).getAttribute('data-seen'));
      return raster(page).getAttribute('data-state');
    }, { timeout: 60_000 })
    .toBe('done');
  // No state on the way was shown.
  expect([...states].filter((s) => s !== null && s !== '25000')).toEqual([]);
  expect(await figure(page, 'right')).toBeGreaterThan(0.97);
});

for (const [name, size] of [['desktop', { width: 1440, height: 900 }], ['phone', { width: 390, height: 844 }]] as const) {
  test(`"Draw a digit" leads to a pad that reads digits (${name})`, async ({ page }) => {
    await page.setViewportSize(size);
    await page.goto('/');
    await expect(page.locator('#guess')).toContainText(/This network is untrained\. It gets \d+\.\d% of the test digits right/);
    await page.getByRole('link', { name: 'Draw a digit' }).click();
    await expect(page.locator('#model-provenance')).toHaveText('MNIST small CNN, pretrained (98.7% test)');
    await expect(page.locator('#guess')).toBeHidden();
    // The section comes to rest right under the sticky bar.
    await expect
      .poll(() => underBar(page))
      .toBe(0);
    await drawThree(page);
    await expect(page.locator('.pred-digit')).toHaveText('3');
    expect(parseFloat((await page.locator('.pred-conf').textContent())!)).toBeGreaterThan(90);
  });
}

test('the address of the pad opens it with a network that reads digits', async ({ page }) => {
  await page.goto('/#draw');
  await expect(page.locator('#model-provenance')).toContainText('MNIST small CNN, pretrained');
  await expect
    .poll(() => underBar(page))
    .toBe(0);
  await drawThree(page);
  await expect(page.locator('.pred-digit')).toHaveText('3');
});

test('typed into an open page, the address of the pad works too; Back leaves the reader’s network alone', async ({ page }) => {
  const go = (hash: string) => page.evaluate((h) => void (location.hash = h), hash);
  const dataset = () => page.evaluate(() => (window as any).raster.store.dataset);
  const from = page.locator('#model-provenance');
  await page.goto('/');
  await expect(page.locator('#guess')).toBeVisible();
  await go('#draw');
  await expect(from).toContainText('MNIST small CNN, pretrained');
  // Out of the tour, as in a demonstration that jumps from place to place.
  await go('#tour-2');
  await expect(page.locator('#tour-title')).toHaveText('No line will do');
  await expect.poll(dataset).toBe('xor');
  await go('#draw');
  await expect(page.locator('#tour-title')).toHaveCount(0);
  await expect(from).toContainText('MNIST small CNN, pretrained');
  await drawThree(page);
  await expect(page.locator('.pred-digit')).toHaveText('3');
  // The reader's own choice of data survives a visit to the tour and the way back.
  await page.locator('#datasets').getByRole('button', { name: 'Spiral' }).click();
  await expect.poll(dataset).toBe('spiral');
  await go('#tour-1');
  await expect(page.locator('#tour-title')).toBeVisible();
  await expect.poll(dataset).not.toBe('spiral');
  await page.goBack();
  await expect(page.locator('#tour-title')).toHaveCount(0);
  await expect.poll(dataset).toBe('spiral');
  await page.waitForTimeout(1500);
  expect(await dataset()).toBe('spiral');
  expect(new URL(page.url()).hash).toBe('#draw');
});

test('an untrained network says that it guesses, and offers two ways out', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('#guess')).toBeVisible();
  await page.locator('#draw').scrollIntoViewIfNeeded();
  await drawThree(page);
  await expect(page.locator('.pred-digit')).not.toHaveText('?');

  // Loading a trained network keeps the drawing and reads it again.
  await page.getByRole('button', { name: 'Load a trained one' }).click();
  await expect(page.locator('#guess')).toBeHidden();
  await expect(page.locator('.pred-digit')).toHaveText('3');

  // A fresh start guesses again; training here is the other way out.
  await page.locator('#reset').click();
  await expect(page.locator('#guess')).toBeVisible();
  await page.getByRole('button', { name: 'Train it' }).click();
  await expect(page.locator('#guess')).toBeHidden({ timeout: 60_000 });
  await expect.poll(() => page.evaluate(() => (window as any).raster.store.evals.at(-1)?.acc ?? 0), { timeout: 60_000 }).toBeGreaterThan(0.5);
  await page.locator('#play').click();
});

test('a failed download says so and can be tried again', async ({ page }) => {
  await page.route('**/models/mnist-cnn.json', (r) => r.fulfill({ status: 503, body: 'busy' }));
  await page.goto('/');
  await page.getByRole('button', { name: 'Load a trained one' }).click();
  await expect(page.locator('#guess')).toContainText('the server answered 503');
  await page.unroute('**/models/mnist-cnn.json');
  await page.getByRole('button', { name: 'Load a trained one' }).click();
  await expect(page.locator('#model-provenance')).toContainText('MNIST small CNN, pretrained');
  await expect(page.locator('#guess')).toBeHidden();
});

test('the address of the lab opens it below the poster', async ({ page }) => {
  await page.goto('/#lab');
  await expect(page.locator('#fact-data')).toContainText('20,000 train');
  await expect.poll(() => page.evaluate(() => Math.round(document.querySelector('#bar')!.getBoundingClientRect().top))).toBe(0);
  await expect(page.locator('#network')).toBeInViewport();
});
