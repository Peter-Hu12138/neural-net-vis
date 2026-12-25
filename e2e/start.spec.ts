import { expect, test, type Page } from '@playwright/test';

/** The first minute on the page: the logo that draws itself, the way to the pad, honest guesses. */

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

test('a network draws the wordmark, and can be watched again', async ({ page }) => {
  await page.goto('/');
  // It stays an ordinary heading for search engines and screen readers.
  await expect(page.getByRole('heading', { level: 1, name: 'Raster' })).toBeVisible();
  const net = page.locator('.wordmark-net');
  await expect(net).toHaveAttribute('data-state', 'learning');
  await expect(page.locator('#fact-logo')).toContainText('learning to draw');
  await expect(net).toHaveAttribute('data-state', 'done', { timeout: 60_000 });
  expect(Number(await net.getAttribute('data-acc'))).toBeGreaterThan(0.98);
  await expect(page.locator('#fact-logo')).toContainText(/a neural network, trained in \d+\.\d s/);
  // The drawing covers the heading's own text and stops short of the square after it.
  const box = await page.evaluate(() => {
    const r = (s: string) => document.querySelector(s)!.getBoundingClientRect();
    const [n, t, d] = [r('.wordmark-net'), r('.wordmark-text'), r('.wordmark-dot')];
    return { left: t.left - n.left, right: n.right - t.right, base: Math.abs(n.bottom - d.bottom) };
  });
  expect(box.left).toBeGreaterThan(0);
  expect(box.right).toBeGreaterThan(0);
  expect(box.base).toBeLessThan(12);
  await page.getByRole('button', { name: 'Watch the logo learn again' }).click();
  await expect(net).toHaveAttribute('data-state', 'learning');
  await expect(net).toHaveAttribute('data-state', 'done', { timeout: 60_000 });
});

test('with reduced motion the wordmark appears finished', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/');
  await expect(page.locator('.wordmark')).toHaveClass(/is-drawn/, { timeout: 60_000 });
  await expect(page.locator('.wordmark-net')).toHaveAttribute('data-state', 'done');
});

for (const [name, size] of [['desktop', { width: 1440, height: 900 }], ['phone', { width: 390, height: 844 }]] as const) {
  test(`"Draw a digit" leads to a pad that reads digits (${name})`, async ({ page }) => {
    await page.setViewportSize(size);
    await page.goto('/');
    await expect(page.locator('#guess')).toContainText(/This network is untrained\. It gets \d+\.\d% of the test digits right/);
    await page.getByRole('link', { name: 'Draw a digit' }).click();
    await expect(page.locator('#model-provenance')).toHaveText('MNIST small CNN, pretrained (98.7% test)');
    await expect(page.locator('#guess')).toBeHidden();
    // The section comes to rest just below the sticky bar.
    await expect
      .poll(() => page.evaluate(() => Math.round(document.getElementById('draw')!.getBoundingClientRect().top - document.getElementById('bar')!.offsetHeight)))
      .toBe(16);
    await drawThree(page);
    await expect(page.locator('.pred-digit')).toHaveText('3');
    expect(parseFloat((await page.locator('.pred-conf').textContent())!)).toBeGreaterThan(90);
  });
}

test('the address of the pad opens it with a network that reads digits', async ({ page }) => {
  await page.goto('/#draw');
  await expect(page.locator('#model-provenance')).toContainText('MNIST small CNN, pretrained');
  await expect
    .poll(() => page.evaluate(() => Math.round(document.getElementById('draw')!.getBoundingClientRect().top - document.getElementById('bar')!.offsetHeight)))
    .toBe(16);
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
