import { expect, test, type Page } from '@playwright/test';

/** Section 06, "One weight at a time": the loss curve of one weight, its slope, and the gradient check. */

interface Raster {
  store: {
    net: { blocks: { W: Float32Array; b: Float32Array }[]; getWeights(): Float32Array[] };
    evals: { acc: number; loss: number }[];
    status: { epochFraction: number } | null;
    running: boolean;
    data: unknown;
  };
  actions: {
    setDataset(id: string): Promise<void>;
    setSpec(s: unknown[]): void;
    setSpeed(s: string): void;
    play(): void;
    pause(): void;
  };
}
const num = async (page: Page, k: number) => Number((await page.locator('.valley-kpis b').nth(k).textContent())!.replace('−', '-'));
const [WEIGHT, LOSS, BACKPROP] = [0, 1, 2];
const acc = (page: Page) => page.evaluate(() => (window as unknown as { raster: Raster }).raster.store.evals.at(-1)?.acc ?? 0);
const ready = (page: Page) => expect(page.locator('#valley-step')).toBeEnabled({ timeout: 60_000 });

/** Trains 6 tanh units on XOR to the end and scrolls to the section. */
async function trainedXor(page: Page): Promise<void> {
  await page.goto('/');
  await page.waitForFunction(() => (window as unknown as { raster: Raster }).raster.store.evals.length > 0);
  await page.evaluate(async () => {
    const { actions } = (window as unknown as { raster: Raster }).raster;
    await actions.setDataset('xor');
    actions.setSpec([{ kind: 'dense', units: 6, act: 'tanh' }]);
    actions.setSpeed('max');
    actions.play();
  });
  await page.waitForFunction(() => ((window as unknown as { raster: Raster }).raster.store.status?.epochFraction ?? 0) > 60, null, { timeout: 60_000 });
  await page.evaluate(() => (window as unknown as { raster: Raster }).raster.actions.pause());
  await page.locator('#valley').scrollIntoViewIfNeeded();
  await ready(page);
}

test('wiping one weight breaks the live network, and following its slope mends it', async ({ page }) => {
  await trainedXor(page);
  await expect.poll(() => acc(page)).toBeGreaterThan(0.96);
  const good = await acc(page);
  const loss = await num(page, LOSS);
  const home = await num(page, WEIGHT);
  await page.click('#valley-wipe');
  await expect(page.locator('#valley-say')).toContainText('Without this weight the loss is');
  expect(await num(page, WEIGHT)).toBe(0);
  expect(await num(page, LOSS)).toBeGreaterThan(5 * loss);
  // The whole page follows: the trainer has measured the broken network on the test points.
  await expect.poll(() => acc(page)).toBeLessThan(good - 0.03);
  // The sum on the page is the update rule with the numbers of this weight.
  const rate = Number(await page.locator('[data-rate=walk]').textContent());
  const sum = (await page.locator('#valley-work').textContent())!.replaceAll('−', '-');
  expect(Number(sum.split('= ').at(-1))).toBeCloseTo(-rate * (await num(page, BACKPROP)), 1);
  await page.click('#valley-walk');
  await expect(page.locator('#valley-say')).toContainText(/At the floor after \d+ steps?/, { timeout: 20_000 });
  await expect.poll(() => acc(page)).toBeGreaterThan(good - 0.03);
  expect(Math.sign(await num(page, WEIGHT))).toBe(Math.sign(home));
  // Back to exactly the network it was.
  await page.click('#valley-back');
  await expect.poll(() => num(page, WEIGHT)).toBe(home);
  await expect.poll(() => acc(page)).toBe(good);
});

test('backpropagation and measurement agree on every slope', async ({ page }) => {
  await trainedXor(page);
  await expect(page.locator('#valley-verdict')).toContainText(/All 32 slopes agree to [56] decimal places/);
  for (const button of ['#valley-wipe', '#valley-step', '#valley-back', '#valley-another']) {
    await page.click(button);
    await page.waitForTimeout(700);
    await ready(page);
    // Read together: between two reads the numbers could have moved on.
    const [a, b] = await page.locator('.valley-kpis b').evaluateAll((els) => els.slice(2).map((e) => Number(e.textContent!.replace('−', '-'))));
    expect(Math.abs(a - b), button).toBeLessThan(0.00015);
  }
});

test('three rates: one crawls, one walks, one leaps past the floor', async ({ page }) => {
  await trainedXor(page);
  const home = Math.abs(await num(page, WEIGHT));
  const steps: Record<string, number> = {};
  for (const pace of ['crawl', 'walk', 'leap']) {
    await page.click('#valley-back', { timeout: 2000 }).catch(() => undefined);
    await ready(page);
    await page.click('#valley-wipe');
    await expect(page.locator('#valley-say')).toContainText('Without this weight');
    await page.click(`[data-rate=${pace}]`);
    if (pace === 'leap') {
      await page.click('#valley-step');
      // From some starts the far wall is higher than where the step began, and the page says so.
      await expect(page.locator('#valley-say')).toHaveText(/^(Loss|The loss went up,) /);
      expect(Math.abs(await num(page, WEIGHT))).toBeGreaterThan(home);
      continue;
    }
    await page.click('#valley-walk');
    await expect(page.locator('#valley-say')).toContainText(/\d+ steps?/, { timeout: 20_000 });
    steps[pace] = Number(/(\d+) steps?/.exec((await page.locator('#valley-say').textContent())!)![1]);
  }
  expect(steps.walk).toBeLessThanOrEqual(9);
  expect(steps.crawl).toBeGreaterThan(steps.walk);
});

test('the dot can be dragged and moved with the keyboard, and the boundary follows at once', async ({ page }) => {
  await trainedXor(page);
  const plot = page.locator('.valley-plot');
  const weights = () => page.evaluate(() => (window as unknown as { raster: Raster }).raster.store.net.getWeights().map((a) => [...a]));
  const before = await weights();
  const box = (await plot.boundingBox())!;
  await page.mouse.move(box.x + box.width * 0.75, box.y + box.height / 2);
  await page.mouse.down();
  for (let k = 0; k <= 20; k++) await page.mouse.move(box.x + box.width * (0.75 - 0.025 * k), box.y + box.height / 2);
  // Still held: the live network has the dragged value and nothing has snapped it back.
  await page.waitForTimeout(400);
  const held = await num(page, WEIGHT);
  expect(held).toBeLessThan(-1);
  const during = await weights();
  expect(during.flat().filter((v, i) => v !== before.flat()[i]).length).toBe(1);
  await page.mouse.up();
  await expect.poll(() => acc(page)).toBeLessThan(0.95);
  expect(await num(page, WEIGHT)).toBe(held);
  // Keyboard: one nudge to the right, and the steps of the section above stay where they are.
  const step = await page.locator('.bp-title .bp-count').textContent();
  await plot.focus();
  await page.keyboard.press('ArrowRight');
  await expect.poll(() => num(page, WEIGHT)).toBeGreaterThan(held);
  expect(await page.locator('.bp-title .bp-count').textContent()).toBe(step);
  expect(await plot.getAttribute('aria-valuetext')).toMatch(/loss/);
});

test('while training runs the valley moves along and cannot be touched', async ({ page }) => {
  await trainedXor(page);
  await page.click('#reset');
  await page.evaluate(() => (window as unknown as { raster: Raster }).raster.actions.setSpeed('normal'));
  await ready(page);
  const start = await num(page, LOSS);
  await page.evaluate(() => (window as unknown as { raster: Raster }).raster.actions.play());
  await expect(page.locator('#valley-step')).toBeDisabled();
  await expect(page.locator('#valley-work')).toContainText('the valley moves too');
  await expect.poll(() => num(page, LOSS), { timeout: 20_000 }).toBeLessThan(start / 2);
  await page.evaluate(() => (window as unknown as { raster: Raster }).raster.actions.pause());
  await ready(page);
});

test('it works on a convolutional network and stays smooth', async ({ page }) => {
  await page.goto('/');
  await page.click('#load-trained');
  await expect.poll(() => acc(page), { timeout: 60_000 }).toBeGreaterThan(0.9);
  await page.locator('#valley').scrollIntoViewIfNeeded();
  await ready(page);
  await expect(page.locator('#valley-name')).toHaveText(/Conv 1, filter \d, row \d, column \d/);
  await expect(page.locator('.valley-check')).toContainText('ReLU and max-pooling put corners in the loss');
  await page.click('#valley-check');
  await expect(page.locator('#valley-verdict')).toContainText(/40 of 26,698 slopes, picked at random, agree to [3-7] decimal places/, { timeout: 60_000 });
  await page.selectOption('#valley-layer', { label: 'Output' });
  await ready(page);
  await expect(page.locator('#valley-name')).toHaveText(/Output, “\d”, from unit \d+/);
});

test('it fits a phone and starts afresh with other data', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await trainedXor(page);
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
  await page.click('#valley-wipe');
  await expect(page.locator('#valley-say')).toContainText('Without this weight');
  await page.evaluate(() => (window as unknown as { raster: Raster }).raster.actions.setDataset('blobs'));
  await expect(page.locator('#valley-say')).toHaveText('');
  await ready(page);
  await expect(page.locator('#valley-back')).toBeDisabled();
});
