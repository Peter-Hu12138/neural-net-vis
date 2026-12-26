import { readFileSync } from 'node:fs';
import { expect, test, type Page } from '@playwright/test';

/** The guided tour: every step keeps its word, on the lab's own network and with live numbers. */

interface Raster {
  store: {
    dataset: string;
    running: boolean;
    seed: number;
    spec: { kind: string; act: string }[];
    status: { seen: number } | null;
    evals: { acc: number }[];
    custom: unknown[];
    data: { trainX: Float32Array; trainY: Uint8Array } | null;
    net: { getWeights(): Float32Array[]; blocks: { W: Float32Array }[]; forward(x: Float32Array): Float32Array };
  };
}
type Win = { raster: Raster };

/** The live figures of the panel, as numbers (NaN for a dash). */
const figures = (page: Page) =>
  page.locator('#tour-readings dd').evaluateAll((els) => els.map((e) => Number(e.textContent!.replace(/[%,]/g, '').replace('−', '-') || NaN)));
const figure = async (page: Page, i: number) => (await figures(page))[i];
const say = (page: Page) => page.locator('#tour-say');
const atRest = (page: Page) => expect(page.locator('#tour-run')).toHaveText('Again', { timeout: 60_000 });

async function openAt(page: Page, step: number): Promise<void> {
  await page.goto(`/#tour-${step}`);
  await expect(page.locator('#tour-title')).toBeVisible();
}

/** Nothing sticks out, and nothing needs scrolling to be seen (on a laptop's screen). */
const overflow = (page: Page) =>
  page.evaluate(() => {
    const text = document.querySelector('.tour-text')!;
    const stage = [...document.querySelectorAll<HTMLElement>('.page, .tour-contents')].find((e) => e.offsetParent !== null || e.getClientRects().length)!;
    return Math.max(text.scrollHeight - text.clientHeight, stage.scrollHeight - stage.clientHeight, stage.scrollWidth - stage.clientWidth, document.documentElement.scrollWidth - innerWidth, 0);
  });

test('the way in, through the steps with the keyboard, and out again', async ({ page }) => {
  const bad: string[] = [];
  page.on('console', (m) => m.type() === 'error' && bad.push(m.text()));
  page.on('pageerror', (e) => bad.push(String(e)));
  await page.goto('/');
  await page.getByRole('link', { name: 'Take the tour' }).click();
  const title = page.locator('#tour-title');
  await expect(title).toHaveText('Draw a line');
  await expect(title).toBeFocused();
  await expect(page).toHaveURL(/#tour-1$/);
  // Only the tour is there: one heading of the first level, no control bar.
  await expect(page.getByRole('heading', { level: 1 })).toHaveCount(1);
  await expect(page.locator('#bar')).toBeHidden();
  await expect(page.locator('#poster')).toBeHidden();

  const titles = ['Draw a line', 'No line will do', 'Bend it', 'Walk downhill', 'Don’t memorise', 'Look for strokes', 'That is the whole idea'];
  for (const [i, t] of titles.entries()) {
    if (i) await page.keyboard.press('ArrowRight');
    await expect(title).toHaveText(t);
    await expect(page).toHaveURL(new RegExp(`#tour-${i + 1}$`));
    await expect(page.locator('.tour-dots [aria-current="step"]')).toHaveText(String(i + 1));
  }
  await page.keyboard.press('ArrowRight'); // the last page stays
  await expect(title).toHaveText(titles[6]);
  await page.keyboard.press('PageUp');
  await expect(title).toHaveText(titles[5]);
  // On a plot, the arrow keys belong to the plot.
  await page.keyboard.press('ArrowLeft');
  await page.locator('.bd-plane').first().focus();
  await page.keyboard.press('ArrowRight');
  await expect(title).toHaveText(titles[4]);
  await page.keyboard.press('Escape');
  await expect(page.locator('#tour-panel')).toHaveCount(0);
  await expect(page.locator('#bar')).toBeVisible();
  await expect(page).not.toHaveURL(/#/);
  // Out of the tour is into the lab: its control bar is at the top of the window.
  await expect.poll(() => page.evaluate(() => Math.round(document.querySelector('#bar')!.getBoundingClientRect().top))).toBe(0);
  expect(bad).toEqual([]);
});

test('addresses: a link opens its step, Back goes one step back and then out, Forward in again', async ({ page }) => {
  await openAt(page, 3);
  await expect(page.locator('#tour-title')).toHaveText('Bend it');
  await page.goto('/');
  await page.getByRole('link', { name: 'Take the tour' }).click();
  await page.locator('#tour-next').click();
  await expect(page).toHaveURL(/#tour-2$/);
  await page.goBack();
  await expect(page.locator('#tour-title')).toHaveText('Draw a line');
  await page.goBack();
  await expect(page.locator('#tour-panel')).toHaveCount(0);
  await expect(page.locator('#poster')).toBeVisible();
  expect(await page.evaluate(() => scrollY)).toBe(0);
  await page.goForward();
  await expect(page.locator('#tour-title')).toHaveText('Draw a line');
  await page.goForward();
  await expect(page.locator('#tour-title')).toHaveText('No line will do');
  // From the first step, back is the front page.
  await page.locator('#tour-prev').click();
  await expect(page.locator('#tour-title')).toHaveText('Draw a line');
  await page.getByRole('button', { name: 'Back to the front page' }).click();
  await expect(page.locator('#tour-panel')).toHaveCount(0);
  await expect(page.locator('#poster')).toBeInViewport({ ratio: 0.9 });
  // The short address that older links use is the first step.
  await page.goto('/#tour');
  await expect(page.locator('#tour-title')).toHaveText('Draw a line');
});

test('step 1: the line is the one in the formula, and it separates the points', async ({ page }) => {
  await openAt(page, 1);
  await expect.poll(() => figure(page, 0), { timeout: 40_000 }).toBeGreaterThan(98);
  await page.locator('#tour-run').click();
  await expect(page.locator('#tour-run')).toHaveText('Resume');
  await page.waitForTimeout(400);
  const { shown, real } = await page.evaluate(() => {
    const [W, b] = (window as unknown as Win).raster.store.net.getWeights();
    return { shown: document.querySelector('.tour-now')!.textContent!, real: [W[2] - W[0], W[3] - W[1], b[1] - b[0]] };
  });
  const numbers = shown.replace(/−\s*/g, '-').replace(/x\d/g, '').match(/-?\d+\.\d\d/g)!.map(Number);
  numbers.forEach((v, i) => expect(v).toBeCloseTo(real[i], 1));
  // The count of the panel is the lab's own measurement.
  await expect.poll(async () => Math.abs((await figure(page, 0)) - 100 * (await page.evaluate(() => (window as unknown as Win).raster.store.evals.at(-1)!.acc)))).toBeLessThan(0.06);
  const seed = await page.evaluate(() => (window as unknown as Win).raster.store.seed);
  await page.locator('#try-again').click();
  await expect.poll(() => page.evaluate(() => (window as unknown as Win).raster.store.seed)).not.toBe(seed);
  await expect(page.locator('#tour-run')).toHaveText('Pause');
});

test('step 2: no line gets XOR, the best one included', async ({ page }) => {
  await openAt(page, 2);
  await expect.poll(() => figure(page, 1)).toBeGreaterThan(65);
  const best = await figure(page, 1);
  expect(best).toBeLessThan(78);
  for (let k = 0; k < 12; k++) {
    expect(await figure(page, 0)).toBeLessThanOrEqual(best);
    await page.waitForTimeout(250);
  }
  await page.locator('#tour-run').click();
  const plane = page.locator('.bd-plane').first();
  await page.waitForTimeout(600);
  const without = await plane.screenshot();
  await page.locator('#try-best').click();
  await expect(page.locator('#try-best')).toHaveAttribute('aria-pressed', 'true');
  await expect(say(page)).toContainText('Dashed: the best line');
  await page.waitForTimeout(300);
  expect((await plane.screenshot()).equals(without)).toBe(false);
  await page.locator('#try-best').click();
  await expect(say(page)).toHaveText('');
});

test('step 3: the bend solves XOR, and without it two layers are one line', async ({ page }) => {
  await openAt(page, 3);
  await expect(page.locator('#tour-readings')).toContainText('32');
  await expect.poll(() => figure(page, 0), { timeout: 60_000 }).toBeGreaterThan(95);
  await page.getByRole('button', { name: 'Take out the bend' }).click();
  await expect(say(page)).toContainText('nothing but a straight line', { timeout: 30_000 });
  expect(await figure(page, 0)).toBeLessThan(78);
  await expect(page.locator('#tour-readings')).toContainText('32');
  await page.getByRole('button', { name: 'Put the bend back' }).click();
  await expect.poll(() => figure(page, 0), { timeout: 60_000 }).toBeGreaterThan(95);
});

test('step 4: the slope leads back down, a long step overshoots, and all slopes check out', async ({ page }) => {
  await openAt(page, 4);
  const weight = page.locator('.valley-kpis .kpi b').first();
  await expect(weight).toHaveText('0.000', { timeout: 60_000 });
  await expect(page.locator('#try-walk')).toBeEnabled();
  const [wiped, trained] = await figures(page);
  expect(wiped).toBeGreaterThan(trained + 0.05);

  await page.locator('#try-walk').click();
  await expect(say(page)).toContainText('At the floor after', { timeout: 30_000 });
  expect(await figure(page, 0)).toBeLessThan(trained + 0.25 * (wiped - trained));

  await page.locator('#try-leap').click();
  await expect(say(page)).toContainText('past the floor and up the other side', { timeout: 30_000 });

  await expect(page.locator('#draw')).toBeVisible();
  await page.locator('#try-check').click();
  await expect(say(page)).toContainText(/all 32 slopes agree with backpropagation to [4-9] decimal places/, { timeout: 30_000 });
  await expect(page.locator('.valley-check')).toBeVisible();
  await expect(page.locator('#draw')).toBeHidden();
  await page.locator('#try-check').click();
  await expect(page.locator('#draw')).toBeVisible();
  // Walking again starts from the same place, not from the far wall.
  await page.locator('#try-walk').click();
  await expect(say(page)).toContainText('At the floor after', { timeout: 30_000 });
});

test('step 4: the weight that is wiped is the one that matters most to the trained network', async ({ page }) => {
  // Opened by its address, the step trains its network while the curve is on stage already. Each visit starts from other weights.
  for (let visit = 0; visit < 3; visit++) {
    await openAt(page, 4);
    await expect(page.locator('.valley-kpis .kpi b').first()).toHaveText('0.000', { timeout: 60_000 });
    await expect(page.locator('#try-walk')).toBeEnabled();
    const [wiped, trained] = await figures(page);
    expect(wiped - trained, 'the damage shows').toBeGreaterThan(0.2);
    // Put it back, and see what each of the first layer's weights is worth on all 300 examples.
    await page.locator('#valley-back').evaluate((b: HTMLElement) => b.click());
    await expect(page.locator('#valley-wipe')).toBeEnabled(); // only once the weight has arrived
    const most = await page.evaluate(() => {
      const { net, data } = (window as unknown as Win).raster.store;
      const { trainX: x, trainY: y } = data!;
      const loss = () => y.reduce((sum, c, i) => sum - Math.log(net.forward(x.subarray(2 * i, 2 * i + 2))[c]), 0) / y.length;
      const W = net.blocks[0].W;
      const without = Array.from(W, (w, i) => {
        W[i] = 0;
        const l = loss();
        W[i] = w;
        return l;
      });
      const i = without.indexOf(Math.max(...without));
      return `Dense 1, unit ${Math.floor(i / 2) + 1}, from ${['x₁', 'x₂'][i % 2]}`;
    });
    await expect(page.locator('#valley-name')).toHaveText(most);
    await page.goto('about:blank');
  }
});

test('step 5: 60 examples are learnt by heart; ten times as many close the gap', async ({ page }) => {
  await openAt(page, 5);
  await expect(page.locator('#tour-readings')).toContainText('of its 60 examples right');
  await atRest(page);
  const [own, fresh] = await figures(page);
  expect(own - fresh).toBeGreaterThan(9);
  await page.locator('#try-new').click();
  await expect(page.locator('#try-new')).toHaveAttribute('aria-pressed', 'true');
  await page.locator('#try-more').click();
  await expect(page.locator('#tour-readings')).toContainText('of its 600 examples right');
  await expect(say(page)).toContainText('The gap closes', { timeout: 60_000 });
  await atRest(page);
  const [own2, fresh2] = await figures(page);
  expect(Math.abs(own2 - fresh2)).toBeLessThan(5);
  expect(fresh2).toBeGreaterThan(fresh);
  await expect(page.locator('#try-more')).toHaveText('Back to 60 examples');
});

test('step 6: it reads the digit it draws itself, and yours', async ({ page }) => {
  await openAt(page, 6);
  // Before there is a drawing, it reads a test digit.
  await expect(page.locator('#tour-readings')).toContainText('in this test digit', { timeout: 60_000 });
  expect(await figure(page, 0)).toBe(7);
  for (const d of [3, 5]) {
    await page.locator('#try-sketch').click();
    await expect.poll(() => figure(page, 0)).toBe(d);
    await expect(page.locator('#try-sketch')).toBeEnabled();
    await expect.poll(() => figure(page, 1)).toBeGreaterThan(90);
  }
  await page.locator('#try-clear').click();
  await expect(page.locator('#tour-readings')).toContainText('nothing drawn yet');
  // A one, by hand: it takes the pad over from the page.
  const r = (await page.locator('.pad').boundingBox())!;
  await page.mouse.move(r.x + 0.52 * r.width, r.y + 0.2 * r.height);
  await page.mouse.down();
  await page.mouse.move(r.x + 0.48 * r.width, r.y + 0.8 * r.height, { steps: 12 });
  await page.mouse.up();
  await expect.poll(() => figure(page, 0)).toBe(1);
  await expect(page.locator('#tour-readings')).toContainText('in your drawing');
});

test('step 6 shows the network its text tells of, not a good one of the reader’s', async ({ page }) => {
  await page.goto('/#lab');
  await expect(page.locator('#fact-data')).toContainText('20,000 train');
  await page.getByRole('button', { name: 'MLP', exact: true }).click();
  await page.locator('#epoch').click();
  await expect.poll(() => page.evaluate(() => (window as unknown as Win).raster.store.evals.at(-1)?.acc ?? 0), { timeout: 60_000 }).toBeGreaterThan(0.9);
  const kinds = () => page.evaluate(() => (window as unknown as Win).raster.store.spec.map((l) => l.kind).join());
  await expect(page.locator('#play')).toBeEnabled();
  await page.evaluate(() => void (location.hash = '#tour-6'));
  await expect.poll(kinds, { timeout: 30_000 }).toBe('conv,conv,dense');
  await page.keyboard.press('Escape');
  await expect.poll(kinds).toBe('dense');
});

test('a trained network that arrives late does not barge into the step the reader has gone back to', async ({ page }) => {
  // Its file is held back, as on a slow connection.
  let release = () => {};
  const held = new Promise<void>((go) => (release = go));
  await page.route('**/models/mnist-cnn.json', async (route) => {
    await held;
    await route.continue();
  });
  const dataset = () => page.evaluate(() => (window as unknown as Win).raster.store.dataset);
  const title = page.locator('#tour-title');
  await openAt(page, 5);
  await expect.poll(dataset).toBe('circle');
  for (const [key, t] of [['ArrowRight', 'Look for strokes'], ['ArrowLeft', 'Don’t memorise'], ['ArrowRight', 'Look for strokes'], ['ArrowLeft', 'Don’t memorise']]) {
    await page.keyboard.press(key);
    await expect(title).toHaveText(t);
  }
  const came = page.waitForResponse(/mnist-cnn\.json$/);
  release();
  await (await came).finished();
  await page.waitForTimeout(800);
  expect(await dataset()).toBe('circle');
  await expect(page.locator('.bd-plane').first()).toBeVisible();
  // Asked for again, it comes.
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('#tour-readings')).toContainText('in this test digit', { timeout: 60_000 });
  expect(await figure(page, 0)).toBe(7);
});

test('the last page leads into the lab’s sections, and the scene stays there', async ({ page }) => {
  await openAt(page, 6);
  await expect(page.locator('#tour-readings')).toContainText('in this test digit', { timeout: 60_000 });
  await page.locator('#tour-next').click();
  await expect(page.getByRole('navigation', { name: 'Sections of the lab' }).getByRole('listitem')).toHaveCount(11);
  await expect(page.locator('.tour-text')).toContainText(/about [89]\d0|about 1,\d{3}/);
  await page.getByRole('link', { name: /Units/ }).click();
  await expect(page.locator('#tour-panel')).toHaveCount(0);
  await expect.poll(() => page.evaluate(() => Math.abs(document.querySelector('#units')!.getBoundingClientRect().top - parseFloat(getComputedStyle(document.querySelector('#units')!).scrollMarginTop))), { timeout: 15_000 }).toBeLessThan(12);
  await expect(page.locator('#model-provenance')).toContainText('MNIST small CNN, pretrained');
});

test('the reader’s own work comes back after the tour', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('#fact-data')).toContainText('20,000 train');
  await page.locator('.dsp-item[data-id="moons"]').click();
  await expect(page.locator('#fact-data')).toContainText('Moons');
  await page.locator('#play').click();
  await expect.poll(() => page.evaluate(() => (window as unknown as Win).raster.store.status?.seen ?? 0)).toBeGreaterThan(3000);
  await page.locator('#play').click();
  await expect.poll(() => page.evaluate(() => (window as unknown as Win).raster.store.running)).toBe(false);
  await page.waitForTimeout(400);
  const state = () =>
    page.evaluate(() => {
      const s = (window as unknown as Win).raster.store;
      return { dataset: s.dataset, spec: JSON.stringify(s.spec), weights: s.net.getWeights().map((w) => Array.from(w)) };
    });
  const before = await state();
  const said = await page.locator('#model-provenance').textContent();
  await page.getByRole('link', { name: 'Take the tour' }).click();
  await expect.poll(() => figure(page, 1)).toBeGreaterThan(100);
  await page.keyboard.press('Escape');
  await expect.poll(async () => (await state()).dataset).toBe('moons');
  expect(await state()).toEqual(before);
  await expect(page.locator('#model-provenance')).toHaveText(`As it was before the tour. ${said}`);
  await expect(page.locator('#model-eval')).toContainText('before further training');
});

test('the code shown is the page’s own, with its line numbers', async ({ page }) => {
  await openAt(page, 4);
  await page.locator('#tour-code-open').click();
  const excerpts = page.locator('.tour-excerpt');
  await expect(excerpts).toHaveCount(2);
  for (const e of await excerpts.all()) {
    const link = e.locator('a');
    const file = (await link.textContent())!;
    const [, from, to] = /#L(\d+)-L(\d+)$/.exec((await link.getAttribute('href'))!)!.map(Number);
    const lines = readFileSync(file, 'utf8').split('\n').slice(from - 1, to);
    const shown = (await e.locator('pre span').allTextContents()).map((l) => l.trimEnd());
    const indent = lines[0].length - lines[0].trimStart().length;
    expect(shown).toEqual(lines.map((l) => l.slice(indent)));
  }
  // Escape closes the code first, and the tour only after it.
  await page.keyboard.press('Escape');
  await expect(page.locator('#tour-code')).toBeHidden();
  await expect(page.locator('#tour-panel')).toBeVisible();
});

for (const [w, h] of [[1280, 720], [1440, 900], [1920, 1080]] as const) {
  test(`every step fits a ${w} × ${h} screen without scrolling`, async ({ page }) => {
    await page.setViewportSize({ width: w, height: h });
    await openAt(page, 1);
    for (let step = 1; step <= 7; step++) {
      if (step > 1) await page.keyboard.press('ArrowRight');
      await page.waitForTimeout(step === 4 ? 2500 : 900);
      expect(await overflow(page), `step ${step}`).toBeLessThanOrEqual(1);
    }
  });
}

test('on a slow machine the steps still fit, and the border still bends', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await openAt(page, 3);
  const cdp = await page.context().newCDPSession(page);
  // The network is asked about fewer points of the plane now…
  const plane = page.locator('#boundary .bd-2d canvas.bd-plane');
  // However fast the machine under the test is: slower and slower until that happens.
  let rate = 6;
  await expect
    .poll(async () => {
      if (rate < 200) await cdp.send('Emulation.setCPUThrottlingRate', { rate: (rate *= 1.6) });
      // Only a network in training has to make do with that few.
      if ((await page.locator('#tour-run').textContent()) !== 'Pause') await page.locator('#tour-run').click();
      return Number(await plane.getAttribute('data-res'));
    }, { timeout: 60_000, intervals: [2500] })
    .toBeLessThan(32);
  // …which the lab says in a line under the plot. The tour has no room for that line.
  expect(await overflow(page)).toBeLessThanOrEqual(1);
  // The picture is refined between the points, or the border would break at every one of them.
  expect(Number(await plane.getAttribute('data-cells'))).toBeGreaterThanOrEqual(100);
});

test('on a phone the steps stack, with the way on always in reach', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await openAt(page, 1);
  for (let step = 1; step <= 7; step++) {
    if (step > 1) await page.locator('#tour-next').click();
    await page.waitForTimeout(700);
    const m = await page.evaluate(() => {
      const next = document.querySelector('#tour-next')!.getBoundingClientRect();
      return { wide: document.documentElement.scrollWidth - innerWidth, next: next.bottom <= innerHeight && next.right <= innerWidth, top: scrollY };
    });
    expect(m, `step ${step}`).toEqual({ wide: 0, next: true, top: 0 });
  }
});

test('on a phone the picture a button changes is in view when it is pressed', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  for (const [step, button, picture] of [
    [3, '#try-flat', '#boundary canvas.bd-plane'],
    [4, '#try-walk', '#backprop .valley'],
    [5, '#try-new', '#boundary canvas.bd-plane'],
    [6, '#try-sketch', '#draw'],
  ] as const) {
    await page.goto('about:blank');
    await openAt(page, step);
    await expect(page.locator(button)).toBeEnabled({ timeout: 20_000 });
    await page.locator(button).click();
    const seen = await page.locator(picture).evaluate((el) => {
      const r = el.getBoundingClientRect();
      return Math.min(r.bottom, innerHeight) - Math.max(r.top, 0);
    });
    expect(seen, `step ${step}`).toBeGreaterThan(200);
  }
});

test('every step fits the windows that laptops leave a page', async ({ page }) => {
  await openAt(page, 4); // the longest text
  for (const [width, height] of [[1280, 720], [1366, 761], [1440, 800], [1536, 864], [1440, 900], [1536, 900]]) {
    await page.setViewportSize({ width, height });
    expect(await page.locator('.tour-text').evaluate((el) => el.scrollHeight - el.clientHeight), `${width} × ${height}`).toBeLessThanOrEqual(1);
  }
});
