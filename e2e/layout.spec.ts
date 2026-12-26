import { expect, test, type Page } from '@playwright/test';

/** The first five sections as laid out: where each lies, and how much of it is filled. */
const sections = (page: Page) =>
  page.evaluate(() => {
    const at = (id: string) => {
      const s = document.getElementById(id)!;
      const r = s.getBoundingClientRect();
      const bottom = Math.max(...[...s.children].map((c) => c.getBoundingClientRect().bottom));
      return { id, left: r.left, right: r.right, top: r.top + scrollY, bottom: r.bottom + scrollY, filled: r.width * (bottom - r.top) };
    };
    const list = ['architecture', 'network', 'draw', 'weights', 'training'].map(at);
    const area = document.querySelector('.grid')!.clientWidth * (at('backprop').top - list[0].top);
    return { list, empty: 1 - list.reduce((a, s) => a + s.filled, 0) / area };
  });

for (const width of [1000, 1280, 1440, 1920]) {
  test(`at ${width} px the first five sections fill the page, in order and without overlap`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 });
    await page.goto('/');
    for (const data of ['MNIST', 'CIFAR-10', 'Spiral']) {
      if (data !== 'MNIST') await page.locator('#datasets').getByRole('button', { name: data }).click();
      await expect(page.locator('#fact-data')).toContainText(new RegExp(`${data}.*train`));
      await page.locator('#training').scrollIntoViewIfNeeded();
      // A hole the size of a section made this 0.41 once, at 1280 px.
      await expect.poll(async () => (await sections(page)).empty, { message: `empty share with ${data}` }).toBeLessThan(0.3);
      const { list } = await sections(page);
      for (const [i, a] of list.entries()) {
        for (const b of list.slice(i + 1)) {
          const apart = a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top;
          expect(apart, `${a.id} and ${b.id} with ${data}`).toBe(true);
          expect(b.top, `${b.id} is not above ${a.id} with ${data}`).toBeGreaterThanOrEqual(a.top - 1);
        }
      }
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
    }
  });
}

test('on a small laptop the control bar is one line, whatever the numbers, and the pad is beside the network', async ({ page }) => {
  // 1280 px, less a scrollbar of 15 px.
  await page.setViewportSize({ width: 1265, height: 700 });
  await page.goto('/');
  await expect(page.locator('#fact-data')).toContainText('train');
  const height = () => page.locator('#bar').evaluate((b) => (b as HTMLElement).offsetHeight);
  expect(await height()).toBeLessThan(90);
  await page.evaluate(() => {
    const long = ['123.45', '123,456', '12,345', '100.0%'];
    document.querySelectorAll('#bar .stat b').forEach((b, i) => (b.textContent = long[i]));
  });
  expect(await height()).toBeLessThan(90);
  const net = (await page.locator('#network').boundingBox())!;
  const pad = (await page.locator('.pad').boundingBox())!;
  expect(pad.x).toBeGreaterThan(net.x + net.width);
  expect(pad.y).toBeLessThan(net.y + 100);
});

for (const width of [1265, 1440]) {
  test(`in the narrow column at ${width} px, both photos keep their shape and stay apart`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/');
    await page.locator('#datasets').getByRole('button', { name: 'CIFAR-10' }).click();
    await expect(page.locator('#drawpad .dp-photo-caption')).toContainText('Test image #0');
    await page.locator('#draw').scrollIntoViewIfNeeded();
    const [original, input, section] = await Promise.all(['.dp-orig', '.dp-input', '#draw'].map(async (s) => (await page.locator(s).boundingBox())!));
    expect(original.x + original.width).toBeLessThan(input.x);
    expect(input.x + input.width).toBeLessThanOrEqual(section.x + section.width + 1);
    for (const c of [original, input]) expect(Math.abs(c.width - c.height)).toBeLessThan(1.5);
    expect(Math.abs(original.width - input.width)).toBeLessThan(1.5);
  });
}

for (const [width, height] of [[390, 844], [768, 1024], [1024, 768], [1265, 720], [1536, 864]]) {
  test(`nothing jumps while the page loads (${width} × ${height})`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    // Slow enough for every state on the way to be on screen for a while.
    await page.route(/\/data\//, async (route) => {
      await new Promise((r) => setTimeout(r, 250));
      await route.continue();
    });
    await page.addInitScript(() => {
      const w = window as unknown as { shifts: { by: number; what: string }[] };
      w.shifts = [];
      new PerformanceObserver((list) => {
        for (const e of list.getEntries() as (PerformanceEntry & { value: number; sources: { node: Node | null }[] })[]) {
          const names = e.sources.map((s) => (s.node instanceof Element ? s.node.id || s.node.className || s.node.nodeName : '?'));
          w.shifts.push({ by: e.value, what: names.join(', ') });
        }
      }).observe({ type: 'layout-shift', buffered: true });
    });
    await page.goto('/');
    await expect(page.locator('#fact-data')).toContainText('train');
    await expect(page.locator('#guess')).toBeVisible();
    await expect.poll(async () => Number(await page.locator('#poster-raster').getAttribute('data-seen')), { timeout: 60_000 }).toBeGreaterThan(1000);
    const shifts = await page.evaluate(() => (window as unknown as { shifts: { by: number; what: string }[] }).shifts);
    // The sum over the whole start; 0.1 for any five seconds counts as good (web.dev/articles/cls).
    expect(shifts.reduce((a, s) => a + s.by, 0), JSON.stringify(shifts)).toBeLessThan(0.05);
  });
}
