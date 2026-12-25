import { defineConfig } from 'vitest/config';
import { AUTHOR, SITE } from './src/site';

/** Fills in the page's address, and its author if one is named, in the head of index.html. */
const head = {
  name: 'site-head',
  transformIndexHtml: (html: string) => ({
    html: html.replaceAll('%SITE%', SITE),
    tags: AUTHOR ? [{ tag: 'meta', attrs: { name: 'author', content: AUTHOR }, injectTo: 'head' as const }] : [],
  }),
};

export default defineConfig({
  // Relative asset URLs so the build works from any sub-path (GitHub Pages, file servers).
  base: './',
  plugins: [head],
  worker: { format: 'es' },
  build: { target: 'es2022' },
  // Unit tests only; the Playwright browser suite lives in e2e/.
  test: { include: ['tests/**/*.test.ts'] },
});
