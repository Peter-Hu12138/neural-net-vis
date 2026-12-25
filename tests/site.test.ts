import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { REPO, SITE } from '../src/site';

/** What a link to the page shows elsewhere: the head's tags and the picture they name. */
describe('link previews', () => {
  const html = readFileSync('index.html', 'utf8');
  const meta = (name: string) => new RegExp(`<meta (?:property|name)="${name}" content="([^"]*)"`).exec(html)?.[1];

  it('name full addresses, as other sites need them', () => {
    for (const url of [SITE, REPO]) expect(url).toMatch(/^https:\/\/[^\s]+[^/\s]$/);
    expect(meta('og:url')).toBe('%SITE%/');
    expect(meta('og:image')).toBe('%SITE%/card.png');
  });

  it('show a picture of the size they announce, small enough for every service', () => {
    const png = readFileSync('public/card.png');
    expect(png.subarray(1, 4).toString()).toBe('PNG');
    expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([1200, 630]);
    expect([meta('og:image:width'), meta('og:image:height')]).toEqual(['1200', '630']);
    expect(png.length).toBeLessThan(1_000_000);
    expect(meta('og:image:alt')).toBeTruthy();
  });

  it('keep to the lengths that are shown in full', () => {
    expect(/<title>([^<]*)</.exec(html)![1].length).toBeLessThanOrEqual(60);
    expect(meta('og:description')!.length).toBeLessThanOrEqual(160);
  });
});
