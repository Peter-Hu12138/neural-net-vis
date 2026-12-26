/**
 * A halftone, as in offset printing: shades made of dots of one ink, on a screen turned by 45°. The
 * share of its cell that a dot covers is the shade.
 */

/** Radius of the disc that covers the share `p` of a cell; once the discs touch, on towards the cell's corners. */
export function dotRadius(p: number, cell: number): number {
  const side = cell / Math.SQRT2; // the screen's cells are squares standing on their tips
  const touch = Math.PI / 4;
  if (p <= touch) return side * Math.sqrt(p / Math.PI);
  return side / 2 + (cell / 2 + 0.5 - side / 2) * ((p - touch) / (1 - touch));
}

/** Centres of the dots on a w × h sheet, as x, y pairs, without those that `hidden` names. */
export function screen(w: number, h: number, cell: number, hidden: (x: number, y: number) => boolean = () => false): Float32Array {
  const at: number[] = [];
  for (let r = 0, y = 0; y < h + cell / 2; r++, y = (r * cell) / 2) {
    for (let x = r % 2 ? cell / 2 : 0; x < w + cell / 2; x += cell) if (!hidden(x, y)) at.push(x, y);
  }
  return Float32Array.from(at);
}
