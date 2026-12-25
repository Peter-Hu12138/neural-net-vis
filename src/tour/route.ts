import type { Lab } from './steps';

/**
 * The tour's addresses: #tour is its cover, #tour-3 its third step. The tour itself is loaded on
 * the way in. Everything works without the address too: a page inside a frame may not change it.
 */

const ADDRESS = /^#tour(?:-([1-7]))?$/;
export const stepIn = (hash: string): number | null => {
  const m = ADDRESS.exec(hash);
  return m ? Number(m[1] ?? 0) : null;
};
export const hashOf = (step: number): string => (step ? `#tour-${step}` : '#tour');

let lab: Lab;
let tour: Promise<import('./tour').Tour> | null = null;

/** Opens the tour at a step. Resolves to false if it could not be loaded. */
export async function openTour(step = 0): Promise<boolean> {
  try {
    const t = await (tour ??= import('./tour').then((m) => m.createTour(lab)));
    await t.show(step);
    return true;
  } catch (e) {
    console.error(e);
    tour = null; // offline for a moment? The next click tries again.
    document.documentElement.classList.remove('is-touring');
    return false;
  }
}

export function routeTour(l: Lab): void {
  lab = l;
  const follow = async () => {
    const step = stepIn(location.hash);
    if (step !== null) await openTour(step);
    else if (tour) (await tour).leave({ silent: true });
  };
  window.addEventListener('hashchange', () => void follow());
  if (stepIn(location.hash) !== null) void follow();
}
