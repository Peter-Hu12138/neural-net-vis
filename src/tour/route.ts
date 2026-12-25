import type { Lab } from './steps';

/**
 * The page's addresses. #tour is the cover of the tour, #tour-3 its third step, and #draw the
 * drawing pad with a network that reads digits. The tour itself is loaded on the way in. Everything
 * works without the address too: a page inside a frame may not change it.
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

export function followAddress(l: Lab, openPad: () => void): void {
  lab = l;
  const follow = async (opening = false) => {
    const step = stepIn(location.hash);
    if (step !== null) return void (await openTour(step));
    if (tour) (await tour).leave({ silent: true });
    // Back and Forward find the address marked: then the network that is on the page stays.
    if (location.hash !== '#draw' || (!opening && history.state?.pad)) return;
    try {
      history.replaceState({ pad: true }, '');
    } catch {
      // Not in this frame.
    }
    openPad();
  };
  window.addEventListener('hashchange', () => void follow());
  void follow(true);
}
