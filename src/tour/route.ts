import type { Lab } from './steps';

/**
 * The page's addresses. #tour-3 is the third step of the tour (#tour alone is the first), #lab the
 * lab without the poster above it, and #draw the drawing pad with a network that reads digits. The
 * tour itself is loaded on the way in. Everything works without the address too: a page inside a
 * frame may not change it.
 */

const ADDRESS = /^#tour(?:-([1-7]))?$/;
export const stepIn = (hash: string): number | null => {
  const m = ADDRESS.exec(hash);
  return m ? Number(m[1] ?? 1) : null;
};
export const hashOf = (step: number): string => `#tour-${step}`;

let lab: Lab;
let tour: Promise<import('./tour').Tour> | null = null;

/** Opens the tour at a step. Resolves to false if it could not be loaded. */
export async function openTour(step = 1): Promise<boolean> {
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

export function followAddress(l: Lab, openPad: () => void, openLab: () => void): void {
  lab = l;
  const follow = async (opening = false) => {
    const step = stepIn(location.hash);
    if (step !== null) return void (await openTour(step));
    if (tour) (await tour).leave({ silent: true });
    if (location.hash === '#lab') return openLab();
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
