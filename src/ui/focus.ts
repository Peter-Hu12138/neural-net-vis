const STOPS = 'button, select, input, [tabindex]';

/** Runs `fn`, which rebuilds the controls in `root`, and gives the focus back to the one that had it. */
export function keepFocus(root: HTMLElement, fn: () => void): void {
  const had = document.activeElement;
  const at = had && root.contains(had) ? Array.from(root.querySelectorAll(STOPS)).indexOf(had) : -1;
  fn();
  if (at >= 0 && !had!.isConnected) (root.querySelectorAll(STOPS)[at] as HTMLElement | undefined)?.focus({ preventScroll: true });
}
