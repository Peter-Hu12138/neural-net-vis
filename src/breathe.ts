/** Lets the browser paint and answer before long work goes on. In a tab nobody looks at, timers crawl: no pause there. */
export const breathe = (): Promise<unknown> => {
  if (document.hidden) return Promise.resolve();
  const { scheduler } = globalThis as { scheduler?: { yield?(): Promise<unknown> } };
  return scheduler?.yield?.() ?? new Promise((done) => setTimeout(done));
};
