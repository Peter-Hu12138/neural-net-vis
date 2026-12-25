/// <reference lib="webworker" />
import { Studio, type FromLogo, type ToLogo } from './learner';

const scope = self as unknown as DedicatedWorkerGlobalScope;
const studio = new Studio(
  (id, drawing) => scope.postMessage({ type: 'drawing', id, drawing } satisfies FromLogo),
  (turn) => setTimeout(turn),
  20,
);
scope.onmessage = (e: MessageEvent<ToLogo>) => studio.handle(e.data);
scope.postMessage({ type: 'ready' } satisfies FromLogo);
