/// <reference lib="webworker" />
import { Studio, type FromPoster, type ToPoster } from './learner';

const scope = self as unknown as DedicatedWorkerGlobalScope;
const studio = new Studio(
  (id, picture) => scope.postMessage({ type: 'picture', id, picture } satisfies FromPoster),
  (turn, wait) => setTimeout(turn, wait),
  20,
);
scope.onmessage = (e: MessageEvent<ToPoster>) => studio.handle(e.data);
scope.postMessage({ type: 'ready' } satisfies FromPoster);
