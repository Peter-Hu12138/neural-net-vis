import { Studio, type FromPoster, type Lesson, type Picture, type ToPoster } from './learner';

/**
 * Has the poster's network learn in a worker of its own, so that the page answers while it does. If
 * the worker cannot start, the same lessons run on the page in short turns.
 */
export class PosterClient {
  private worker: Worker | null = null;
  private local: Studio | null = null;
  private ready = false;
  private queue: ToPoster[] = [];
  private id = 0;

  constructor(private onPicture: (p: Picture) => void) {
    try {
      this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
      this.worker.onmessage = (e: MessageEvent<FromPoster>) => {
        const m = e.data;
        if (m.type === 'ready') {
          this.ready = true;
          for (const q of this.queue) this.worker!.postMessage(q);
          this.queue = [];
        } else this.receive(m.id, m.picture);
      };
      this.worker.onerror = () => this.fallback();
      setTimeout(() => this.fallback(), 4000);
    } catch {
      this.fallback();
    }
  }

  learn(lesson: Lesson): void {
    this.post({ type: 'learn', id: ++this.id, lesson });
  }

  post(m: ToPoster): void {
    if (!this.ready) this.queue.push(m);
    else if (this.worker) this.worker.postMessage(m);
    else this.local!.handle(m);
  }

  /** Pictures of an earlier lesson may still be on their way: they are not shown. */
  private receive(id: number, picture: Picture): void {
    if (id !== this.id) return;
    this.onPicture(picture);
    this.post({ type: 'drawn' });
  }

  private fallback(): void {
    if (this.ready) return;
    this.ready = true;
    this.worker?.terminate();
    this.worker = null;
    this.local = new Studio((id, p) => this.receive(id, p), (turn, wait) => void setTimeout(() => requestAnimationFrame(turn), wait), 5);
    for (const q of this.queue) this.local.handle(q);
    this.queue = [];
  }
}
