import { Studio, type Drawing, type FromLogo, type Lesson, type ToLogo } from './learner';

/**
 * Has the logo's network learn in a worker of its own, so that the page answers while it does. If
 * the worker cannot start, the same lessons run on the page in short turns.
 */
export class LogoClient {
  private worker: Worker | null = null;
  private local: Studio | null = null;
  private ready = false;
  private queue: ToLogo[] = [];
  private id = 0;

  constructor(private onDrawing: (d: Drawing) => void) {
    try {
      this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
      this.worker.onmessage = (e: MessageEvent<FromLogo>) => {
        const m = e.data;
        if (m.type === 'ready') {
          this.ready = true;
          for (const q of this.queue) this.worker!.postMessage(q);
          this.queue = [];
        } else this.receive(m.id, m.drawing);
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

  dots(dots: Float32Array): void {
    this.post({ type: 'dots', dots });
  }

  /** Learning rests while nobody can see it. */
  awake(on: boolean): void {
    this.post({ type: 'awake', on });
  }

  /** Drawings of an earlier lesson may still be on their way: they are not shown. */
  private receive(id: number, drawing: Drawing): void {
    if (id === this.id) this.onDrawing(drawing);
  }

  private fallback(): void {
    if (this.ready) return;
    this.ready = true;
    this.worker?.terminate();
    this.worker = null;
    this.local = new Studio((id, d) => this.receive(id, d), (turn) => void requestAnimationFrame(turn), 5);
    for (const q of this.queue) this.local.handle(q);
    this.queue = [];
  }

  private post(m: ToLogo): void {
    if (!this.ready) this.queue.push(m);
    else if (this.worker) this.worker.postMessage(m);
    else this.local!.handle(m);
  }
}
