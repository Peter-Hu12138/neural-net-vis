import { Network, argmax } from '../nn/network';
import { Optimizer } from '../nn/optim';
import { Rng } from '../nn/rng';
import type { Hyper } from '../nn/types';
import {
  CUSTOM_REPEAT,
  EVALS_PER_EPOCH,
  POINTS_PER_EPOCH,
  type CustomSample,
  type DataPayload,
  type EvalPoint,
  type FromTrainer,
  type ToTrainer,
  type TrainPoint,
} from './protocol';

/**
 * After an evaluation, training goes on for at least this many times as long as it took, so that
 * measuring takes a quarter of the time at most. On 1,000 images, going through 2,000 test images
 * five times per epoch would take most of it.
 */
const REST = 3;
/** …but never for longer than this, should the computer have slept through an evaluation. */
const MAX_REST_MS = 60_000;

interface EvalJob {
  /** When the run it belongs to started it; null outside a run (new weights or data). */
  at: number | null;
  i: number;
  loss: number;
  correct: number;
  confusion: number[];
  epoch: number;
  step: number;
  weightsId: number;
  dataRev: number;
}

/**
 * Owns the training copy of the network. Runs in a Web Worker normally; the same class runs
 * on the main thread (with shorter time slices) when workers are unavailable.
 */
export class Trainer {
  private data: DataPayload | null = null;
  private net: Network | null = null;
  private opt: Optimizer | null = null;
  private hyper: Hyper = { lr: 0.001, batchSize: 32, optimizer: 'adam' };
  private version = 0;
  private custom: CustomSample[] = [];
  private rng = new Rng(12345);
  private order = new Int32Array(0);
  private cursor = 0;
  private epoch = 0;
  private step = 0;
  private seen = 0;
  private running = false;
  private stopAtEpochEnd = false;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private x = new Float32Array(0);
  private frozen: boolean[] = [];
  /** Bumped on every change to the weights: a training step, a new model, weights from the page. */
  private weightsId = 0;
  /** weightsId of the last finished evaluation on the current data (−1: none yet). */
  private evaluatedId = -1;
  /** The page's number for the current data (see the 'data' message). */
  private dataRev = 0;

  private winLoss = 0;
  private winAcc = 0;
  private winN = 0;
  private nextPointStep = 0;
  private nextEvalEpoch = 0;
  private lastPointAt = -Infinity;
  private nextEvalAt = -Infinity;
  private evalJob: EvalJob | null = null;
  private points: TrainPoint[] = [];
  private evals: EvalPoint[] = [];

  private lastStatus = 0;
  private lastWeights = 0;
  /** The last change by hand these weights include (see the protocol's 'weights'). */
  private manual = 0;
  private rate = 0;
  /** Speed cap (samples per second) and the samples it currently allows (a token bucket). */
  private maxRate: number | null = null;
  private allowance = 0;
  private lastTick = 0;
  private capSeen = 0;
  private capFrom = 0;

  /**
   * `pace` sets wall-clock floors between recorded curve points and between test-set evaluations.
   * Tiny datasets (a few hundred points) finish an epoch in milliseconds; without the floors the
   * curves would get thousands of points per second. Tests use the default 0 for exact counts,
   * which switches off REST too.
   */
  constructor(
    private emit: (msg: FromTrainer, transfer?: Transferable[]) => void,
    private sliceMs = 40,
    private pace: { pointMs: number; evalMs: number } = { pointMs: 0, evalMs: 0 },
  ) {}

  handle(msg: ToTrainer): void {
    switch (msg.type) {
      case 'data': {
        if (!msg.data) {
          // Other data is on its way: drop this one and anything still being measured on it.
          this.data = null;
          this.evalJob = null;
          this.running = this.stopAtEpochEnd = false;
          break;
        }
        // The same network carries on with new data (new points for the same task): the curve
        // point so far was trained on the old data, so it closes here, and the epoch in progress
        // goes on from the same fraction instead of jumping back to its start.
        if (this.winN > 0) this.pushPoint(this.clock());
        const frac = this.order.length ? this.cursor / this.order.length : 0;
        this.data = msg.data;
        this.dataRev = msg.rev ?? 0;
        this.x = new Float32Array(msg.data.inputSize);
        this.rebuildOrder();
        this.cursor = Math.max(0, Math.min(this.order.length - 1, Math.ceil(frac * this.order.length)));
        // Whatever was measured before was measured on other data.
        this.evaluatedId = -1;
        this.startEval();
        this.schedule();
        break;
      }
      case 'model':
        this.version = msg.version;
        this.net = new Network(msg.arch, 0);
        this.net.setWeights(msg.weights);
        this.weightsId++;
        this.evaluatedId = -1;
        this.frozen = msg.frozen.slice();
        this.hyper = msg.hyper;
        this.opt = new Optimizer(this.net, msg.hyper.optimizer, msg.hyper.lr);
        this.running = this.stopAtEpochEnd = false;
        this.epoch = this.step = this.seen = this.cursor = 0;
        this.winLoss = this.winAcc = this.winN = 0;
        this.points = [];
        this.evals = [];
        this.nextPointStep = 0;
        this.nextEvalEpoch = 0;
        this.nextEvalAt = -Infinity;
        this.evalJob = null;
        this.rebuildOrder();
        this.startEval();
        this.sendStatus(true);
        this.schedule();
        break;
      case 'hyper': {
        const changedOpt = msg.hyper.optimizer !== this.hyper.optimizer;
        this.hyper = msg.hyper;
        if (this.net && (changedOpt || !this.opt)) this.opt = new Optimizer(this.net, msg.hyper.optimizer, msg.hyper.lr);
        else if (this.opt) this.opt.lr = msg.hyper.lr;
        break;
      }
      case 'weights':
        this.net?.setWeights(msg.weights);
        this.manual = msg.rev ?? this.manual;
        this.weightsId++;
        this.startEval();
        this.schedule();
        break;
      case 'frozen': {
        const was = this.frozen;
        this.frozen = msg.frozen.slice();
        // A block that starts learning again gets a fresh optimiser state. Its Adam moments are
        // zero (never trained) or describe the weights before the freeze, and Momentum's velocity
        // would keep pushing in the old direction; see Optimizer.step and Optimizer.reset.
        if (this.opt) this.frozen.forEach((f, i) => !f && was[i] && this.opt!.reset(i));
        break;
      }
      case 'speed':
        this.maxRate = msg.samplesPerSec;
        this.allowance = 0;
        this.lastTick = this.capFrom = performance.now();
        this.capSeen = 0;
        this.rate = 0;
        break;
      case 'custom':
        this.custom = msg.samples;
        this.rebuildOrder(true);
        break;
      case 'play':
        this.running = true;
        this.stopAtEpochEnd = false;
        this.allowance = 0;
        this.lastTick = this.capFrom = performance.now();
        this.capSeen = 0;
        this.sendStatus(true);
        this.schedule();
        break;
      case 'pause':
        this.running = false;
        this.stopAtEpochEnd = false;
        this.closeRun();
        this.flush();
        this.schedule();
        break;
      case 'step':
        if (!this.ready()) return;
        this.running = false;
        this.stopAtEpochEnd = false;
        this.trainBatch();
        this.closeRun();
        this.flush();
        this.schedule();
        break;
      case 'epoch':
        this.running = true;
        this.stopAtEpochEnd = true;
        this.sendStatus(true);
        this.schedule();
        break;
    }
  }

  /** Data and network agree on input size and classes (they arrive separately on a dataset switch). */
  private ready(): boolean {
    const d = this.data;
    const net = this.net;
    return !!(d && net && this.opt && net.inputSize === d.inputSize && net.classes === d.classes);
  }

  private get poolSize(): number {
    return (this.data?.trainY.length ?? 0) + this.custom.length * CUSTOM_REPEAT;
  }

  private rebuildOrder(keepCursor = false): void {
    const n = this.poolSize;
    this.order = new Int32Array(n);
    for (let i = 0; i < n; i++) this.order[i] = i;
    this.rng.shuffle(this.order);
    if (!keepCursor || this.cursor >= n) this.cursor = 0;
  }

  private stepsPerEpoch(): number {
    return Math.max(1, Math.ceil(this.poolSize / this.hyper.batchSize));
  }

  /** Writes sample `idx` of the training pool into this.x and returns its label. */
  private load(idx: number): number {
    const d = this.data!;
    const n = d.trainY.length;
    let src: Uint8Array | Float32Array;
    let off: number;
    let y: number;
    if (idx < n || this.custom.length === 0) {
      const i = idx % n;
      src = d.trainX;
      off = i * d.inputSize;
      y = d.trainY[i];
    } else {
      const s = this.custom[(idx - n) % this.custom.length];
      src = s.x;
      off = 0;
      y = s.y;
    }
    const x = this.x;
    const len = d.inputSize;
    const scale = d.scale;
    for (let j = 0; j < len; j++) x[j] = src[off + j] * scale;
    return y;
  }

  /** Wall-clock time for the pace floors (0 when there are none, as in the unit tests). */
  private clock(): number {
    return this.pace.pointMs || this.pace.evalMs ? performance.now() : 0;
  }

  /**
   * Trains one batch. The last batch of an epoch takes only the samples that are left and is
   * averaged over them (the size of stepsPerEpoch's partial batch), so every epoch ends exactly at
   * its boundary and +1 Epoch stops there.
   */
  private trainBatch(): void {
    const net = this.net!;
    const n = Math.min(this.hyper.batchSize, this.order.length - this.cursor);
    if (n <= 0) {
      this.running = false; // nothing to train on
      return;
    }
    // #region tour-train
    net.zeroGrad();
    let loss = 0;
    let correct = 0;
    for (let k = 0; k < n; k++) {
      const y = this.load(this.order[this.cursor++]);
      const p = net.forward(this.x);
      if (argmax(p) === y) correct++;
      loss += net.backward(y, false, this.frozen);
    }
    this.opt!.step(1 / n, this.frozen);
    // #endregion
    this.weightsId++;
    this.step++;
    this.seen += n;
    this.winLoss += loss;
    this.winAcc += correct;
    this.winN += n;
    if (this.cursor >= this.order.length) this.endEpoch();
    const now = this.clock();
    if (this.step >= this.nextPointStep && now - this.lastPointAt >= this.pace.pointMs) this.pushPoint(now);
    if (this.epochFraction() >= this.nextEvalEpoch && !this.evalJob && now >= this.nextEvalAt) this.startEval(now);
  }

  /** Records the training loss and accuracy since the last curve point as a new point. */
  private pushPoint(now: number): void {
    this.lastPointAt = now;
    this.points.push({ epoch: this.epochFraction(), step: this.step, loss: this.winLoss / this.winN, acc: this.winAcc / this.winN });
    this.winLoss = this.winAcc = this.winN = 0;
    this.nextPointStep = this.step + Math.max(1, Math.round(this.stepsPerEpoch() / POINTS_PER_EPOCH));
  }

  /**
   * Training stopped (Pause, Step, the end of +1 Epoch). The pace floors may have held back the
   * last curve point and test evaluation, which would leave the curves, the test accuracy and the
   * confusion matrix describing older weights than every other section. So: record the samples
   * since the last point, and evaluate the weights training stopped at unless that is done or under
   * way. The evaluation runs in later slices (the caller schedules them), so pausing stays instant.
   */
  private closeRun(): void {
    const now = this.clock();
    if (this.winN > 0) this.pushPoint(now);
    const evaluated = this.evalJob ? this.evalJob.weightsId : this.evaluatedId;
    if (evaluated !== this.weightsId) this.startEval(now);
  }

  private endEpoch(): void {
    this.epoch++;
    this.cursor = 0;
    this.rebuildOrder();
    if (this.stopAtEpochEnd) {
      this.running = false;
      this.stopAtEpochEnd = false;
    }
  }

  private epochFraction(): number {
    return this.epoch + this.cursor / Math.max(1, this.order.length);
  }

  /** Starts evaluating the current weights on the test set (replacing any unfinished evaluation). */
  private startEval(at: number | null = null): void {
    if (!this.ready()) return;
    const ef = this.epochFraction();
    const K = this.data!.classes;
    this.evalJob = { at, i: 0, loss: 0, correct: 0, confusion: new Array(K * K).fill(0), epoch: ef, step: this.step, weightsId: this.weightsId, dataRev: this.dataRev };
    this.nextEvalEpoch = (Math.floor(ef * EVALS_PER_EPOCH + 1e-9) + 1) / EVALS_PER_EPOCH;
  }

  /** Evaluates up to `budget` test samples of the pending evaluation. */
  private evalChunk(budget: number): void {
    const job = this.evalJob!;
    const d = this.data!;
    const net = this.net!;
    const n = d.testY.length;
    const end = Math.min(n, job.i + budget);
    for (; job.i < end; job.i++) {
      const off = job.i * d.inputSize;
      for (let j = 0; j < d.inputSize; j++) this.x[j] = d.testX[off + j] * d.scale;
      const y = d.testY[job.i];
      const p = net.forward(this.x);
      const pred = argmax(p);
      job.loss += net.loss(y);
      if (pred === y) job.correct++;
      job.confusion[y * d.classes + pred]++;
    }
    if (job.i >= n) {
      this.evals.push({ epoch: job.epoch, step: job.step, loss: job.loss / n, acc: job.correct / n, confusion: job.confusion, weightsId: job.weightsId, dataRev: job.dataRev });
      this.evaluatedId = job.weightsId;
      this.evalJob = null;
      if (job.at !== null) {
        const end = this.clock();
        this.nextEvalAt = Math.max(job.at + this.pace.evalMs, end + Math.min(MAX_REST_MS, REST * (end - job.at)));
      }
    }
  }

  private schedule(delay = 0): void {
    if (this.timer !== null) return;
    if (!this.ready() || (!this.running && !this.evalJob)) return;
    this.timer = setTimeout(this.loop, delay);
  }

  /** With a speed cap: milliseconds until the cap allows the next batch (0 = now). */
  private capWait(): number {
    if (this.maxRate === null || !this.running || this.evalJob) return 0;
    const need = this.hyper.batchSize - this.allowance;
    return need <= 0 ? 0 : Math.min(100, Math.max(4, Math.ceil((need / this.maxRate) * 1000)));
  }

  private loop = (): void => {
    this.timer = null;
    if (!this.ready()) return;
    const t0 = performance.now();
    const seen0 = this.seen;
    if (this.maxRate !== null) {
      // Refill the bucket; never bank more than a tenth of a second (or one batch) of samples.
      this.allowance = Math.min(this.allowance + ((t0 - this.lastTick) / 1000) * this.maxRate, Math.max(this.hyper.batchSize, this.maxRate / 10));
      this.lastTick = t0;
    }
    while (performance.now() - t0 < this.sliceMs) {
      if (this.evalJob) this.evalChunk(40);
      else if (this.running) {
        if (this.maxRate !== null && this.allowance < this.hyper.batchSize) break;
        const before = this.seen;
        this.trainBatch();
        if (this.maxRate !== null) this.allowance -= this.seen - before;
        if (!this.running) this.closeRun(); // +1 Epoch reached the end of its epoch
      } else break;
    }
    const dt = performance.now() - t0;
    if (this.maxRate !== null) {
      // Capped: measure over wall-clock time, idle waits included.
      this.capSeen += this.seen - seen0;
      const wall = t0 + dt - this.capFrom;
      if (wall >= 500) {
        const r = (this.capSeen * 1000) / wall;
        this.rate = this.rate ? 0.5 * this.rate + 0.5 * r : r;
        this.capSeen = 0;
        this.capFrom = t0 + dt;
      }
    } else if (this.seen > seen0 && dt > 0) {
      const r = ((this.seen - seen0) * 1000) / dt;
      this.rate = this.rate ? 0.8 * this.rate + 0.2 * r : r;
    }
    const now = performance.now();
    if (!this.running && !this.evalJob) {
      this.flush();
      return;
    }
    if (now - this.lastStatus > 120) this.sendStatus(false);
    // Small networks (point datasets) are cheap to copy: send them often so the boundary animates.
    const every = this.net && this.net.paramCount < 20_000 ? 100 : 300;
    if (now - this.lastWeights > every && this.running) this.sendWeights();
    this.schedule(this.capWait());
  };

  private flush(): void {
    this.sendStatus(true);
    this.sendWeights();
  }

  private sendStatus(force: boolean): void {
    const now = performance.now();
    if (!force && now - this.lastStatus < 120) return;
    this.lastStatus = now;
    this.emit({
      type: 'status',
      status: {
        version: this.version,
        running: this.running,
        epoch: this.epoch,
        step: this.step,
        seen: this.seen,
        epochFraction: this.epochFraction(),
        samplesPerSec: this.running ? this.rate : 0,
      },
    });
    if (this.points.length || this.evals.length) {
      this.emit({ type: 'metrics', version: this.version, points: this.points, evals: this.evals });
      this.points = [];
      this.evals = [];
    }
  }

  private sendWeights(): void {
    if (!this.net) return;
    this.lastWeights = performance.now();
    const weights = this.net.getWeights();
    this.emit({ type: 'weights', version: this.version, step: this.step, weightsId: this.weightsId, manual: this.manual, weights }, weights.map((w) => w.buffer));
  }
}
