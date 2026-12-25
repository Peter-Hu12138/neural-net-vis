import { activate, activateBackward } from './activations';
import { Rng } from './rng';
import { isImage, size, type Act, type Arch, type ConvSpec, type DenseSpec, type LayerSpec, type Shape } from './types';

/**
 * A tiny feed-forward engine: conv blocks (conv → activation → optional 2×2 max-pool)
 * followed by dense blocks, then a 10-way softmax output. One sample at a time, so every
 * intermediate tensor and gradient stays inspectable for the visualizations.
 */

const initStd = (act: Act, fanIn: number, fanOut: number) =>
  act === 'relu' || act === 'leaky' ? Math.sqrt(2 / fanIn) : Math.sqrt(2 / (fanIn + fanOut));

// The three matrix products behind a convolution. Each handles four filters per pass so every
// load from the long operand is reused four times, which roughly doubles throughput in V8.

/** out[f,i] += Σ_r W[f,r]·col[r,i] */
function convForward(W: Float32Array, col: Float32Array, out: Float32Array, F: number, R: number, HW: number): void {
  let f = 0;
  for (; f + 4 <= F; f += 4) {
    const o0 = f * HW, o1 = o0 + HW, o2 = o1 + HW, o3 = o2 + HW;
    for (let r = 0; r < R; r++) {
      const w0 = W[f * R + r], w1 = W[(f + 1) * R + r], w2 = W[(f + 2) * R + r], w3 = W[(f + 3) * R + r];
      const co = r * HW;
      for (let i = 0; i < HW; i++) {
        const v = col[co + i];
        out[o0 + i] += w0 * v;
        out[o1 + i] += w1 * v;
        out[o2 + i] += w2 * v;
        out[o3 + i] += w3 * v;
      }
    }
  }
  for (; f < F; f++) {
    const o = f * HW;
    for (let r = 0; r < R; r++) {
      const w = W[f * R + r];
      const co = r * HW;
      for (let i = 0; i < HW; i++) out[o + i] += w * col[co + i];
    }
  }
}

/** gW[f,r] += Σ_i dZ[f,i]·col[r,i] */
function convWeightGrad(dZ: Float32Array, col: Float32Array, gW: Float32Array, F: number, R: number, HW: number): void {
  let f = 0;
  for (; f + 4 <= F; f += 4) {
    const o0 = f * HW, o1 = o0 + HW, o2 = o1 + HW, o3 = o2 + HW;
    for (let r = 0; r < R; r++) {
      const co = r * HW;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let i = 0; i < HW; i++) {
        const v = col[co + i];
        s0 += dZ[o0 + i] * v;
        s1 += dZ[o1 + i] * v;
        s2 += dZ[o2 + i] * v;
        s3 += dZ[o3 + i] * v;
      }
      gW[f * R + r] += s0;
      gW[(f + 1) * R + r] += s1;
      gW[(f + 2) * R + r] += s2;
      gW[(f + 3) * R + r] += s3;
    }
  }
  for (; f < F; f++) {
    const o = f * HW;
    for (let r = 0; r < R; r++) {
      const co = r * HW;
      let s = 0;
      for (let i = 0; i < HW; i++) s += dZ[o + i] * col[co + i];
      gW[f * R + r] += s;
    }
  }
}

/** dCol[r,i] += Σ_f W[f,r]·dZ[f,i] */
function convColGrad(W: Float32Array, dZ: Float32Array, dCol: Float32Array, F: number, R: number, HW: number): void {
  let f = 0;
  for (; f + 4 <= F; f += 4) {
    const o0 = f * HW, o1 = o0 + HW, o2 = o1 + HW, o3 = o2 + HW;
    for (let r = 0; r < R; r++) {
      const w0 = W[f * R + r], w1 = W[(f + 1) * R + r], w2 = W[(f + 2) * R + r], w3 = W[(f + 3) * R + r];
      const co = r * HW;
      for (let i = 0; i < HW; i++) dCol[co + i] += w0 * dZ[o0 + i] + w1 * dZ[o1 + i] + w2 * dZ[o2 + i] + w3 * dZ[o3 + i];
    }
  }
  for (; f < F; f++) {
    const o = f * HW;
    for (let r = 0; r < R; r++) {
      const w = W[f * R + r];
      const co = r * HW;
      for (let i = 0; i < HW; i++) dCol[co + i] += w * dZ[o + i];
    }
  }
}

export class ConvBlock {
  readonly kind = 'conv' as const;
  readonly k: number;
  readonly pad: number;
  readonly zShape: Shape;
  readonly outShape: Shape;
  W: Float32Array;
  b: Float32Array;
  gW: Float32Array;
  gb: Float32Array;
  x: Float32Array;
  z: Float32Array;
  a: Float32Array;
  out: Float32Array;
  argmax: Int32Array | null;
  dOut: Float32Array;
  dA: Float32Array;
  dZ: Float32Array;
  dX: Float32Array;
  /** Rows of the unrolled patch matrix: in-channels × k × k. */
  readonly R: number;
  private col: Float32Array;
  private dCol: Float32Array;

  constructor(
    readonly spec: ConvSpec,
    readonly inShape: Shape,
    rng: Rng,
  ) {
    const k = (this.k = spec.kernel);
    this.pad = (k - 1) >> 1;
    const F = spec.filters;
    const C = inShape.c;
    this.zShape = { c: F, h: inShape.h, w: inShape.w };
    this.outShape = spec.pool ? { c: F, h: inShape.h >> 1, w: inShape.w >> 1 } : this.zShape;
    this.W = new Float32Array(F * C * k * k);
    const std = initStd(spec.act, C * k * k, F * k * k);
    for (let i = 0; i < this.W.length; i++) this.W[i] = rng.normal() * std;
    this.b = new Float32Array(F);
    this.gW = new Float32Array(this.W.length);
    this.gb = new Float32Array(F);
    this.x = new Float32Array(size(inShape));
    this.z = new Float32Array(size(this.zShape));
    this.a = new Float32Array(this.z.length);
    this.out = spec.pool ? new Float32Array(size(this.outShape)) : this.a;
    this.argmax = spec.pool ? new Int32Array(this.out.length) : null;
    this.dOut = new Float32Array(this.out.length);
    this.dA = spec.pool ? new Float32Array(this.a.length) : this.dOut;
    this.dZ = new Float32Array(this.z.length);
    this.dX = new Float32Array(this.x.length);
    this.R = C * k * k;
    this.col = new Float32Array(this.R * inShape.h * inShape.w);
    this.dCol = new Float32Array(this.col.length);
  }

  /** Unrolls every k×k input patch into a column (zero-padded), so the conv becomes a matrix product. */
  private im2col(x: Float32Array): void {
    const { c: C, h: H, w: Wd } = this.inShape;
    const k = this.k;
    const p = this.pad;
    const HW = H * Wd;
    const col = this.col;
    for (let c = 0; c < C; c++) {
      for (let ky = 0; ky < k; ky++) {
        const dy = ky - p;
        for (let kx = 0; kx < k; kx++) {
          const dx = kx - p;
          const r = ((c * k + ky) * k + kx) * HW;
          for (let y = 0; y < H; y++) {
            const sy = y + dy;
            const ro = r + y * Wd;
            if (sy < 0 || sy >= H) {
              col.fill(0, ro, ro + Wd);
              continue;
            }
            const so = c * HW + sy * Wd + dx;
            for (let xx = 0; xx < Wd; xx++) {
              const sx = xx + dx;
              col[ro + xx] = sx >= 0 && sx < Wd ? x[so + xx] : 0;
            }
          }
        }
      }
    }
  }

  // #region tour-conv
  forward(x: Float32Array): Float32Array {
    this.x = x;
    this.im2col(x);
    const HW = this.zShape.h * this.zShape.w;
    const F = this.spec.filters;
    const R = this.R;
    const z = this.z;
    for (let f = 0; f < F; f++) z.fill(this.b[f], f * HW, (f + 1) * HW);
    convForward(this.W, this.col, z, F, R, HW);
    activate(this.spec.act, z, this.a);
    if (this.spec.pool) this.poolForward();
    return this.out;
  }
  // #endregion

  private poolForward(): void {
    const { c: F, h: H, w: Wd } = this.zShape;
    const { h: PH, w: PW } = this.outShape;
    const a = this.a;
    const out = this.out;
    const am = this.argmax!;
    for (let f = 0; f < F; f++) {
      for (let py = 0; py < PH; py++) {
        for (let px = 0; px < PW; px++) {
          const i0 = f * H * Wd + 2 * py * Wd + 2 * px;
          let best = i0;
          if (a[i0 + 1] > a[best]) best = i0 + 1;
          if (a[i0 + Wd] > a[best]) best = i0 + Wd;
          if (a[i0 + Wd + 1] > a[best]) best = i0 + Wd + 1;
          const o = (f * PH + py) * PW + px;
          out[o] = a[best];
          am[o] = best;
        }
      }
    }
  }

  /** Reads this.dOut (∂L/∂out); accumulates gW, gb; writes dX when needDx. */
  backward(needDx: boolean): void {
    this.backwardToZ();
    this.backwardFromZ(needDx, true);
  }

  /**
   * ∂L/∂out → ∂L/∂z: routes through the max-pool winners, then the activation slope.
   * `symmetric` (analyses only) splits a window's gradient evenly among tied maxima instead of
   * giving it all to the first, and uses the midpoint slope at activation kinks.
   */
  backwardToZ(symmetric = false): void {
    if (this.spec.pool) {
      const dA = this.dA;
      dA.fill(0);
      const am = this.argmax!;
      if (!symmetric) {
        for (let i = 0; i < am.length; i++) dA[am[i]] += this.dOut[i];
      } else {
        const a = this.a;
        const Wd = this.zShape.w;
        for (let i = 0; i < am.length; i++) {
          const m = a[am[i]];
          // Window top-left from the winner's position (windows are 2×2, stride 2).
          const y = Math.floor((am[i] % (this.zShape.h * Wd)) / Wd) & ~1;
          const x = (am[i] % Wd) & ~1;
          const base = am[i] - (am[i] % (this.zShape.h * Wd)) + y * Wd + x;
          const idx = [base, base + 1, base + Wd, base + Wd + 1];
          let ties = 0;
          for (const j of idx) if (a[j] === m) ties++;
          const g = this.dOut[i] / ties;
          for (const j of idx) if (a[j] === m) dA[j] += g;
        }
      }
    }
    activateBackward(this.spec.act, this.z, this.a, this.dA, this.dZ, symmetric);
  }

  /** Reads this.dZ; accumulates gW, gb when `params`; writes dX when needDx. */
  backwardFromZ(needDx: boolean, params: boolean): void {
    const HW = this.zShape.h * this.zShape.w;
    const F = this.spec.filters;
    const R = this.R;
    const dZ = this.dZ;
    if (params) {
      for (let f = 0; f < F; f++) {
        let sb = 0;
        for (let i = f * HW; i < (f + 1) * HW; i++) sb += dZ[i];
        this.gb[f] += sb;
      }
      convWeightGrad(dZ, this.col, this.gW, F, R, HW);
    }
    if (!needDx) return;

    // ∂L/∂col = Wᵀ·dZ, then fold the columns back onto the input (col2im).
    const dCol = this.dCol;
    dCol.fill(0);
    convColGrad(this.W, dZ, dCol, F, R, HW);
    const { c: C, h: H, w: Wd } = this.inShape;
    const k = this.k;
    const p = this.pad;
    const dX = this.dX;
    dX.fill(0);
    for (let c = 0; c < C; c++) {
      for (let ky = 0; ky < k; ky++) {
        const dy = ky - p;
        const y0 = Math.max(0, -dy);
        const y1 = Math.min(H, H - dy);
        for (let kx = 0; kx < k; kx++) {
          const dx = kx - p;
          const x0 = Math.max(0, -dx);
          const x1 = Math.min(Wd, Wd - dx);
          const r = ((c * k + ky) * k + kx) * HW;
          for (let y = y0; y < y1; y++) {
            const ro = r + y * Wd;
            const so = c * HW + (y + dy) * Wd + dx;
            for (let xx = x0; xx < x1; xx++) dX[so + xx] += dCol[ro + xx];
          }
        }
      }
    }
  }
}

export class DenseBlock {
  readonly kind = 'dense' as const;
  readonly inSize: number;
  readonly outShape: Shape;
  W: Float32Array;
  b: Float32Array;
  gW: Float32Array;
  gb: Float32Array;
  x: Float32Array;
  z: Float32Array;
  a: Float32Array;
  out: Float32Array;
  dOut: Float32Array;
  dA: Float32Array;
  dZ: Float32Array;
  dX: Float32Array;

  constructor(
    readonly spec: DenseSpec,
    readonly inShape: Shape,
    readonly isOutput: boolean,
    rng: Rng,
  ) {
    const n = (this.inSize = size(inShape));
    const m = spec.units;
    this.outShape = { c: m, h: 1, w: 1 };
    this.W = new Float32Array(m * n);
    const std = initStd(spec.act, n, m);
    for (let i = 0; i < this.W.length; i++) this.W[i] = rng.normal() * std;
    this.b = new Float32Array(m);
    this.gW = new Float32Array(this.W.length);
    this.gb = new Float32Array(m);
    this.x = new Float32Array(n);
    this.z = new Float32Array(m);
    this.a = new Float32Array(m);
    this.out = this.a;
    this.dOut = new Float32Array(m);
    this.dA = this.dOut;
    this.dZ = new Float32Array(m);
    this.dX = new Float32Array(n);
  }

  // #region tour-forward
  forward(x: Float32Array): Float32Array {
    this.x = x;
    const n = this.inSize;
    const m = this.spec.units;
    const W = this.W;
    for (let j = 0; j < m; j++) {
      let s = this.b[j];
      const o = j * n;
      for (let i = 0; i < n; i++) s += W[o + i] * x[i];
      this.z[j] = s;
    }
    activate(this.spec.act, this.z, this.a);
    return this.out;
  }
  // #endregion

  /** Reads this.dOut (∂L/∂out); accumulates gW, gb; writes dX when needDx. */
  backward(needDx: boolean): void {
    this.backwardToZ();
    this.backwardFromZ(needDx, true);
  }

  /** ∂L/∂out → ∂L/∂z through the activation slope (`symmetric`: midpoint slope at kinks). */
  backwardToZ(symmetric = false): void {
    activateBackward(this.spec.act, this.z, this.a, this.dA, this.dZ, symmetric);
  }

  /** Reads this.dZ; accumulates gW, gb when `params`; writes dX when needDx. */
  backwardFromZ(needDx: boolean, params: boolean): void {
    const n = this.inSize;
    const m = this.spec.units;
    const W = this.W;
    const gW = this.gW;
    const x = this.x;
    const dX = this.dX;
    if (needDx) dX.fill(0);
    // #region tour-backward
    for (let j = 0; j < m; j++) {
      const g = this.dZ[j]; // ∂L/∂z of unit j
      if (params) this.gb[j] += g;
      if (g === 0) continue;
      const o = j * n;
      if (params) for (let i = 0; i < n; i++) gW[o + i] += g * x[i];
      if (needDx) for (let i = 0; i < n; i++) dX[i] += W[o + i] * g;
    }
    // #endregion
  }
}

export type Block = ConvBlock | DenseBlock;

export interface LayerInfo {
  spec: LayerSpec | null; // null = output layer
  inShape: Shape;
  outShape: Shape;
  params: number;
  error?: string;
}

/** Shape bookkeeping for the builder, without allocating any weights. */
export function describe(arch: Arch): LayerInfo[] {
  const out: LayerInfo[] = [];
  let shape: Shape = arch.input;
  let sawDense = false;
  for (const l of arch.layers) {
    if (l.kind === 'conv') {
      let error: string | undefined;
      if (!isImage(arch.input)) error = 'Convolutions need an image input; this dataset is a list of features.';
      else if (sawDense) error = 'Convolutions must come before dense layers.';
      const z = { c: l.filters, h: shape.h, w: shape.w };
      let o = z;
      if (l.pool) {
        if (shape.h < 2) error ??= 'Too small to pool. Turn pooling off or remove a pooling layer.';
        o = { c: l.filters, h: shape.h >> 1, w: shape.w >> 1 };
      }
      out.push({ spec: l, inShape: shape, outShape: o, params: l.filters * shape.c * l.kernel * l.kernel + l.filters, error });
      shape = o;
    } else {
      sawDense = true;
      const n = size(shape);
      const o = { c: l.units, h: 1, w: 1 };
      out.push({ spec: l, inShape: shape, outShape: o, params: n * l.units + l.units });
      shape = o;
    }
  }
  const k = arch.classes;
  out.push({ spec: null, inShape: shape, outShape: { c: k, h: 1, w: 1 }, params: size(shape) * k + k });
  return out;
}

export const outputSpec = (classes: number): DenseSpec => ({ kind: 'dense', units: classes, act: 'linear' });

/** Identifies a block's weight layout: two blocks with the same signature can share weights. */
export function blockSignature(b: Block): string {
  const s = b.inShape;
  const o = b.outShape;
  const spec = b.kind === 'conv' ? `conv:${b.spec.filters}:${b.spec.kernel}` : `dense:${b.spec.units}`;
  return `${spec}|${s.c}x${s.h}x${s.w}|${o.c}x${o.h}x${o.w}|${b.W.length}`;
}

/**
 * Which block of the network built from `from` each block of the one built from `to` continues,
 * or null for a block that is new. Layers are followed by identity, not by position: the builder's
 * edits keep the spec objects of the layers they leave alone, so the same object in both lists is
 * the same layer (removing the first of two hidden layers leaves the second one, not the first).
 * Between two such layers, the remaining ones pair up in order: an edited layer continues the one
 * it replaced, and two unrelated specs (a preset, a transferred model) pair up position by position.
 * The output layer always continues the output layer. Whether weights can actually be carried over
 * is up to the caller (the shapes may have changed).
 */
export function matchBlocks(from: Arch, to: Arch): (number | null)[] {
  const a = from.layers;
  const b = to.layers;
  // Longest common subsequence of identical spec objects: the layers both lists share, in order.
  const L = Array.from({ length: a.length + 1 }, () => new Int32Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  }
  const out: (number | null)[] = new Array(b.length + 1).fill(null);
  let i = 0;
  let j = 0;
  let gapA = 0; // start of the current run of unshared layers in each list
  let gapB = 0;
  const pairGap = (endA: number, endB: number) => {
    for (let k = 0; k < Math.min(endA - gapA, endB - gapB); k++) out[gapB + k] = gapA + k;
  };
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      pairGap(i, j);
      out[j] = i;
      gapA = ++i;
      gapB = ++j;
    } else if (L[i + 1][j] >= L[i][j + 1]) i++;
    else j++;
  }
  pairGap(a.length, b.length);
  out[b.length] = a.length;
  return out;
}

export class Network {
  readonly blocks: Block[] = [];
  readonly probs: Float32Array;
  input: Float32Array;

  constructor(
    readonly arch: Arch,
    seed: number,
  ) {
    const rng = new Rng(seed);
    this.probs = new Float32Array(arch.classes);
    this.input = new Float32Array(size(arch.input));
    let shape: Shape = arch.input;
    for (const l of arch.layers) {
      const b = l.kind === 'conv' ? new ConvBlock(l, shape, rng) : new DenseBlock(l, shape, false, rng);
      this.blocks.push(b);
      shape = b.outShape;
    }
    this.blocks.push(new DenseBlock(outputSpec(arch.classes), shape, true, rng));
  }

  /** The hidden layers (kept for code that predates Arch). */
  get spec(): LayerSpec[] {
    return this.arch.layers;
  }

  get classes(): number {
    return this.arch.classes;
  }

  get inputSize(): number {
    return size(this.arch.input);
  }

  /**
   * Copies weights from `from` into every block of this network that corresponds to a block of
   * `from` (see matchBlocks) with the same layout (kind, sizes, input and output shapes). Used for
   * transfer learning and for keeping trained layers when the architecture is edited. Returns
   * which blocks were copied.
   */
  copyCompatible(from: Network): boolean[] {
    const src = matchBlocks(from.arch, this.arch);
    return this.blocks.map((b, i) => {
      const s = src[i] === null ? undefined : from.blocks[src[i]!];
      if (!s || s.kind !== b.kind || blockSignature(s) !== blockSignature(b)) return false;
      b.W.set(s.W);
      b.b.set(s.b);
      return true;
    });
  }

  get output(): DenseBlock {
    return this.blocks[this.blocks.length - 1] as DenseBlock;
  }

  /** Runs the forward pass and returns softmax probabilities. Intermediates stay on each block. */
  forward(x: Float32Array): Float32Array {
    this.input = x;
    let h = x;
    for (const b of this.blocks) h = b.forward(h);
    softmax(h, this.probs);
    return this.probs;
  }

  /** Cross-entropy loss of the last forward pass against `label`. */
  loss(label: number): number {
    return crossEntropy(this.output.a, label);
  }

  /**
   * Backpropagates the cross-entropy loss of the last forward pass; gradients accumulate.
   * Frozen blocks get no parameter gradients, and the pass stops below the lowest block that is
   * still trainable (nothing underneath would use it), which is what makes training a new head on
   * a frozen feature extractor fast.
   */
  backward(label: number, needInputGrad = false, frozen?: ArrayLike<boolean>): number {
    const out = this.output;
    const k = this.arch.classes;
    for (let j = 0; j < k; j++) out.dOut[j] = this.probs[j] - (j === label ? 1 : 0);
    let lowest = 0;
    if (frozen && !needInputGrad) {
      lowest = this.blocks.length;
      for (let i = 0; i < this.blocks.length; i++) {
        if (!frozen[i]) {
          lowest = i;
          break;
        }
      }
    }
    for (let i = this.blocks.length - 1; i >= lowest; i--) {
      const b = this.blocks[i];
      const needDx = i > lowest || needInputGrad;
      b.backwardToZ();
      b.backwardFromZ(needDx, !frozen?.[i]);
      if (i > 0 && needDx) this.blocks[i - 1].dOut.set(b.dX);
    }
    return this.loss(label);
  }

  /**
   * Gradient of Σ seed[i]·z[i] (the pre-activations of `block`) with respect to the input pixels,
   * for the input of the last forward pass. Used by activation maximisation and attribution:
   * a one-hot seed asks "which pixels would raise this unit?". Parameter gradients are untouched.
   * By default ties in max-pool windows share the gradient and activation kinks use the midpoint
   * slope (`symmetric`), so blank regions do not inherit an arbitrary tie-break pattern; pass false
   * for exactly the gradient training uses. Returns the network's internal buffer; copy it before
   * the next call.
   */
  inputGradient(block: number, seed: ArrayLike<number>, symmetric = true): Float32Array {
    const b = this.blocks[block];
    b.dZ.set(seed);
    b.backwardFromZ(true, false);
    for (let i = block - 1; i >= 0; i--) {
      const bi = this.blocks[i];
      bi.dOut.set(this.blocks[i + 1].dX);
      bi.backwardToZ(symmetric);
      bi.backwardFromZ(true, false);
    }
    return this.blocks[0].dX;
  }

  zeroGrad(): void {
    for (const b of this.blocks) {
      b.gW.fill(0);
      b.gb.fill(0);
    }
  }

  get paramCount(): number {
    let n = 0;
    for (const b of this.blocks) n += b.W.length + b.b.length;
    return n;
  }

  /** Flat list [W0, b0, W1, b1, …] of copies. */
  getWeights(): Float32Array[] {
    const out: Float32Array[] = [];
    for (const b of this.blocks) out.push(b.W.slice(), b.b.slice());
    return out;
  }

  setWeights(ws: Float32Array[]): void {
    this.blocks.forEach((b, i) => {
      b.W.set(ws[2 * i]);
      b.b.set(ws[2 * i + 1]);
    });
  }

  predict(x: Float32Array): number {
    const p = this.forward(x);
    let best = 0;
    for (let j = 1; j < p.length; j++) if (p[j] > p[best]) best = j;
    return best;
  }
}

export function softmax(z: Float32Array, out: Float32Array): void {
  let m = -Infinity;
  for (let i = 0; i < z.length; i++) if (z[i] > m) m = z[i];
  let s = 0;
  for (let i = 0; i < z.length; i++) {
    out[i] = Math.exp(z[i] - m);
    s += out[i];
  }
  for (let i = 0; i < z.length; i++) out[i] /= s;
}

/**
 * Cross-entropy of softmax(z) against `label`, −log p, from the scores themselves:
 * log Σ e^zᵢ − z_label. Taking the logarithm of the stored probability instead would go wrong
 * where it rounds to 0 or 1, and the loss would no longer have the slope backpropagation follows.
 */
export function crossEntropy(z: ArrayLike<number>, label: number): number {
  const best = argmax(z);
  let rest = 0; // Σ e^(zᵢ − z_best) over the others
  for (let i = 0; i < z.length; i++) if (i !== best) rest += Math.exp(z[i] - z[best]);
  return z[best] - z[label] + Math.log1p(rest);
}

export const argmax = (a: ArrayLike<number>): number => {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
};
