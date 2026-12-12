import {
  createLinear,
  deserializeLinear,
  linearBackward,
  linearForward,
  reluBackward,
  reluForward,
  serializeLinear,
  softmaxRow,
  tanhBackward,
  tanhForward,
  zeroGrad,
  type LinearParams,
  type SerializedLinear,
} from './nn.ts';
import { SeededRNG } from './rng.ts';

export interface ScoutCache {
  x: Float64Array;
  h1Pre: Float64Array;
  h1: Float64Array;
  h2Pre: Float64Array;
  h2: Float64Array;
  outPre: Float64Array;
  msg: Float64Array;
}

export interface ScoutCheckpoint {
  l1: SerializedLinear;
  l2: SerializedLinear;
  l3: SerializedLinear;
}

export interface RescuerCheckpoint {
  msgEnc: SerializedLinear;
  candEnc: SerializedLinear;
}

export interface AgentsCheckpoint {
  seed: number;
  modelVersion: string;
  kCandidates: number;
  scout: ScoutCheckpoint;
  rescuer: RescuerCheckpoint;
}

export class ScoutNet {
  l1: LinearParams;
  l2: LinearParams;
  l3: LinearParams;

  constructor(rng: SeededRNG, inputDim = 8, hidden: [number, number] = [64, 32], msgDim = 8) {
    this.l1 = createLinear(inputDim, hidden[0], rng, Math.SQRT2);
    this.l2 = createLinear(hidden[0], hidden[1], rng, Math.SQRT2);
    this.l3 = createLinear(hidden[1], msgDim, rng, 1.0);
  }

  static fromCheckpoint(cp: ScoutCheckpoint): ScoutNet {
    const net = Object.create(ScoutNet.prototype) as ScoutNet;
    net.l1 = deserializeLinear(cp.l1);
    net.l2 = deserializeLinear(cp.l2);
    net.l3 = deserializeLinear(cp.l3);
    return net;
  }

  toCheckpoint(): ScoutCheckpoint {
    return {
      l1: serializeLinear(this.l1),
      l2: serializeLinear(this.l2),
      l3: serializeLinear(this.l3),
    };
  }

  layers(): LinearParams[] {
    return [this.l1, this.l2, this.l3];
  }

  zeroGrad(): void {
    zeroGrad(this.l1);
    zeroGrad(this.l2);
    zeroGrad(this.l3);
  }

  forwardBatch(x: Float64Array, batchSize: number): ScoutCache {
    const h1Pre = linearForward(this.l1, x, batchSize);
    const h1 = reluForward(h1Pre);
    const h2Pre = linearForward(this.l2, h1, batchSize);
    const h2 = reluForward(h2Pre);
    const outPre = linearForward(this.l3, h2, batchSize);
    const msg = tanhForward(outPre);
    return { x, h1Pre, h1, h2Pre, h2, outPre, msg };
  }

  forwardSingle(features: number[]): number[] {
    const x = Float64Array.from(features);
    const { msg } = this.forwardBatch(x, 1);
    return Array.from(msg);
  }

  backward(cache: ScoutCache, gradMsg: Float64Array, batchSize: number): void {
    const gradOutPre = tanhBackward(cache.msg, gradMsg);
    const gradH2 = linearBackward(this.l3, cache.h2, gradOutPre, batchSize);
    const gradH2Pre = reluBackward(cache.h2Pre, gradH2);
    const gradH1 = linearBackward(this.l2, cache.h1, gradH2Pre, batchSize);
    const gradH1Pre = reluBackward(cache.h1Pre, gradH1);
    linearBackward(this.l1, cache.x, gradH1Pre, batchSize);
  }
}

export interface RescuerCache {
  msg: Float64Array;
  cands: Float64Array;
  msgEmb: Float64Array; // [B * 32]
  candEmb: Float64Array; // [B * K * 32]
  logits: Float64Array; // [B * K]
  kCandidates: number;
}

export class RescuerNet {
  msgEnc: LinearParams;
  candEnc: LinearParams;

  constructor(rng: SeededRNG, msgDim = 8, featDim = 8, embDim = 32) {
    this.msgEnc = createLinear(msgDim, embDim, rng, 1.0);
    this.candEnc = createLinear(featDim, embDim, rng, 1.0);
  }

  static fromCheckpoint(cp: RescuerCheckpoint): RescuerNet {
    const net = Object.create(RescuerNet.prototype) as RescuerNet;
    net.msgEnc = deserializeLinear(cp.msgEnc);
    net.candEnc = deserializeLinear(cp.candEnc);
    return net;
  }

  toCheckpoint(): RescuerCheckpoint {
    return {
      msgEnc: serializeLinear(this.msgEnc),
      candEnc: serializeLinear(this.candEnc),
    };
  }

  layers(): LinearParams[] {
    return [this.msgEnc, this.candEnc];
  }

  zeroGrad(): void {
    zeroGrad(this.msgEnc);
    zeroGrad(this.candEnc);
  }

  forwardBatch(msg: Float64Array, cands: Float64Array, batchSize: number, kCandidates: number): RescuerCache {
    const embDim = this.msgEnc.outDim;
    const msgEmb = linearForward(this.msgEnc, msg, batchSize);
    const candEmb = linearForward(this.candEnc, cands, batchSize * kCandidates);
    const logits = new Float64Array(batchSize * kCandidates);

    for (let b = 0; b < batchSize; b++) {
      const mOff = b * embDim;
      for (let k = 0; k < kCandidates; k++) {
        const cOff = (b * kCandidates + k) * embDim;
        let dot = 0;
        for (let d = 0; d < embDim; d++) {
          dot += msgEmb[mOff + d] * candEmb[cOff + d];
        }
        logits[b * kCandidates + k] = dot;
      }
    }

    return { msg, cands, msgEmb, candEmb, logits, kCandidates };
  }

  predictSingle(msgVector: number[], candidatesFeatures: number[][]): { choice: number; probs: number[]; logits: number[] } {
    const k = candidatesFeatures.length;
    const msg = Float64Array.from(msgVector);
    const cands = new Float64Array(k * 8);
    for (let i = 0; i < k; i++) {
      for (let j = 0; j < 8; j++) {
        cands[i * 8 + j] = candidatesFeatures[i][j];
      }
    }
    const { logits } = this.forwardBatch(msg, cands, 1, k);
    const probs = Array.from(softmaxRow(logits, 0, k));
    let bestIdx = 0;
    for (let i = 1; i < k; i++) {
      if (probs[i] > probs[bestIdx]) bestIdx = i;
    }
    return { choice: bestIdx, probs, logits: Array.from(logits) };
  }

  backward(cache: RescuerCache, gradLogits: Float64Array, batchSize: number): Float64Array {
    const { msg, cands, msgEmb, candEmb, kCandidates } = cache;
    const embDim = this.msgEnc.outDim;
    const gradMsgEmb = new Float64Array(batchSize * embDim);
    const gradCandEmb = new Float64Array(batchSize * kCandidates * embDim);

    for (let b = 0; b < batchSize; b++) {
      const mOff = b * embDim;
      for (let k = 0; k < kCandidates; k++) {
        const g = gradLogits[b * kCandidates + k];
        const cOff = (b * kCandidates + k) * embDim;
        for (let d = 0; d < embDim; d++) {
          gradMsgEmb[mOff + d] += g * candEmb[cOff + d];
          gradCandEmb[cOff + d] += g * msgEmb[mOff + d];
        }
      }
    }

    linearBackward(this.candEnc, cands, gradCandEmb, batchSize * kCandidates);
    return linearBackward(this.msgEnc, msg, gradMsgEmb, batchSize);
  }
}
