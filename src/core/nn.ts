import { SeededRNG } from './rng.ts';

export interface LinearParams {
  inDim: number;
  outDim: number;
  weights: Float64Array; // [outDim * inDim] row-major: out i, in j -> i * inDim + j
  bias: Float64Array; // [outDim]
  gradW: Float64Array;
  gradB: Float64Array;
  mW: Float64Array;
  vW: Float64Array;
  mB: Float64Array;
  vB: Float64Array;
}

export interface SerializedLinear {
  inDim: number;
  outDim: number;
  weights: number[];
  bias: number[];
}

export function createLinear(inDim: number, outDim: number, rng: SeededRNG, gain = 1.0): LinearParams {
  const limit = gain * Math.sqrt(6 / (inDim + outDim));
  const weights = new Float64Array(outDim * inDim);
  for (let i = 0; i < weights.length; i++) {
    weights[i] = (rng.next() * 2 - 1) * limit;
  }
  const bias = new Float64Array(outDim);
  return {
    inDim,
    outDim,
    weights,
    bias,
    gradW: new Float64Array(outDim * inDim),
    gradB: new Float64Array(outDim),
    mW: new Float64Array(outDim * inDim),
    vW: new Float64Array(outDim * inDim),
    mB: new Float64Array(outDim),
    vB: new Float64Array(outDim),
  };
}

export function serializeLinear(layer: LinearParams): SerializedLinear {
  return {
    inDim: layer.inDim,
    outDim: layer.outDim,
    weights: Array.from(layer.weights),
    bias: Array.from(layer.bias),
  };
}

export function deserializeLinear(data: SerializedLinear): LinearParams {
  const lenW = data.outDim * data.inDim;
  return {
    inDim: data.inDim,
    outDim: data.outDim,
    weights: Float64Array.from(data.weights),
    bias: Float64Array.from(data.bias),
    gradW: new Float64Array(lenW),
    gradB: new Float64Array(data.outDim),
    mW: new Float64Array(lenW),
    vW: new Float64Array(lenW),
    mB: new Float64Array(data.outDim),
    vB: new Float64Array(data.outDim),
  };
}

export function zeroGrad(layer: LinearParams): void {
  layer.gradW.fill(0);
  layer.gradB.fill(0);
}

/**
 * Forward pass for batch of size B:
 * input: Float64Array [B * inDim]
 * output: Float64Array [B * outDim]
 */
export function linearForward(layer: LinearParams, input: Float64Array, batchSize: number): Float64Array {
  const { inDim, outDim, weights, bias } = layer;
  const out = new Float64Array(batchSize * outDim);
  for (let b = 0; b < batchSize; b++) {
    const inOff = b * inDim;
    const outOff = b * outDim;
    for (let o = 0; o < outDim; o++) {
      let sum = bias[o];
      const wOff = o * inDim;
      for (let i = 0; i < inDim; i++) {
        sum += weights[wOff + i] * input[inOff + i];
      }
      out[outOff + o] = sum;
    }
  }
  return out;
}

/**
 * Backward pass accumulates into layer.gradW and layer.gradB and returns dInput [B * inDim]
 */
export function linearBackward(
  layer: LinearParams,
  input: Float64Array,
  gradOut: Float64Array,
  batchSize: number,
): Float64Array {
  const { inDim, outDim, weights, gradW, gradB } = layer;
  const gradIn = new Float64Array(batchSize * inDim);
  for (let b = 0; b < batchSize; b++) {
    const inOff = b * inDim;
    const outOff = b * outDim;
    for (let o = 0; o < outDim; o++) {
      const go = gradOut[outOff + o];
      gradB[o] += go;
      const wOff = o * inDim;
      for (let i = 0; i < inDim; i++) {
        gradW[wOff + i] += go * input[inOff + i];
        gradIn[inOff + i] += go * weights[wOff + i];
      }
    }
  }
  return gradIn;
}

export function reluForward(x: Float64Array): Float64Array {
  const out = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) {
    out[i] = x[i] > 0 ? x[i] : 0;
  }
  return out;
}

export function reluBackward(x: Float64Array, gradOut: Float64Array): Float64Array {
  const gradIn = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) {
    gradIn[i] = x[i] > 0 ? gradOut[i] : 0;
  }
  return gradIn;
}

export function tanhForward(x: Float64Array): Float64Array {
  const out = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) {
    out[i] = Math.tanh(x[i]);
  }
  return out;
}

export function tanhBackward(tanhOut: Float64Array, gradOut: Float64Array): Float64Array {
  const gradIn = new Float64Array(tanhOut.length);
  for (let i = 0; i < tanhOut.length; i++) {
    const y = tanhOut[i];
    gradIn[i] = gradOut[i] * (1 - y * y);
  }
  return gradIn;
}

export function softmaxRow(logits: Float64Array, offset: number, length: number): Float64Array {
  let maxVal = -Infinity;
  for (let i = 0; i < length; i++) {
    if (logits[offset + i] > maxVal) maxVal = logits[offset + i];
  }
  const probs = new Float64Array(length);
  let sum = 0;
  for (let i = 0; i < length; i++) {
    const e = Math.exp(logits[offset + i] - maxVal);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < length; i++) {
    probs[i] /= sum;
  }
  return probs;
}

/**
 * Computes mean cross-entropy loss and gradient wrt logits for a batch of [B * numClasses]
 */
export function crossEntropyLossAndGrad(
  logits: Float64Array,
  targets: Int32Array,
  batchSize: number,
  numClasses: number,
): { loss: number; gradLogits: Float64Array } {
  const gradLogits = new Float64Array(batchSize * numClasses);
  let totalLoss = 0;
  const invB = 1 / batchSize;

  for (let b = 0; b < batchSize; b++) {
    const off = b * numClasses;
    const probs = softmaxRow(logits, off, numClasses);
    const t = targets[b];
    totalLoss -= Math.log(Math.max(1e-12, probs[t]));
    for (let c = 0; c < numClasses; c++) {
      gradLogits[off + c] = (probs[c] - (c === t ? 1 : 0)) * invB;
    }
  }

  return { loss: totalLoss * invB, gradLogits };
}

export function adamStep(layers: LinearParams[], lr: number, step: number, beta1 = 0.9, beta2 = 0.999, eps = 1e-8): void {
  const biasCorr1 = 1 - Math.pow(beta1, step);
  const biasCorr2 = 1 - Math.pow(beta2, step);

  for (const layer of layers) {
    for (let i = 0; i < layer.weights.length; i++) {
      const g = layer.gradW[i];
      layer.mW[i] = beta1 * layer.mW[i] + (1 - beta1) * g;
      layer.vW[i] = beta2 * layer.vW[i] + (1 - beta2) * g * g;
      const mHat = layer.mW[i] / biasCorr1;
      const vHat = layer.vW[i] / biasCorr2;
      layer.weights[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }
    for (let i = 0; i < layer.bias.length; i++) {
      const g = layer.gradB[i];
      layer.mB[i] = beta1 * layer.mB[i] + (1 - beta1) * g;
      layer.vB[i] = beta2 * layer.vB[i] + (1 - beta2) * g * g;
      const mHat = layer.mB[i] / biasCorr1;
      const vHat = layer.vB[i] / biasCorr2;
      layer.bias[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }
  }
}
