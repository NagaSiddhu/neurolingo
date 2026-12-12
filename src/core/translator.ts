import fs from 'node:fs';
import path from 'node:path';
import type { ScoutNet } from './agents.ts';
import type { NeuroLingoConfig } from './config.ts';
import {
  adamStep,
  createLinear,
  crossEntropyLossAndGrad,
  deserializeLinear,
  linearBackward,
  linearForward,
  reluBackward,
  reluForward,
  serializeLinear,
  softmaxRow,
  zeroGrad,
  type LinearParams,
  type SerializedLinear,
} from './nn.ts';
import { SeededRNG } from './rng.ts';
import {
  attrsToIndices,
  DIRECTIONS,
  DISTANCES,
  OBJECTS,
  RESTRICTED_VALUES,
  VOCABULARY,
  type ReferentialEpisode,
  type SemanticAttributes,
  type VocabularyEntry,
} from './world.ts';

export const ATTR_SIZES = [
  DIRECTIONS.length, // 8
  DISTANCES.length, // 3
  OBJECTS.length, // 3
  RESTRICTED_VALUES.length, // 2
] as const;

export type FactorizedBelief = [number[], number[], number[], number[]];

export interface TopTranslationCandidate {
  sentence: string;
  attributes: SemanticAttributes;
  kl: number;
  confidence: number;
}

export interface Translation {
  sentence: string;
  attributes: SemanticAttributes;
  kl: number;
  confidence: number;
  top3: TopTranslationCandidate[];
  belief_entropy: number;
  belief: FactorizedBelief;
}

export interface ProbeCheckpoint {
  seed: number;
  epsilon: number;
  temperature: number;
  hidden: SerializedLinear;
  headDir: SerializedLinear;
  headDist: SerializedLinear;
  headObj: SerializedLinear;
  headRest: SerializedLinear;
  centroids: number[][]; // 144 x 8 centroids for direct baseline
}

/**
 * Compute smoothed English belief P_s for a vocabulary entry:
 * (1 - eps) on stated value, eps / (n - 1) on others.
 */
export function buildEnglishBelief(attrIndices: [number, number, number, number], epsilon = 0.02): FactorizedBelief {
  return attrIndices.map((targetIdx, headIdx) => {
    const n = ATTR_SIZES[headIdx];
    const offVal = epsilon / (n - 1);
    const dist = new Array<number>(n).fill(offVal);
    dist[targetIdx] = 1 - epsilon;
    return dist;
  }) as FactorizedBelief;
}

/**
 * Precompute all 144 English beliefs for fast KL matching.
 */
export function buildAllEnglishBeliefs(epsilon = 0.02): { entry: VocabularyEntry; belief: FactorizedBelief }[] {
  return VOCABULARY.map((entry) => ({
    entry,
    belief: buildEnglishBelief(entry.attrIndices, epsilon),
  }));
}

/**
 * Exact factor-wise KL(Q || P) summed across the four semantic attributes.
 */
export function computeFactorizedKL(q: FactorizedBelief, p: FactorizedBelief): number {
  let kl = 0;
  for (let h = 0; h < 4; h++) {
    const qh = q[h];
    const ph = p[h];
    for (let i = 0; i < qh.length; i++) {
      const qVal = Math.max(1e-12, qh[i]);
      const pVal = Math.max(1e-12, ph[i]);
      kl += qVal * Math.log(qVal / pVal);
    }
  }
  return Math.max(0, kl);
}

/**
 * Normalized entropy in [0, 1]: mean over 4 heads of H(Q_h) / ln(n_h).
 */
export function computeNormalizedBeliefEntropy(q: FactorizedBelief): number {
  let sumNorm = 0;
  for (let h = 0; h < 4; h++) {
    const qh = q[h];
    const maxEnt = Math.log(ATTR_SIZES[h]);
    let ent = 0;
    for (let i = 0; i < qh.length; i++) {
      const v = Math.max(1e-12, qh[i]);
      ent -= v * Math.log(v);
    }
    sumNorm += ent / maxEnt;
  }
  return Math.min(1, Math.max(0, sumNorm / 4));
}

export class ProbeNet {
  hidden: LinearParams;
  headDir: LinearParams;
  headDist: LinearParams;
  headObj: LinearParams;
  headRest: LinearParams;

  constructor(rng: SeededRNG, msgDim = 8, hiddenDim = 64) {
    this.hidden = createLinear(msgDim, hiddenDim, rng, Math.SQRT2);
    this.headDir = createLinear(hiddenDim, ATTR_SIZES[0], rng, 1.0);
    this.headDist = createLinear(hiddenDim, ATTR_SIZES[1], rng, 1.0);
    this.headObj = createLinear(hiddenDim, ATTR_SIZES[2], rng, 1.0);
    this.headRest = createLinear(hiddenDim, ATTR_SIZES[3], rng, 1.0);
  }

  static fromCheckpoint(cp: ProbeCheckpoint): ProbeNet {
    const net = Object.create(ProbeNet.prototype) as ProbeNet;
    net.hidden = deserializeLinear(cp.hidden);
    net.headDir = deserializeLinear(cp.headDir);
    net.headDist = deserializeLinear(cp.headDist);
    net.headObj = deserializeLinear(cp.headObj);
    net.headRest = deserializeLinear(cp.headRest);
    return net;
  }

  toCheckpoint(seed: number, epsilon: number, temperature: number, centroids: number[][]): ProbeCheckpoint {
    return {
      seed,
      epsilon,
      temperature,
      hidden: serializeLinear(this.hidden),
      headDir: serializeLinear(this.headDir),
      headDist: serializeLinear(this.headDist),
      headObj: serializeLinear(this.headObj),
      headRest: serializeLinear(this.headRest),
      centroids,
    };
  }

  layers(): LinearParams[] {
    return [this.hidden, this.headDir, this.headDist, this.headObj, this.headRest];
  }

  zeroGrad(): void {
    for (const l of this.layers()) zeroGrad(l);
  }

  forwardBatch(msg: Float64Array, batchSize: number) {
    const hPre = linearForward(this.hidden, msg, batchSize);
    const h = reluForward(hPre);
    const lDir = linearForward(this.headDir, h, batchSize);
    const lDist = linearForward(this.headDist, h, batchSize);
    const lObj = linearForward(this.headObj, h, batchSize);
    const lRest = linearForward(this.headRest, h, batchSize);
    return { msg, hPre, h, lDir, lDist, lObj, lRest };
  }

  predictBelief(vector: number[]): FactorizedBelief {
    const x = Float64Array.from(vector);
    const { lDir, lDist, lObj, lRest } = this.forwardBatch(x, 1);
    return [
      Array.from(softmaxRow(lDir, 0, ATTR_SIZES[0])),
      Array.from(softmaxRow(lDist, 0, ATTR_SIZES[1])),
      Array.from(softmaxRow(lObj, 0, ATTR_SIZES[2])),
      Array.from(softmaxRow(lRest, 0, ATTR_SIZES[3])),
    ];
  }

  backwardBatch(
    cache: ReturnType<ProbeNet['forwardBatch']>,
    gDir: Float64Array,
    gDist: Float64Array,
    gObj: Float64Array,
    gRest: Float64Array,
    batchSize: number,
  ): void {
    const d1 = linearBackward(this.headDir, cache.h, gDir, batchSize);
    const d2 = linearBackward(this.headDist, cache.h, gDist, batchSize);
    const d3 = linearBackward(this.headObj, cache.h, gObj, batchSize);
    const d4 = linearBackward(this.headRest, cache.h, gRest, batchSize);

    const gradH = new Float64Array(cache.h.length);
    for (let i = 0; i < gradH.length; i++) {
      gradH[i] = d1[i] + d2[i] + d3[i] + d4[i];
    }
    const gradHPre = reluBackward(cache.hPre, gradH);
    linearBackward(this.hidden, cache.msg, gradHPre, batchSize);
  }
}

export class SemanticTranslator {
  probe: ProbeNet;
  epsilon: number;
  temperature: number;
  centroids: number[][];
  private englishBeliefs: { entry: VocabularyEntry; belief: FactorizedBelief }[];

  constructor(probe: ProbeNet, epsilon = 0.02, temperature = 1.0, centroids?: number[][]) {
    this.probe = probe;
    this.epsilon = epsilon;
    this.temperature = temperature;
    this.centroids = centroids ?? VOCABULARY.map(() => new Array(8).fill(0));
    this.englishBeliefs = buildAllEnglishBeliefs(epsilon);
  }

  static fromCheckpoint(cp: ProbeCheckpoint): SemanticTranslator {
    return new SemanticTranslator(ProbeNet.fromCheckpoint(cp), cp.epsilon, cp.temperature, cp.centroids);
  }

  translate(vector: number[]): Translation {
    const q = this.probe.predictBelief(vector);
    return this.translateFromBelief(q);
  }

  translateFromBelief(q: FactorizedBelief): Translation {
    const scored = this.englishBeliefs.map(({ entry, belief }) => ({
      entry,
      kl: computeFactorizedKL(q, belief),
    }));

    scored.sort((a, b) => a.kl - b.kl);

    // Compute confidence = softmax(-KL / T) across all 144 vocabulary entries
    const invT = 1 / Math.max(1e-6, this.temperature);
    let maxNegKl = -Infinity;
    for (const s of scored) {
      const val = -s.kl * invT;
      if (val > maxNegKl) maxNegKl = val;
    }
    let sumExp = 0;
    const exps = new Float64Array(scored.length);
    for (let i = 0; i < scored.length; i++) {
      const e = Math.exp(-scored[i].kl * invT - maxNegKl);
      exps[i] = e;
      sumExp += e;
    }

    const top3: TopTranslationCandidate[] = scored.slice(0, 3).map((s, idx) => ({
      sentence: s.entry.sentence,
      attributes: s.entry.attrs,
      kl: s.kl,
      confidence: exps[idx] / sumExp,
    }));

    const best = top3[0];
    return {
      sentence: best.sentence,
      attributes: best.attributes,
      kl: best.kl,
      confidence: best.confidence,
      top3,
      belief_entropy: computeNormalizedBeliefEntropy(q),
      belief: q,
    };
  }

  /** Baseline: nearest sentence-centroid in vector space (Euclidean) */
  translateDirect(vector: number[]): { entry: VocabularyEntry; distance: number } {
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < this.centroids.length; i++) {
      const c = this.centroids[i];
      let d2 = 0;
      for (let j = 0; j < 8; j++) {
        const diff = vector[j] - c[j];
        d2 += diff * diff;
      }
      if (d2 < bestDist) {
        bestDist = d2;
        bestIdx = i;
      }
    }
    return { entry: VOCABULARY[bestIdx], distance: Math.sqrt(bestDist) };
  }

  /** Baseline: uniform random choice */
  translateRandom(rng: SeededRNG): VocabularyEntry {
    return VOCABULARY[rng.int(VOCABULARY.length)];
  }
}

export function trainTranslator(
  scout: ScoutNet,
  trainEpisodes: ReferentialEpisode[],
  valEpisodes: ReferentialEpisode[],
  config: NeuroLingoConfig,
  seed = config.seed,
  options?: { epochs?: number; saveArtifacts?: boolean; extraMessages?: { msg: number[]; attrs: SemanticAttributes }[] },
): { translator: SemanticTranslator; valSentenceAcc: number; valAttrAcc: number[] } {
  const rng = new SeededRNG(seed * 7919 + 42);
  const probe = new ProbeNet(rng, config.agents.msg_dim, config.translator.probe_hidden);
  const layers = probe.layers();
  const epochs = options?.epochs ?? 30;
  const batchSize = 128;
  const lr = 0.002;

  // Precompute Scout messages & ground-truth attribute indices on train set
  const allSamples: { msg: number[]; indices: [number, number, number, number] }[] = trainEpisodes.map((ep) => ({
    msg: scout.forwardSingle(ep.target.features),
    indices: attrsToIndices(ep.target.attrs),
  }));

  if (options?.extraMessages) {
    for (const em of options.extraMessages) {
      allSamples.push({ msg: em.msg, indices: attrsToIndices(em.attrs) });
    }
  }

  // Compute sentence centroids in Scout vector space for the direct baseline
  const centroidSums: number[][] = VOCABULARY.map(() => new Array(8).fill(0));
  const centroidCounts = new Int32Array(VOCABULARY.length);
  const attrToVocabId = new Map<string, number>();
  for (const v of VOCABULARY) {
    attrToVocabId.set(v.attrIndices.join(','), v.id);
  }
  for (const s of allSamples) {
    const vid = attrToVocabId.get(s.indices.join(','));
    if (vid !== undefined) {
      centroidCounts[vid]++;
      for (let j = 0; j < 8; j++) centroidSums[vid][j] += s.msg[j];
    }
  }
  const centroids = centroidSums.map((sum, i) => {
    const count = Math.max(1, centroidCounts[i]);
    return sum.map((v) => v / count);
  });

  const n = allSamples.length;
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;

  let adamT = 0;
  for (let epoch = 1; epoch <= epochs; epoch++) {
    for (let i = n - 1; i > 0; i--) {
      const j = rng.int(i + 1);
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    for (let start = 0; start < n; start += batchSize) {
      const end = Math.min(n, start + batchSize);
      const bs = end - start;
      const x = new Float64Array(bs * 8);
      const tDir = new Int32Array(bs);
      const tDist = new Int32Array(bs);
      const tObj = new Int32Array(bs);
      const tRest = new Int32Array(bs);

      for (let b = 0; b < bs; b++) {
        const s = allSamples[order[start + b]];
        for (let j = 0; j < 8; j++) x[b * 8 + j] = s.msg[j];
        tDir[b] = s.indices[0];
        tDist[b] = s.indices[1];
        tObj[b] = s.indices[2];
        tRest[b] = s.indices[3];
      }

      probe.zeroGrad();
      const cache = probe.forwardBatch(x, bs);
      const c1 = crossEntropyLossAndGrad(cache.lDir, tDir, bs, ATTR_SIZES[0]);
      const c2 = crossEntropyLossAndGrad(cache.lDist, tDist, bs, ATTR_SIZES[1]);
      const c3 = crossEntropyLossAndGrad(cache.lObj, tObj, bs, ATTR_SIZES[2]);
      const c4 = crossEntropyLossAndGrad(cache.lRest, tRest, bs, ATTR_SIZES[3]);

      probe.backwardBatch(cache, c1.gradLogits, c2.gradLogits, c3.gradLogits, c4.gradLogits, bs);
      adamT++;
      adamStep(layers, lr, adamT);
    }
  }

  const translator = new SemanticTranslator(
    probe,
    config.translator.epsilon,
    config.translator.temperature,
    centroids,
  );

  // Evaluate on valEpisodes
  let sentCorrect = 0;
  const attrCorrect = [0, 0, 0, 0];
  for (const ep of valEpisodes) {
    const m = scout.forwardSingle(ep.target.features);
    const tr = translator.translate(m);
    const predIdx = attrsToIndices(tr.attributes);
    const trueIdx = attrsToIndices(ep.target.attrs);
    if (predIdx.every((v, i) => v === trueIdx[i])) sentCorrect++;
    for (let h = 0; h < 4; h++) {
      if (predIdx[h] === trueIdx[h]) attrCorrect[h]++;
    }
  }

  const saveArtifacts = options?.saveArtifacts ?? true;
  if (saveArtifacts) {
    const cpPath = path.resolve(process.cwd(), `artifacts/checkpoints/translator_seed${seed}.json`);
    fs.mkdirSync(path.dirname(cpPath), { recursive: true });
    const cp = probe.toCheckpoint(seed, config.translator.epsilon, config.translator.temperature, centroids);
    fs.writeFileSync(cpPath, JSON.stringify(cp), 'utf-8');
  }

  return {
    translator,
    valSentenceAcc: sentCorrect / valEpisodes.length,
    valAttrAcc: attrCorrect.map((c) => c / valEpisodes.length),
  };
}
