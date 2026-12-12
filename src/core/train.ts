import fs from 'node:fs';
import path from 'node:path';
import { RescuerNet, ScoutNet, type AgentsCheckpoint } from './agents.ts';
import type { NeuroLingoConfig } from './config.ts';
import { adamStep, crossEntropyLossAndGrad } from './nn.ts';
import { SeededRNG } from './rng.ts';
import { generateDataset, type ReferentialEpisode } from './world.ts';

export interface EpochMetrics {
  epoch: number;
  trainLoss: number;
  trainAcc: number;
  valLoss: number;
  valAcc: number;
}

export interface TrainingResult {
  seed: number;
  bestEpoch: number;
  bestValAcc: number;
  testLoss: number;
  testAcc: number;
  history: EpochMetrics[];
  checkpointPath: string;
}

function packBatch(
  episodes: ReferentialEpisode[],
  indices: Int32Array,
  start: number,
  end: number,
  kCandidates: number,
): { x: Float64Array; cands: Float64Array; targets: Int32Array; batchSize: number } {
  const batchSize = end - start;
  const x = new Float64Array(batchSize * 8);
  const cands = new Float64Array(batchSize * kCandidates * 8);
  const targets = new Int32Array(batchSize);

  for (let b = 0; b < batchSize; b++) {
    const ep = episodes[indices[start + b]];
    const tf = ep.target.features;
    const xOff = b * 8;
    for (let j = 0; j < 8; j++) x[xOff + j] = tf[j];

    for (let k = 0; k < kCandidates; k++) {
      const cf = ep.candidates[k].features;
      const cOff = (b * kCandidates + k) * 8;
      for (let j = 0; j < 8; j++) cands[cOff + j] = cf[j];
    }
    targets[b] = ep.trueIndex;
  }
  return { x, cands, targets, batchSize };
}

export function evaluateAgents(
  scout: ScoutNet,
  rescuer: RescuerNet,
  episodes: ReferentialEpisode[],
  kCandidates: number,
): { loss: number; acc: number } {
  const n = episodes.length;
  const indices = new Int32Array(n);
  for (let i = 0; i < n; i++) indices[i] = i;

  const batchSize = 256;
  let totalLoss = 0;
  let totalCorrect = 0;

  for (let start = 0; start < n; start += batchSize) {
    const end = Math.min(n, start + batchSize);
    const { x, cands, targets, batchSize: bs } = packBatch(episodes, indices, start, end, kCandidates);
    const sCache = scout.forwardBatch(x, bs);
    const rCache = rescuer.forwardBatch(sCache.msg, cands, bs, kCandidates);
    const { loss } = crossEntropyLossAndGrad(rCache.logits, targets, bs, kCandidates);
    totalLoss += loss * bs;

    for (let b = 0; b < bs; b++) {
      let bestK = 0;
      let bestVal = rCache.logits[b * kCandidates];
      for (let k = 1; k < kCandidates; k++) {
        const val = rCache.logits[b * kCandidates + k];
        if (val > bestVal) {
          bestVal = val;
          bestK = k;
        }
      }
      if (bestK === targets[b]) totalCorrect++;
    }
  }

  return { loss: totalLoss / n, acc: totalCorrect / n };
}

export function trainAgents(
  config: NeuroLingoConfig,
  seed = config.seed,
  options?: { saveArtifacts?: boolean; epochsOverride?: number; msgNoiseOverride?: number },
): { scout: ScoutNet; rescuer: RescuerNet; result: TrainingResult } {
  const kCandidates = config.task.k_candidates;
  const epochs = options?.epochsOverride ?? config.agents.epochs;
  const batchSize = config.agents.batch_size;
  const lr = config.agents.lr;
  const msgNoise = options?.msgNoiseOverride ?? config.agents.msg_noise;
  const saveArtifacts = options?.saveArtifacts ?? true;

  const dataset = generateDataset(
    seed,
    config.task.n_train,
    config.task.n_val,
    config.task.n_test,
    kCandidates,
    config.task.p_restricted,
  );

  const modelRng = new SeededRNG(seed * 1009 + 17);
  const scout = new ScoutNet(modelRng, 8, config.agents.hidden, config.agents.msg_dim);
  const rescuer = new RescuerNet(modelRng, config.agents.msg_dim, 8, 32);
  const allLayers = [...scout.layers(), ...rescuer.layers()];

  const nTrain = dataset.train.length;
  const order = new Int32Array(nTrain);
  for (let i = 0; i < nTrain; i++) order[i] = i;

  let adamT = 0;
  let bestValAcc = -1;
  let bestEpoch = 0;
  let bestCheckpoint: AgentsCheckpoint | null = null;
  const history: EpochMetrics[] = [];

  for (let epoch = 1; epoch <= epochs; epoch++) {
    // Shuffle training indices
    for (let i = nTrain - 1; i > 0; i--) {
      const j = modelRng.int(i + 1);
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    let epochTrainLoss = 0;
    let epochTrainCorrect = 0;

    for (let start = 0; start < nTrain; start += batchSize) {
      const end = Math.min(nTrain, start + batchSize);
      const { x, cands, targets, batchSize: bs } = packBatch(dataset.train, order, start, end, kCandidates);

      scout.zeroGrad();
      rescuer.zeroGrad();

      const sCache = scout.forwardBatch(x, bs);
      let msgForRescuer = sCache.msg;
      if (msgNoise > 0) {
        msgForRescuer = new Float64Array(sCache.msg.length);
        for (let i = 0; i < sCache.msg.length; i++) {
          msgForRescuer[i] = sCache.msg[i] + modelRng.gaussian(0, msgNoise);
        }
      }

      const rCache = rescuer.forwardBatch(msgForRescuer, cands, bs, kCandidates);
      const { loss, gradLogits } = crossEntropyLossAndGrad(rCache.logits, targets, bs, kCandidates);
      epochTrainLoss += loss * bs;

      for (let b = 0; b < bs; b++) {
        let bestK = 0;
        let bestVal = rCache.logits[b * kCandidates];
        for (let k = 1; k < kCandidates; k++) {
          const val = rCache.logits[b * kCandidates + k];
          if (val > bestVal) {
            bestVal = val;
            bestK = k;
          }
        }
        if (bestK === targets[b]) epochTrainCorrect++;
      }

      const gradMsg = rescuer.backward(rCache, gradLogits, bs);
      scout.backward(sCache, gradMsg, bs);

      adamT++;
      adamStep(allLayers, lr, adamT);
    }

    const trainLoss = epochTrainLoss / nTrain;
    const trainAcc = epochTrainCorrect / nTrain;
    const valEval = evaluateAgents(scout, rescuer, dataset.val, kCandidates);

    history.push({
      epoch,
      trainLoss,
      trainAcc,
      valLoss: valEval.loss,
      valAcc: valEval.acc,
    });

    if (valEval.acc > bestValAcc) {
      bestValAcc = valEval.acc;
      bestEpoch = epoch;
      bestCheckpoint = {
        seed,
        modelVersion: config.firewall.model_version,
        kCandidates,
        scout: scout.toCheckpoint(),
        rescuer: rescuer.toCheckpoint(),
      };
    }
  }

  const bestScout = bestCheckpoint ? ScoutNet.fromCheckpoint(bestCheckpoint.scout) : scout;
  const bestRescuer = bestCheckpoint ? RescuerNet.fromCheckpoint(bestCheckpoint.rescuer) : rescuer;
  const testEval = evaluateAgents(bestScout, bestRescuer, dataset.test, kCandidates);

  const checkpointPath = path.resolve(process.cwd(), `artifacts/checkpoints/agents_seed${seed}.json`);
  const trainResultPath = path.resolve(process.cwd(), `artifacts/results/train_seed${seed}.json`);

  const result: TrainingResult = {
    seed,
    bestEpoch,
    bestValAcc,
    testLoss: testEval.loss,
    testAcc: testEval.acc,
    history,
    checkpointPath,
  };

  if (saveArtifacts && bestCheckpoint) {
    fs.mkdirSync(path.dirname(checkpointPath), { recursive: true });
    fs.mkdirSync(path.dirname(trainResultPath), { recursive: true });
    fs.writeFileSync(checkpointPath, JSON.stringify(bestCheckpoint), 'utf-8');
    fs.writeFileSync(trainResultPath, JSON.stringify(result, null, 2), 'utf-8');
  }

  return { scout: bestScout, rescuer: bestRescuer, result };
}
