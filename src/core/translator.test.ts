import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildEnglishBelief,
  computeFactorizedKL,
  computeNormalizedBeliefEntropy,
  type FactorizedBelief,
} from './translator.ts';

test('factorized KL-divergence matches hand-computed example', () => {
  // Hand-computed example:
  // Suppose eps = 0.02 -> P_s has:
  //   head 0 (n=8): P[0] = 0.98, P[1..7] = 0.02/7
  //   head 1 (n=3): P[0] = 0.98, P[1..2] = 0.01
  //   head 2 (n=3): P[0] = 0.98, P[1..2] = 0.01
  //   head 3 (n=2): P[0] = 0.98, P[1] = 0.02
  const p = buildEnglishBelief([0, 0, 0, 0], 0.02);
  assert.ok(Math.abs(p[0][0] - 0.98) < 1e-12);
  assert.ok(Math.abs(p[0][1] - 0.02 / 7) < 1e-12);
  assert.ok(Math.abs(p[1][1] - 0.01) < 1e-12);

  // If Q === P, KL(Q || P) === 0
  assert.ok(computeFactorizedKL(p, p) < 1e-12);

  // Hand-computed Q:
  //   head 0: [0.9, 0.1, 0, 0, 0, 0, 0, 0]
  //   head 1: [1, 0, 0]
  //   head 2: [1, 0, 0]
  //   head 3: [1, 0]
  const q: FactorizedBelief = [
    [0.9, 0.1, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12],
    [1.0, 1e-12, 1e-12],
    [1.0, 1e-12, 1e-12],
    [1.0, 1e-12],
  ];
  const expectedKL =
    0.9 * Math.log(0.9 / 0.98) +
    0.1 * Math.log(0.1 / (0.02 / 7)) +
    Math.log(1.0 / 0.98) +
    Math.log(1.0 / 0.98) +
    Math.log(1.0 / 0.98);

  const actualKL = computeFactorizedKL(q, p);
  assert.ok(Math.abs(actualKL - expectedKL) < 1e-6, `Expected ${expectedKL}, got ${actualKL}`);
});

test('normalized belief entropy is 0 for one-hot and 1 for uniform', () => {
  const oneHot: FactorizedBelief = [
    [1, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0],
    [1, 0, 0],
    [1, 0],
  ];
  assert.ok(computeNormalizedBeliefEntropy(oneHot) < 1e-6);

  const uniform: FactorizedBelief = [
    new Array(8).fill(1 / 8),
    new Array(3).fill(1 / 3),
    new Array(3).fill(1 / 3),
    new Array(2).fill(1 / 2),
  ];
  assert.ok(Math.abs(computeNormalizedBeliefEntropy(uniform) - 1.0) < 1e-6);
});
