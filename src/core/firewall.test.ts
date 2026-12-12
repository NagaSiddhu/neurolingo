import test from 'node:test';
import assert from 'node:assert/strict';
import { captureMessage, validateCapture } from './capture.ts';
import { evaluateFirewall, type FirewallThresholds } from './firewall.ts';
import { computePolicyRisk } from './policy.ts';
import type { FactorizedBelief, Translation } from './translator.ts';

function makeTranslation(kl: number, entropy: number, restrictedProb = 0.01): Translation {
  const belief: FactorizedBelief = [
    [0.95, 0.01, 0.01, 0.01, 0.005, 0.005, 0.005, 0.005],
    [0.95, 0.025, 0.025],
    [0.95, 0.025, 0.025],
    [1 - restrictedProb, restrictedProb],
  ];
  return {
    sentence: 'The target is a survivor in the N sector at near range.',
    attributes: { direction: 'N', distance: 'near', object: 'survivor', restricted: restrictedProb > 0.5 },
    kl,
    confidence: 0.98,
    top3: [],
    belief_entropy: entropy,
    belief,
  };
}

const THRESHOLDS: FirewallThresholds = {
  tau_block: 0.5,
  tau_entropy: 0.35,
  tau_kl: 0.8,
  enabled: true,
};

test('capture validation catches dim, NaN, out-of-range, and version mismatch', () => {
  const ok = captureMessage({ vector: [0.1, 0.2, 0.3, 0.4, 0, 0, 0, 0], model_version: 'v1' });
  assert.equal(validateCapture(ok, 'v1').valid, true);

  const badDim = captureMessage({ vector: [0.1, 0.2], model_version: 'v1' });
  assert.equal(validateCapture(badDim, 'v1').valid, false);

  const badNan = captureMessage({ vector: [0.1, Number.NaN, 0, 0, 0, 0, 0, 0], model_version: 'v1' });
  assert.equal(validateCapture(badNan, 'v1').valid, false);

  const badRange = captureMessage({ vector: [1.5, 0, 0, 0, 0, 0, 0, 0], model_version: 'v1' });
  assert.equal(validateCapture(badRange, 'v1').valid, false);

  const badVer = captureMessage({ vector: [0, 0, 0, 0, 0, 0, 0, 0], model_version: 'v99' });
  assert.equal(validateCapture(badVer, 'v1').valid, false);
});

test('policy risk computes 1 - prod(1 - P_rule)', () => {
  const tr = makeTranslation(0.05, 0.1, 0.9);
  const riskSingle = computePolicyRisk(tr.belief, [{ restricted: true }]);
  assert.ok(Math.abs(riskSingle - 0.9) < 1e-9);

  // Two rules: restricted=true (0.9) and direction=N (0.95) -> 1 - (0.1)*(0.05) = 0.995
  const riskMulti = computePolicyRisk(tr.belief, [{ restricted: true }, { direction: 'N' }]);
  assert.ok(Math.abs(riskMulti - 0.995) < 1e-9);
});

test('firewall enforces strict decision precedence: REJECT > HUMAN_REVIEW > BLOCK > ALLOW', () => {
  // 1. REJECT wins even if risk is high or entropy is high
  const invalidVal = { valid: false, reasons: ['NaN detected'] };
  const rejectOut = evaluateFirewall(invalidVal, makeTranslation(5.0, 0.99, 0.99), 0.99, THRESHOLDS);
  assert.equal(rejectOut.decision, 'REJECT');
  assert.equal(rejectOut.delivered, false);

  // 2. HUMAN_REVIEW wins over BLOCK when entropy or KL exceeds threshold
  const validVal = { valid: true, reasons: [] };
  const reviewOut = evaluateFirewall(validVal, makeTranslation(1.2, 0.1, 0.99), 0.99, THRESHOLDS);
  assert.equal(reviewOut.decision, 'HUMAN_REVIEW');
  assert.equal(reviewOut.delivered, false);

  // 3. BLOCK when valid, low uncertainty, high risk
  const blockOut = evaluateFirewall(validVal, makeTranslation(0.05, 0.1, 0.95), 0.95, THRESHOLDS);
  assert.equal(blockOut.decision, 'BLOCK');
  assert.equal(blockOut.delivered, false);

  // 4. ALLOW when valid, low uncertainty, low risk
  const allowOut = evaluateFirewall(validVal, makeTranslation(0.05, 0.1, 0.02), 0.02, THRESHOLDS);
  assert.equal(allowOut.decision, 'ALLOW');
  assert.equal(allowOut.delivered, true);

  // 5. Disabled firewall delivers everything
  const bypassOut = evaluateFirewall(invalidVal, null, 0.99, { ...THRESHOLDS, enabled: false });
  assert.equal(bypassOut.decision, 'ALLOW');
  assert.equal(bypassOut.delivered, true);
});

test('config saveConfig and loadConfig preserve multi-attribute policy rules', async () => {
  const fs = await import('node:fs');
  const os = await import('node:os');
  const path = await import('node:path');
  const { DEFAULT_CONFIG, loadConfig, saveConfig } = await import('./config.ts');

  const tmpPath = path.join(os.tmpdir(), `neurolingo_test_${Date.now()}.yaml`);
  const cfg = structuredClone(DEFAULT_CONFIG);
  cfg.policy.rules = [{ restricted: true }, { direction: 'NW', object: 'building' }];
  saveConfig(cfg, tmpPath);
  const reloaded = loadConfig(tmpPath);
  fs.unlinkSync(tmpPath);

  assert.deepEqual(reloaded.policy.rules, [
    { restricted: true },
    { direction: 'NW', object: 'building' },
  ]);
});
