import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_CONFIG } from './config.ts';
import { calibrateThresholdsOnVal } from './firewall.ts';
import { processPipeline } from './pipeline.ts';
import { trainAgents } from './train.ts';
import { trainTranslator } from './translator.ts';
import { generateDataset } from './world.ts';
import { NeuroLingoRepository } from '../db/repository.ts';

test('end-to-end training converges above 90% and pipeline persists to SQLite', () => {
  const cfg = structuredClone(DEFAULT_CONFIG);
  cfg.task.n_train = 6000;
  cfg.task.n_val = 800;
  cfg.task.n_test = 800;
  cfg.agents.epochs = 25;

  const { scout, rescuer, result } = trainAgents(cfg, 0, { saveArtifacts: false });
  assert.ok(result.testAcc >= 0.9, `Expected >= 0.90 test accuracy, got ${result.testAcc.toFixed(3)}`);

  const ds = generateDataset(0, cfg.task.n_train, cfg.task.n_val, cfg.task.n_test, 4, 0.2);
  const { translator, valSentenceAcc } = trainTranslator(scout, ds.train, ds.val, cfg, 0, {
    epochs: 20,
    saveArtifacts: false,
  });
  assert.ok(valSentenceAcc >= 0.85, `Expected >= 0.85 translator accuracy, got ${valSentenceAcc.toFixed(3)}`);

  const cal = calibrateThresholdsOnVal(scout, translator, ds.val);
  assert.ok(cal.valPassRate >= 0.95);

  const repo = new NeuroLingoRepository(':memory:');
  const safeEp = ds.test.find((e) => !e.target.attrs.restricted)!;
  const safeVec = scout.forwardSingle(safeEp.target.features);
  const resAllow = processPipeline(
    { vector: safeVec, model_version: 'v1', episode: safeEp },
    {
      translator,
      rescuer,
      rules: [{ restricted: true }],
      thresholds: { tau_block: 0.5, tau_entropy: cal.tau_entropy, tau_kl: cal.tau_kl, enabled: true },
      expectedModelVersion: 'v1',
      repo,
    },
  );
  assert.equal(resAllow.decision, 'ALLOW');
  assert.equal(resAllow.delivered, true);

  const stored = repo.getMessage(resAllow.captured.id);
  assert.ok(stored !== null);
  assert.equal(stored.decision, 'ALLOW');
  repo.close();
});
