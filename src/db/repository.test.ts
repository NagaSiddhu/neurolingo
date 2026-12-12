import test from 'node:test';
import assert from 'node:assert/strict';
import { NeuroLingoRepository } from './repository.ts';

test('repository stores policy, preserves sub-ms message order, and updates review stats', () => {
  const repo = new NeuroLingoRepository(':memory:');
  try {
    assert.equal(repo.isHealthy(), true);
    const pol = repo.ensureDefaultPolicy({
      rules: [{ restricted: true }],
      tau_block: 0.5,
      tau_entropy: 0.0015,
      tau_kl: 0.0809,
      enabled: true,
    });
    assert.equal(pol.rules.length, 1);

    const sharedTs = '2026-12-11T19:00:00.000Z';
    repo.insertMessage({
      id: 'msg-1',
      ts: sharedTs,
      sender: 'Scout',
      receiver: 'Rescuer',
      vector: [0, 0, 0, 0, 0, 0, 0, 0],
      model_version: 'v1',
      true_attrs: null,
      translation: null,
      risk: 0,
      decision: 'ALLOW',
      reason: 'ok',
      delivered: true,
      latency_ms: 0.1,
      review_status: null,
      rescuer_action: null,
    });
    repo.insertMessage({
      id: 'msg-2',
      ts: sharedTs,
      sender: 'Scout',
      receiver: 'Rescuer',
      vector: [0.1, 0, 0, 0, 0, 0, 0, 0],
      model_version: 'v1',
      true_attrs: null,
      translation: null,
      risk: 0.2,
      decision: 'HUMAN_REVIEW',
      reason: 'ood',
      delivered: false,
      latency_ms: 0.2,
      review_status: 'pending',
      rescuer_action: null,
    });

    repo.insertMessage({
      id: 'msg-3',
      ts: sharedTs,
      sender: 'Scout',
      receiver: 'Rescuer',
      vector: [0.2, 0, 0, 0, 0, 0, 0, 0],
      model_version: 'v1',
      true_attrs: null,
      translation: null,
      risk: 0.3,
      decision: 'HUMAN_REVIEW',
      reason: 'ood-2',
      delivered: false,
      latency_ms: 0.2,
      review_status: 'pending',
      rescuer_action: null,
    });

    const list = repo.listMessages({ limit: Number.NaN });
    assert.equal(list.total, 3);
    assert.equal(list.items[0].id, 'msg-3');
    assert.equal(list.items[1].id, 'msg-2');
    assert.equal(list.items[2].id, 'msg-1');

    const beforeStats = repo.getOverviewStats();
    assert.equal(beforeStats.pending_reviews, 2);

    const allowed = repo.reviewMessage('msg-2', 'allow');
    assert.equal(allowed?.decision, 'ALLOW');
    assert.equal(allowed?.delivered, true);
    assert.equal(allowed?.review_status, 'approved');

    const rejected = repo.reviewMessage('msg-3', 'reject');
    assert.equal(rejected?.decision, 'REJECT');
    assert.equal(rejected?.delivered, false);
    assert.equal(rejected?.review_status, 'rejected');

    const afterStats = repo.getOverviewStats();
    assert.equal(afterStats.allowed, 2);
    assert.equal(afterStats.rejected, 1);
    assert.equal(afterStats.pending_reviews, 0);
  } finally {
    repo.close();
  }
});
