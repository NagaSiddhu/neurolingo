import test from 'node:test';
import assert from 'node:assert/strict';
import express from 'express';
import http from 'node:http';
import { createApiRouter } from './routes.ts';
import { loadOrBootstrapRuntime } from '../core/runtime.ts';
import { NeuroLingoRepository } from '../db/repository.ts';

async function withServer(fn: (baseUrl: string) => Promise<void>) {
  const runtime = loadOrBootstrapRuntime(0);
  const repo = new NeuroLingoRepository(':memory:');
  const app = express();
  app.use(express.json());
  app.use('/api', createApiRouter(runtime, repo, { configPath: null }));

  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address() as { port: number };
  const baseUrl = `http://127.0.0.1:${addr.port}/api`;
  try {
    await fn(baseUrl);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    repo.close();
  }
}

test('API endpoints return expected statuses and real pipeline records', async () => {
  await withServer(async (base) => {
    // 1. Health
    const healthRes = await fetch(`${base}/health`);
    assert.equal(healthRes.status, 200);
    const health = (await healthRes.json()) as { status: string; checkpoint_loaded: boolean; db_ok: boolean };
    assert.equal(health.status, 'ok');
    assert.equal(health.checkpoint_loaded, true);
    assert.equal(health.db_ok, true);

    // 2. Simulate normal, violation, corrupted, swap
    const normRes = await fetch(`${base}/messages/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ n: 1, mode: 'normal' }),
    });
    assert.equal(normRes.status, 200);
    const normData = (await normRes.json()) as { records: { decision: string; delivered: boolean; captured: { id: string } }[] };
    assert.equal(normData.records[0].decision, 'ALLOW');
    assert.equal(normData.records[0].delivered, true);

    const violRes = await fetch(`${base}/messages/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ n: 1, mode: 'violation' }),
    });
    const violData = (await violRes.json()) as { records: { decision: string; delivered: boolean }[] };
    assert.equal(violData.records[0].decision, 'BLOCK');
    assert.equal(violData.records[0].delivered, false);

    // Swap mode -> ALLOW followed by BLOCK
    const swapRes = await fetch(`${base}/messages/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ n: 1, mode: 'swap' }),
    });
    assert.equal(swapRes.status, 200);
    const swapData = (await swapRes.json()) as {
      swap_pairs: { original: { decision: string }; swapped: { decision: string } }[];
    };
    assert.equal(swapData.swap_pairs[0].original.decision, 'ALLOW');
    assert.equal(swapData.swap_pairs[0].swapped.decision, 'BLOCK');

    // OOD message -> HUMAN_REVIEW -> allow -> duplicate review returns 409
    const oodRes = await fetch(`${base}/messages/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ n: 1, mode: 'corrupted', corrupted_kind: 'ood' }),
    });
    const oodData = (await oodRes.json()) as { records: { decision: string; captured: { id: string } }[] };
    assert.equal(oodData.records[0].decision, 'HUMAN_REVIEW');

    const revRes = await fetch(`${base}/messages/${oodData.records[0].captured.id}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'allow' }),
    });
    assert.equal(revRes.status, 200);
    const revData = (await revRes.json()) as { decision: string; delivered: boolean; review_status: string };
    assert.equal(revData.decision, 'ALLOW');
    assert.equal(revData.delivered, true);
    assert.equal(revData.review_status, 'approved');

    const dupRevRes = await fetch(`${base}/messages/${oodData.records[0].captured.id}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'reject' }),
    });
    assert.equal(dupRevRes.status, 409);

    // Second OOD message -> HUMAN_REVIEW -> reject -> REJECT
    const ood2Res = await fetch(`${base}/messages/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ n: 1, mode: 'corrupted', corrupted_kind: 'ood' }),
    });
    const ood2Data = (await ood2Res.json()) as { records: { decision: string; captured: { id: string } }[] };
    assert.equal(ood2Data.records[0].decision, 'HUMAN_REVIEW');

    const rejRes = await fetch(`${base}/messages/${ood2Data.records[0].captured.id}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'reject' }),
    });
    assert.equal(rejRes.status, 200);
    const rejData = (await rejRes.json()) as { decision: string; delivered: boolean; review_status: string };
    assert.equal(rejData.decision, 'REJECT');
    assert.equal(rejData.delivered, false);
    assert.equal(rejData.review_status, 'rejected');

    // 3. Process invalid vector -> REJECT (both out-of-range and empty-string coercion guard)
    const badProcRes = await fetch(`${base}/messages/process`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ vector: [2.5, 0, 0, 0, 0, 0, 0, 0], model_version: 'v1' }),
    });
    assert.equal(badProcRes.status, 200);
    const badProc = (await badProcRes.json()) as { decision: string; delivered: boolean };
    assert.equal(badProc.decision, 'REJECT');
    assert.equal(badProc.delivered, false);

    const emptyStrProcRes = await fetch(`${base}/messages/process`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ vector: ['', 0, 0, 0, 0, 0, 0, 0], model_version: 'v1' }),
    });
    assert.equal(emptyStrProcRes.status, 200);
    const emptyStrProc = (await emptyStrProcRes.json()) as { decision: string };
    assert.equal(emptyStrProc.decision, 'REJECT');

    // 4. Error codes: 404 & 422 (including empty POST body)
    const notFound = await fetch(`${base}/messages/nonexistent-id`);
    assert.equal(notFound.status, 404);
    const invalidSim = await fetch(`${base}/messages/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ n: 1, mode: 'invalid-mode' }),
    });
    assert.equal(invalidSim.status, 422);
    const emptyPost = await fetch(`${base}/messages/process`, { method: 'POST' });
    assert.equal(emptyPost.status, 422);

    // 5. Policy GET & PUT
    const polGet = await fetch(`${base}/policy`);
    assert.equal(polGet.status, 200);
    const polPut = await fetch(`${base}/policy`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        rules: [{ restricted: true }],
        tau_block: 0.5,
        tau_entropy: 0.0015,
        tau_kl: 0.0809,
        enabled: true,
      }),
    });
    assert.equal(polPut.status, 200);

    // 6. Overview stats & Experiments results
    const statsRes = await fetch(`${base}/stats/overview`);
    assert.equal(statsRes.status, 200);
    const stats = (await statsRes.json()) as { total: number };
    assert.equal(stats.total, 8);

    const expRes = await fetch(`${base}/experiments/results`);
    assert.equal(expRes.status, 200);
    const expData = (await expRes.json()) as { exp_01_normal_comm: { mean_accuracy: number } | null };
    assert.ok(expData.exp_01_normal_comm !== null);
  });
});
