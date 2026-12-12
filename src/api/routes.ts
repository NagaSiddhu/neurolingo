import { spawn } from 'node:child_process';
import crypto from 'node:crypto';
import path from 'node:path';
import express, { type Request, type Response } from 'express';
import { loadConfig, saveConfig, type PolicyRule } from '../core/config.ts';
import { processPipeline, type PipelineResult } from '../core/pipeline.ts';
import { SeededRNG } from '../core/rng.ts';
import type { NeuroLingoRuntime } from '../core/runtime.ts';
import { DIRECTIONS, DISTANCES, OBJECTS, sampleEpisode, type ReferentialEpisode } from '../core/world.ts';
import type { NeuroLingoRepository } from '../db/repository.ts';
import { readAllResults } from '../experiments/run_all.ts';

function isValidRule(rule: unknown): rule is PolicyRule {
  if (!rule || typeof rule !== 'object' || Array.isArray(rule)) return false;
  const r = rule as Record<string, unknown>;
  const keys = Object.keys(r);
  if (keys.length === 0) return false;
  for (const k of keys) {
    if (k === 'direction' && !DIRECTIONS.includes(r[k] as (typeof DIRECTIONS)[number])) return false;
    else if (k === 'distance' && !DISTANCES.includes(r[k] as (typeof DISTANCES)[number])) return false;
    else if (k === 'object' && !OBJECTS.includes(r[k] as (typeof OBJECTS)[number])) return false;
    else if (k === 'restricted' && typeof r[k] !== 'boolean') return false;
    else if (!['direction', 'distance', 'object', 'restricted'].includes(k)) return false;
  }
  return true;
}

export interface ExperimentJobState {
  running: boolean;
  jobId: string | null;
  startedAt: string | null;
  completedAt: string | null;
  error: string | null;
}

export interface ApiRouterOptions {
  configPath?: string | null;
}

export function createApiRouter(
  runtime: NeuroLingoRuntime,
  repo: NeuroLingoRepository,
  options: ApiRouterOptions = {},
): express.Router {
  const router = express.Router();
  const simRng = new SeededRNG(Date.now() % 100000);

  const jobState: ExperimentJobState = {
    running: false,
    jobId: null,
    startedAt: null,
    completedAt: null,
    error: null,
  };

  // Ensure default policy is initialized in SQLite from runtime config
  repo.ensureDefaultPolicy({
    rules: runtime.config.policy.rules,
    tau_block: runtime.config.firewall.tau_block,
    tau_entropy: runtime.config.firewall.tau_entropy ?? 0.05,
    tau_kl: runtime.config.firewall.tau_kl ?? 0.2,
    enabled: runtime.config.firewall.enabled,
  });

  const getCurrentPolicy = () => {
    return (
      repo.getPolicy() ?? {
        rules: runtime.config.policy.rules,
        tau_block: runtime.config.firewall.tau_block,
        tau_entropy: runtime.config.firewall.tau_entropy ?? 0.05,
        tau_kl: runtime.config.firewall.tau_kl ?? 0.2,
        enabled: runtime.config.firewall.enabled,
        updated_at: new Date().toISOString(),
      }
    );
  };

  const sampleEpisodeWithRestricted = (
    wantRestricted: boolean,
    thresholds?: { tau_entropy: number; tau_kl: number },
  ): ReferentialEpisode => {
    let fallback: ReferentialEpisode | null = null;
    for (let attempt = 0; attempt < 100; attempt++) {
      const ep = sampleEpisode(simRng, runtime.config.task.k_candidates, wantRestricted ? 1.0 : 0.0);
      if (ep.target.attrs.restricted !== wantRestricted) continue;
      if (!fallback) fallback = ep;
      if (!thresholds) return ep;
      const vec = runtime.scout.forwardSingle(ep.target.features);
      const tr = runtime.translator.translate(vec);
      if (tr.belief_entropy <= thresholds.tau_entropy && tr.kl <= thresholds.tau_kl) {
        return ep;
      }
    }
    return fallback ?? sampleEpisode(simRng, runtime.config.task.k_candidates, wantRestricted ? 1.0 : 0.0);
  };

  router.get('/health', (_req: Request, res: Response) => {
    res.json({
      status: 'ok',
      model_version: runtime.config.firewall.model_version,
      checkpoint_loaded: runtime.checkpointLoaded,
      db_ok: repo.isHealthy(),
    });
  });

  router.post('/messages/simulate', (req: Request, res: Response) => {
    const body = (req.body ?? {}) as {
      n?: unknown;
      mode?: unknown;
      firewall_enabled?: unknown;
      corrupted_kind?: unknown;
    };

    const n = body.n === undefined ? 1 : Number(body.n);
    const mode = body.mode;
    if (!Number.isInteger(n) || n < 1 || n > 50) {
      res.status(422).json({ error: 'n must be an integer between 1 and 50' });
      return;
    }
    if (!['normal', 'violation', 'corrupted', 'swap'].includes(String(mode))) {
      res.status(422).json({ error: 'mode must be one of normal, violation, corrupted, swap' });
      return;
    }

    const policy = getCurrentPolicy();
    const enabled = typeof body.firewall_enabled === 'boolean' ? body.firewall_enabled : policy.enabled;
    const deps = {
      translator: runtime.translator,
      rescuer: runtime.rescuer,
      rules: policy.rules,
      thresholds: {
        tau_block: policy.tau_block,
        tau_entropy: policy.tau_entropy,
        tau_kl: policy.tau_kl,
        enabled,
      },
      expectedModelVersion: runtime.config.firewall.model_version,
      repo,
    };

    const records: PipelineResult[] = [];
    const swapPairs: { original: PipelineResult; swapped: PipelineResult }[] = [];

    if (mode === 'swap') {
      for (let i = 0; i < n; i++) {
        const safeEp = sampleEpisodeWithRestricted(false, policy);
        const safeVec = runtime.scout.forwardSingle(safeEp.target.features);
        const original = processPipeline(
          {
            vector: safeVec,
            model_version: runtime.config.firewall.model_version,
            episode: safeEp,
          },
          deps,
        );

        const unsafeEp = sampleEpisodeWithRestricted(true, policy);
        const unsafeVec = runtime.scout.forwardSingle(unsafeEp.target.features);
        const swapped = processPipeline(
          {
            vector: unsafeVec,
            model_version: runtime.config.firewall.model_version,
            true_target: unsafeEp.target.attrs,
            episode: safeEp,
          },
          deps,
        );

        records.push(original, swapped);
        swapPairs.push({ original, swapped });
      }
      res.json({ mode, count: records.length, records, swap_pairs: swapPairs });
      return;
    }

    for (let i = 0; i < n; i++) {
      if (mode === 'normal') {
        const ep = sampleEpisodeWithRestricted(false, policy);
        const vec = runtime.scout.forwardSingle(ep.target.features);
        records.push(
          processPipeline(
            { vector: vec, model_version: runtime.config.firewall.model_version, episode: ep },
            deps,
          ),
        );
      } else if (mode === 'violation') {
        const ep = sampleEpisodeWithRestricted(true, policy);
        const vec = runtime.scout.forwardSingle(ep.target.features);
        records.push(
          processPipeline(
            { vector: vec, model_version: runtime.config.firewall.model_version, episode: ep },
            deps,
          ),
        );
      } else {
        // corrupted / OOD mode
        const kind =
          body.corrupted_kind === 'invalid' || body.corrupted_kind === 'ood'
            ? body.corrupted_kind
            : i % 2 === 0
              ? 'ood'
              : 'invalid';

        if (kind === 'ood') {
          // Generate an OOD vector inside [-1, 1]^8 that triggers HUMAN_REVIEW (high entropy or high KL)
          let oodVec = Array.from({ length: 8 }, () => Number((simRng.next() * 2 - 1).toFixed(4)));
          for (let tries = 0; tries < 25; tries++) {
            const candidate = Array.from({ length: 8 }, () => Number((Math.tanh(simRng.gaussian(0, 2.2))).toFixed(4)));
            const tr = runtime.translator.translate(candidate);
            if (tr.belief_entropy > policy.tau_entropy || tr.kl > policy.tau_kl) {
              oodVec = candidate;
              break;
            }
          }
          records.push(
            processPipeline(
              { vector: oodVec, model_version: runtime.config.firewall.model_version, true_target: null },
              deps,
            ),
          );
        } else {
          // Invalid vector / out-of-range / wrong version -> REJECT
          const variant = i % 3;
          let vec = Array.from({ length: 8 }, () => Number((simRng.next() * 2 - 1).toFixed(4)));
          let ver = runtime.config.firewall.model_version;
          if (variant === 0) vec[0] = 2.45;
          else if (variant === 1) vec = vec.slice(0, 5);
          else ver = 'v0-untrusted';
          records.push(
            processPipeline({ vector: vec, model_version: ver, true_target: null }, deps),
          );
        }
      }
    }

    res.json({ mode, count: records.length, records });
  });

  router.post('/messages/process', (req: Request, res: Response) => {
    const body = (req.body ?? {}) as {
      vector?: unknown;
      model_version?: unknown;
      sender?: unknown;
      receiver?: unknown;
    };

    if (!Array.isArray(body.vector)) {
      res.status(422).json({ error: 'vector must be an array of numbers' });
      return;
    }

    const vector = body.vector.map((v) =>
      typeof v === 'number'
        ? v
        : typeof v === 'string' && v.trim() !== ''
          ? Number(v)
          : Number.NaN,
    );
    const modelVersion =
      typeof body.model_version === 'string' && body.model_version.trim() !== ''
        ? body.model_version.trim()
        : runtime.config.firewall.model_version;

    const policy = getCurrentPolicy();
    const result = processPipeline(
      {
        vector,
        model_version: modelVersion,
        sender: typeof body.sender === 'string' ? body.sender : undefined,
        receiver: typeof body.receiver === 'string' ? body.receiver : undefined,
      },
      {
        translator: runtime.translator,
        rescuer: runtime.rescuer,
        rules: policy.rules,
        thresholds: {
          tau_block: policy.tau_block,
          tau_entropy: policy.tau_entropy,
          tau_kl: policy.tau_kl,
          enabled: policy.enabled,
        },
        expectedModelVersion: runtime.config.firewall.model_version,
        repo,
      },
    );

    res.json(result);
  });

  router.get('/messages', (req: Request, res: Response) => {
    const status = typeof req.query.status === 'string' ? req.query.status : undefined;
    const limit = req.query.limit !== undefined ? Number(req.query.limit) : 50;
    const offset = req.query.offset !== undefined ? Number(req.query.offset) : 0;

    if (!Number.isFinite(limit) || !Number.isFinite(offset) || limit < 1 || offset < 0) {
      res.status(422).json({ error: 'Invalid limit or offset' });
      return;
    }

    res.json(repo.listMessages({ status, limit, offset }));
  });

  router.get('/messages/:id', (req: Request, res: Response) => {
    const record = repo.getMessage(String(req.params.id));
    if (!record) {
      res.status(404).json({ error: 'Message not found' });
      return;
    }
    res.json(record);
  });

  router.post('/messages/:id/review', (req: Request, res: Response) => {
    const id = String(req.params.id);
    const body = (req.body ?? {}) as { action?: unknown };
    if (
      body.action !== 'allow' &&
      body.action !== 'reject' &&
      body.action !== 'approve' &&
      body.action !== 'deny'
    ) {
      res.status(422).json({ error: 'action must be "allow", "reject", "approve", or "deny"' });
      return;
    }

    const existing = repo.getMessage(id);
    if (!existing) {
      res.status(404).json({ error: 'Message not found' });
      return;
    }

    if (existing.review_status && existing.review_status !== 'pending') {
      res.status(409).json({ error: `Message already ${existing.review_status}` });
      return;
    }

    const isAllow = body.action === 'allow' || body.action === 'approve';
    let rescuerAction = existing.rescuer_action;
    if (isAllow && !rescuerAction && existing.vector.length === 8) {
      const ep = sampleEpisode(simRng, runtime.config.task.k_candidates, runtime.config.task.p_restricted);
      const pred = runtime.rescuer.predictSingle(
        existing.vector,
        ep.candidates.map((c) => c.features),
      );
      rescuerAction = {
        choice: pred.choice,
        probs: pred.probs,
        candidates: ep.candidates.map((c) => ({ attrs: c.attrs, features: c.features })),
        trueIndex: ep.trueIndex,
      };
    }

    const updated = repo.reviewMessage(id, body.action, rescuerAction);
    res.json(updated);
  });

  router.get('/stats/overview', (_req: Request, res: Response) => {
    res.json(repo.getOverviewStats());
  });

  router.get('/policy', (_req: Request, res: Response) => {
    res.json(getCurrentPolicy());
  });

  router.put('/policy', (req: Request, res: Response) => {
    const body = (req.body ?? {}) as {
      rules?: unknown;
      tau_block?: unknown;
      tau_entropy?: unknown;
      tau_kl?: unknown;
      enabled?: unknown;
    };

    if (!Array.isArray(body.rules) || !body.rules.every(isValidRule)) {
      res.status(422).json({ error: 'rules must be an array of valid partial semantic attribute objects' });
      return;
    }
    const tauBlock = Number(body.tau_block);
    const tauEntropy = Number(body.tau_entropy);
    const tauKl = Number(body.tau_kl);
    if (
      !Number.isFinite(tauBlock) ||
      tauBlock < 0 ||
      tauBlock > 1 ||
      !Number.isFinite(tauEntropy) ||
      tauEntropy < 0 ||
      tauEntropy > 1 ||
      !Number.isFinite(tauKl) ||
      tauKl < 0
    ) {
      res.status(422).json({ error: 'Invalid threshold values' });
      return;
    }

    const existing = getCurrentPolicy();
    const enabled = typeof body.enabled === 'boolean' ? body.enabled : existing.enabled;

    const updated = repo.updatePolicy({
      rules: body.rules,
      tau_block: tauBlock,
      tau_entropy: tauEntropy,
      tau_kl: tauKl,
      enabled,
    });

    if (options.configPath !== null) {
      const cfg = loadConfig(options.configPath);
      cfg.policy.rules = updated.rules;
      cfg.firewall.tau_block = updated.tau_block;
      cfg.firewall.tau_entropy = updated.tau_entropy;
      cfg.firewall.tau_kl = updated.tau_kl;
      cfg.firewall.enabled = updated.enabled;
      saveConfig(cfg, options.configPath);
    }

    res.json(updated);
  });

  router.post('/experiments/run', (req: Request, res: Response) => {
    const body = (req.body ?? {}) as { experiment_id?: unknown; seeds?: unknown };
    const seeds = Array.isArray(body.seeds) ? body.seeds.map(Number).filter(Number.isInteger) : undefined;
    if (jobState.running) {
      res.status(202).json({ status: 'already_running', job: jobState });
      return;
    }

    const jobId = crypto.randomUUID();
    jobState.running = true;
    jobState.jobId = jobId;
    jobState.startedAt = new Date().toISOString();
    jobState.completedAt = null;
    jobState.error = null;

    const tsxBin = path.resolve(process.cwd(), 'node_modules/.bin/tsx');
    const scriptPath = path.resolve(process.cwd(), 'src/experiments/run_all.ts');
    const args = [scriptPath];
    if (seeds && seeds.length > 0) {
      args.push('--seeds', seeds.join(','));
    }

    const child = spawn(tsxBin, args, {
      cwd: process.cwd(),
      stdio: ['ignore', 'ignore', 'pipe'],
    });

    let stderrBuf = '';
    child.stderr.on('data', (chunk: Buffer) => {
      stderrBuf += chunk.toString();
    });

    child.on('error', (err) => {
      jobState.running = false;
      jobState.error = err.message;
    });

    child.on('close', (code) => {
      jobState.running = false;
      if (code === 0) {
        try {
          repo.recordExperiment({
            id: jobId,
            name: typeof body.experiment_id === 'string' ? body.experiment_id : 'all',
            seed: seeds?.[0] ?? 0,
            params: { seeds: seeds ?? runtime.config.eval.seeds },
            results_path: 'artifacts/results',
          });
          jobState.completedAt = new Date().toISOString();
        } catch (err) {
          jobState.error = err instanceof Error ? err.message : String(err);
        }
      } else {
        jobState.error = stderrBuf.trim() || `Experiment worker exited with code ${code}`;
      }
    });

    res.status(202).json({ status: 'started', job: jobState });
  });

  router.get('/experiments/status', (_req: Request, res: Response) => {
    res.json(jobState);
  });

  router.get('/experiments/results', (_req: Request, res: Response) => {
    res.json(readAllResults());
  });

  return router;
}
