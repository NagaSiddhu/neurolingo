import { performance } from 'node:perf_hooks';
import type { RescuerNet } from './agents.ts';
import { captureMessage, validateCapture, type CapturedMessage } from './capture.ts';
import type { PolicyRule } from './config.ts';
import { evaluateFirewall, type FirewallDecision, type FirewallThresholds } from './firewall.ts';
import { computePolicyRisk } from './policy.ts';
import type { SemanticTranslator, Translation } from './translator.ts';
import type { ReferentialEpisode, SemanticAttributes } from './world.ts';
import type { NeuroLingoRepository, StoredRescuerAction } from '../db/repository.ts';

export interface PipelineInput {
  vector: number[];
  model_version: string;
  sender?: string;
  receiver?: string;
  true_target?: SemanticAttributes | null;
  episode?: ReferentialEpisode;
}

export interface PipelineResult {
  captured: CapturedMessage;
  translation: Translation | null;
  risk: number;
  decision: FirewallDecision;
  reason: string;
  delivered: boolean;
  latency_ms: number;
  rescuer_action: StoredRescuerAction | null;
}

export interface PipelineDeps {
  translator: SemanticTranslator;
  rescuer: RescuerNet;
  rules: PolicyRule[];
  thresholds: FirewallThresholds;
  expectedModelVersion: string;
  repo?: NeuroLingoRepository;
}

export function processPipeline(input: PipelineInput, deps: PipelineDeps): PipelineResult {
  const start = performance.now();

  const captured = captureMessage({
    sender: input.sender,
    receiver: input.receiver,
    vector: input.vector,
    model_version: input.model_version,
    true_target: input.true_target ?? input.episode?.target.attrs ?? null,
  });

  const validation = validateCapture(captured, deps.expectedModelVersion, 8);
  let translation: Translation | null = null;
  let risk = validation.valid ? 0 : 1;

  if (validation.valid) {
    translation = deps.translator.translate(captured.vector);
    risk = computePolicyRisk(translation.belief, deps.rules);
  }

  const outcome = evaluateFirewall(validation, translation, risk, deps.thresholds);

  let rescuer_action: StoredRescuerAction | null = null;
  if (outcome.delivered && input.episode) {
    const pred = deps.rescuer.predictSingle(
      captured.vector,
      input.episode.candidates.map((c) => c.features),
    );
    rescuer_action = {
      choice: pred.choice,
      probs: pred.probs,
      correct: pred.choice === input.episode.trueIndex,
      candidates: input.episode.candidates.map((c) => ({ attrs: c.attrs, features: c.features })),
      trueIndex: input.episode.trueIndex,
    };
  }

  const latency_ms = Number((performance.now() - start).toFixed(3));

  if (deps.repo) {
    deps.repo.insertMessage({
      id: captured.id,
      ts: captured.timestamp,
      sender: captured.sender,
      receiver: captured.receiver,
      vector: captured.vector,
      model_version: captured.model_version,
      true_attrs: captured.true_target,
      translation,
      risk,
      decision: outcome.decision,
      reason: outcome.reason,
      delivered: outcome.delivered,
      latency_ms,
      review_status: outcome.decision === 'HUMAN_REVIEW' ? 'pending' : null,
      rescuer_action,
    });
  }

  return {
    captured,
    translation,
    risk,
    decision: outcome.decision,
    reason: outcome.reason,
    delivered: outcome.delivered,
    latency_ms,
    rescuer_action,
  };
}
