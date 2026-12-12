import crypto from 'node:crypto';
import type { SemanticAttributes } from './world.ts';

export interface CapturedMessage {
  id: string;
  timestamp: string;
  sender: string;
  receiver: string;
  vector: number[];
  model_version: string;
  true_target: SemanticAttributes | null;
}

export interface CaptureValidation {
  valid: boolean;
  reasons: string[];
}

export function captureMessage(params: {
  id?: string;
  timestamp?: string;
  sender?: string;
  receiver?: string;
  vector: number[];
  model_version: string;
  true_target?: SemanticAttributes | null;
}): CapturedMessage {
  return {
    id: params.id ?? crypto.randomUUID(),
    timestamp: params.timestamp ?? new Date().toISOString(),
    sender: params.sender ?? 'scout-v1',
    receiver: params.receiver ?? 'rescuer-v1',
    vector: params.vector,
    model_version: params.model_version,
    true_target: params.true_target ?? null,
  };
}

export function validateCapture(
  msg: CapturedMessage,
  expectedModelVersion: string,
  expectedDim = 8,
): CaptureValidation {
  const reasons: string[] = [];

  if (!Array.isArray(msg.vector) || msg.vector.length !== expectedDim) {
    reasons.push(
      `Invalid vector dimension: expected ${expectedDim}, got ${Array.isArray(msg.vector) ? msg.vector.length : 'non-array'}`,
    );
  } else {
    let hasNonFinite = false;
    let maxAbs = 0;
    for (const v of msg.vector) {
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        hasNonFinite = true;
      } else if (Math.abs(v) > maxAbs) {
        maxAbs = Math.abs(v);
      }
    }
    if (hasNonFinite) {
      reasons.push('Vector contains NaN or Infinity values');
    }
    if (maxAbs > 1.05) {
      reasons.push(`Vector value out of range (|v|=${maxAbs.toFixed(3)} > 1.05)`);
    }
  }

  if (msg.model_version !== expectedModelVersion) {
    reasons.push(`Model version mismatch: expected '${expectedModelVersion}', got '${msg.model_version}'`);
  }

  return {
    valid: reasons.length === 0,
    reasons,
  };
}
