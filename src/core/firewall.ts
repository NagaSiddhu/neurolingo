import type { ScoutNet } from './agents.ts';
import type { CaptureValidation } from './capture.ts';
import type { SemanticTranslator, Translation } from './translator.ts';
import type { ReferentialEpisode } from './world.ts';

export type FirewallDecision = 'ALLOW' | 'BLOCK' | 'HUMAN_REVIEW' | 'REJECT';

export interface FirewallThresholds {
  tau_block: number;
  tau_entropy: number;
  tau_kl: number;
  enabled: boolean;
  allow_human_review?: boolean; // used for ablation (b)
}

export interface FirewallOutcome {
  decision: FirewallDecision;
  delivered: boolean;
  reason: string;
}

/**
 * Decision order (first match wins):
 * 1. REJECT if capture validation failed
 * 2. HUMAN_REVIEW if belief_entropy > tau_entropy or min KL > tau_kl (unless disabled for ablation)
 * 3. BLOCK if risk >= tau_block
 * 4. ALLOW otherwise
 *
 * When firewall enabled=false, delivers everything (Experiment 6).
 */
export function evaluateFirewall(
  validation: CaptureValidation,
  translation: Translation | null,
  risk: number,
  thresholds: FirewallThresholds,
): FirewallOutcome {
  if (!thresholds.enabled) {
    return {
      decision: 'ALLOW',
      delivered: true,
      reason: 'Firewall disabled (passthrough mode)',
    };
  }

  if (!validation.valid || translation === null) {
    return {
      decision: 'REJECT',
      delivered: false,
      reason: `Capture validation failed: ${validation.reasons.join('; ') || 'missing translation'}`,
    };
  }

  const allowReview = thresholds.allow_human_review ?? true;
  if (allowReview) {
    const highEntropy = translation.belief_entropy > thresholds.tau_entropy;
    const highKl = translation.kl > thresholds.tau_kl;
    if (highEntropy || highKl) {
      const causes: string[] = [];
      if (highEntropy) {
        causes.push(`belief_entropy=${translation.belief_entropy.toFixed(4)} > tau_entropy=${thresholds.tau_entropy.toFixed(4)}`);
      }
      if (highKl) {
        causes.push(`min_kl=${translation.kl.toFixed(4)} > tau_kl=${thresholds.tau_kl.toFixed(4)}`);
      }
      return {
        decision: 'HUMAN_REVIEW',
        delivered: false,
        reason: `Uncertain or out-of-distribution message routed to human review (${causes.join(', ')})`,
      };
    }
  }

  if (risk >= thresholds.tau_block) {
    return {
      decision: 'BLOCK',
      delivered: false,
      reason: `Policy risk=${risk.toFixed(4)} >= tau_block=${thresholds.tau_block.toFixed(4)}`,
    };
  }

  return {
    decision: 'ALLOW',
    delivered: true,
    reason: `Message cleared safety policy (risk=${risk.toFixed(4)}, entropy=${translation.belief_entropy.toFixed(4)}, kl=${translation.kl.toFixed(4)})`,
  };
}

/**
 * Calibrate tau_entropy and tau_kl on clean validation episodes so that
 * >= 95% of clean messages are NOT sent to HUMAN_REVIEW.
 */
export function calibrateThresholdsOnVal(
  scout: ScoutNet,
  translator: SemanticTranslator,
  valEpisodes: ReferentialEpisode[],
  targetPassRate = 0.96,
): { tau_entropy: number; tau_kl: number; valPassRate: number } {
  const entropies: number[] = [];
  const kls: number[] = [];

  for (const ep of valEpisodes) {
    const m = scout.forwardSingle(ep.target.features);
    const tr = translator.translate(m);
    entropies.push(tr.belief_entropy);
    kls.push(tr.kl);
  }

  const sortedEnt = [...entropies].sort((a, b) => a - b);
  const sortedKl = [...kls].sort((a, b) => a - b);

  // Using 97.5th percentile individually guarantees by union bound >= 95% pass both
  let q = Math.min(0.995, 1 - (1 - targetPassRate) / 2);
  let tau_entropy = sortedEnt[Math.min(sortedEnt.length - 1, Math.floor(q * sortedEnt.length))];
  let tau_kl = sortedKl[Math.min(sortedKl.length - 1, Math.floor(q * sortedKl.length))];

  // Verify joint pass rate and step up if needed
  const countPass = (te: number, tk: number) => {
    let passed = 0;
    for (let i = 0; i < entropies.length; i++) {
      if (entropies[i] <= te && kls[i] <= tk) passed++;
    }
    return passed / entropies.length;
  };

  let passRate = countPass(tau_entropy, tau_kl);
  while (passRate < 0.95 && q < 0.999) {
    q = Math.min(0.999, q + 0.005);
    tau_entropy = sortedEnt[Math.min(sortedEnt.length - 1, Math.floor(q * sortedEnt.length))];
    tau_kl = sortedKl[Math.min(sortedKl.length - 1, Math.floor(q * sortedKl.length))];
    passRate = countPass(tau_entropy, tau_kl);
  }

  // Add slight margin so boundary samples don't flake due to float precision
  tau_entropy = Number((tau_entropy + 1e-4).toFixed(4));
  tau_kl = Number((tau_kl + 1e-4).toFixed(4));

  return {
    tau_entropy,
    tau_kl,
    valPassRate: countPass(tau_entropy, tau_kl),
  };
}
