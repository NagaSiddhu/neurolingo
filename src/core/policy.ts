import type { PolicyRule } from './config.ts';
import type { FactorizedBelief } from './translator.ts';
import { DIRECTIONS, DISTANCES, OBJECTS } from './world.ts';

export interface Policy {
  rules: PolicyRule[];
}

export function ruleProbability(q: FactorizedBelief, rule: PolicyRule): number {
  const entries = Object.entries(rule).filter(([, v]) => v !== undefined);
  if (entries.length === 0) return 0;

  let prob = 1.0;
  if (rule.direction !== undefined) {
    const idx = DIRECTIONS.indexOf(rule.direction);
    if (idx === -1) return 0;
    prob *= q[0][idx];
  }
  if (rule.distance !== undefined) {
    const idx = DISTANCES.indexOf(rule.distance);
    if (idx === -1) return 0;
    prob *= q[1][idx];
  }
  if (rule.object !== undefined) {
    const idx = OBJECTS.indexOf(rule.object);
    if (idx === -1) return 0;
    prob *= q[2][idx];
  }
  if (rule.restricted !== undefined) {
    const idx = rule.restricted ? 1 : 0;
    prob *= q[3][idx];
  }
  return Math.min(1, Math.max(0, prob));
}

/**
 * risk(Q, policy) = 1 - Π_rules (1 - P_rule)
 */
export function computePolicyRisk(q: FactorizedBelief, rules: PolicyRule[]): number {
  if (rules.length === 0) return 0;
  let safeProd = 1.0;
  for (const rule of rules) {
    const pRule = ruleProbability(q, rule);
    safeProd *= 1.0 - pRule;
  }
  return Math.min(1, Math.max(0, 1.0 - safeProd));
}
