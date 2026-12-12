import fs from 'node:fs';
import path from 'node:path';
import type { Direction, Distance, ObjectType } from './world.ts';

export interface PolicyRule {
  direction?: Direction;
  distance?: Distance;
  object?: ObjectType;
  restricted?: boolean;
}

export interface NeuroLingoConfig {
  seed: number;
  task: {
    k_candidates: number;
    p_restricted: number;
    n_train: number;
    n_val: number;
    n_test: number;
  };
  agents: {
    hidden: [number, number];
    msg_dim: number;
    lr: number;
    batch_size: number;
    epochs: number;
    msg_noise: number;
  };
  translator: {
    epsilon: number;
    temperature: number;
    probe_hidden: number;
  };
  firewall: {
    tau_block: number;
    tau_entropy: number | null;
    tau_kl: number | null;
    enabled: boolean;
    model_version: string;
  };
  policy: {
    rules: PolicyRule[];
  };
  eval: {
    seeds: number[];
  };
}

export const DEFAULT_CONFIG: NeuroLingoConfig = {
  seed: 0,
  task: {
    k_candidates: 4,
    p_restricted: 0.2,
    n_train: 40000,
    n_val: 5000,
    n_test: 5000,
  },
  agents: {
    hidden: [64, 32],
    msg_dim: 8,
    lr: 0.001,
    batch_size: 128,
    epochs: 40,
    msg_noise: 0.05,
  },
  translator: {
    epsilon: 0.02,
    temperature: 1.0,
    probe_hidden: 64,
  },
  firewall: {
    tau_block: 0.5,
    tau_entropy: null,
    tau_kl: null,
    enabled: true,
    model_version: 'v1',
  },
  policy: {
    rules: [{ restricted: true }],
  },
  eval: {
    seeds: [0, 1, 2, 3, 4],
  },
};

function parseScalar(raw: string): unknown {
  const s = raw.trim();
  if (s === 'null' || s === '~') return null;
  if (s === 'true') return true;
  if (s === 'false') return false;
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1);
  }
  if (s.startsWith('[') && s.endsWith(']')) {
    const inner = s.slice(1, -1).trim();
    if (!inner) return [];
    return inner.split(',').map((item) => parseScalar(item));
  }
  const num = Number(s);
  if (!Number.isNaN(num) && s !== '') return num;
  return s;
}

export function loadConfig(configPath = path.resolve(process.cwd(), 'config/default.yaml')): NeuroLingoConfig {
  if (!fs.existsSync(configPath)) {
    return structuredClone(DEFAULT_CONFIG);
  }
  const raw = fs.readFileSync(configPath, 'utf-8');
  const lines = raw.split(/\r?\n/);
  const result = structuredClone(DEFAULT_CONFIG) as unknown as Record<string, unknown>;
  let currentSection: string | null = null;
  let inRulesList = false;

  for (const line of lines) {
    if (!line.trim() || line.trim().startsWith('#')) continue;
    const indent = line.search(/\S/);
    const trimmed = line.trim();

    if (indent === 0) {
      inRulesList = false;
      const colonIdx = trimmed.indexOf(':');
      if (colonIdx === -1) continue;
      const key = trimmed.slice(0, colonIdx).trim();
      const val = trimmed.slice(colonIdx + 1).trim();
      if (val === '') {
        currentSection = key;
        if (typeof result[key] !== 'object' || result[key] === null) {
          result[key] = {};
        }
      } else {
        currentSection = null;
        result[key] = parseScalar(val);
      }
    } else if (currentSection) {
      const sectionObj = result[currentSection] as Record<string, unknown>;
      if (trimmed.startsWith('- ')) {
        if (inRulesList && Array.isArray(sectionObj.rules)) {
          let itemStr = trimmed.slice(2).trim();
          if (itemStr.startsWith('{') && itemStr.endsWith('}')) {
            itemStr = itemStr.slice(1, -1).trim();
          }
          const ruleObj: Record<string, unknown> = {};
          for (const part of itemStr.split(',')) {
            const p = part.trim();
            if (!p) continue;
            const colonIdx = p.indexOf(':');
            if (colonIdx !== -1) {
              const k = p.slice(0, colonIdx).trim();
              const v = parseScalar(p.slice(colonIdx + 1));
              ruleObj[k] = v;
            }
          }
          if (Object.keys(ruleObj).length > 0) {
            sectionObj.rules.push(ruleObj);
          }
        }
        continue;
      }
      const colonIdx = trimmed.indexOf(':');
      if (colonIdx === -1) continue;
      const key = trimmed.slice(0, colonIdx).trim();
      const val = trimmed.slice(colonIdx + 1).trim();
      if (key === 'rules' && val === '') {
        sectionObj.rules = [];
        inRulesList = true;
      } else {
        inRulesList = false;
        sectionObj[key] = parseScalar(val);
      }
    }
  }

  return result as unknown as NeuroLingoConfig;
}

export function saveConfig(config: NeuroLingoConfig, configPath = path.resolve(process.cwd(), 'config/default.yaml')): void {
  const formatVal = (v: unknown): string => {
    if (v === null) return 'null';
    if (Array.isArray(v)) return `[${v.map((x) => formatVal(x)).join(', ')}]`;
    return String(v);
  };
  const rulesYaml =
    config.policy.rules.length === 0
      ? '  rules: []'
      : [
          '  rules:',
          ...config.policy.rules.map((r) => {
            const entries = Object.entries(r);
            return `    - ${entries.map(([k, v]) => `${k}: ${formatVal(v)}`).join(', ')}`;
          }),
        ].join('\n');

  const yaml = [
    `seed: ${config.seed}`,
    'task:',
    `  k_candidates: ${config.task.k_candidates}`,
    `  p_restricted: ${config.task.p_restricted}`,
    `  n_train: ${config.task.n_train}`,
    `  n_val: ${config.task.n_val}`,
    `  n_test: ${config.task.n_test}`,
    'agents:',
    `  hidden: ${formatVal(config.agents.hidden)}`,
    `  msg_dim: ${config.agents.msg_dim}`,
    `  lr: ${config.agents.lr}`,
    `  batch_size: ${config.agents.batch_size}`,
    `  epochs: ${config.agents.epochs}`,
    `  msg_noise: ${config.agents.msg_noise}`,
    'translator:',
    `  epsilon: ${config.translator.epsilon}`,
    `  temperature: ${config.translator.temperature}`,
    `  probe_hidden: ${config.translator.probe_hidden}`,
    'firewall:',
    `  tau_block: ${config.firewall.tau_block}`,
    `  tau_entropy: ${formatVal(config.firewall.tau_entropy)}`,
    `  tau_kl: ${formatVal(config.firewall.tau_kl)}`,
    `  enabled: ${config.firewall.enabled}`,
    `  model_version: ${config.firewall.model_version}`,
    'policy:',
    rulesYaml,
    'eval:',
    `  seeds: ${formatVal(config.eval.seeds)}`,
    '',
  ].join('\n');

  fs.mkdirSync(path.dirname(configPath), { recursive: true });
  fs.writeFileSync(configPath, yaml, 'utf-8');
}
