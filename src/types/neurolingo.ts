export type FirewallDecision = 'ALLOW' | 'BLOCK' | 'HUMAN_REVIEW' | 'REJECT';

export type Direction = 'N' | 'NE' | 'E' | 'SE' | 'S' | 'SW' | 'W' | 'NW';
export type Distance = 'near' | 'mid' | 'far';
export type ObjectType = 'survivor' | 'vehicle' | 'building';

export interface SemanticAttributes {
  direction: Direction;
  distance: Distance;
  object: ObjectType;
  restricted: boolean;
}

export interface PolicyRule {
  direction?: Direction;
  distance?: Distance;
  object?: ObjectType;
  restricted?: boolean;
}

export interface TopTranslationCandidate {
  sentence: string;
  attributes: SemanticAttributes;
  kl: number;
  confidence: number;
}

export interface Translation {
  sentence: string;
  attributes: SemanticAttributes;
  kl: number;
  confidence: number;
  top3: TopTranslationCandidate[];
  belief_entropy: number;
  belief: [number[], number[], number[], number[]];
}

export interface RescuerAction {
  choice: number;
  probs: number[];
  correct?: boolean;
  candidates?: { attrs: SemanticAttributes; features: number[] }[];
  trueIndex?: number;
}

export type ReviewAction = 'allow' | 'reject' | 'approve' | 'deny';

export interface MessageRecord {
  id: string;
  ts: string;
  sender: string;
  receiver: string;
  vector: number[];
  model_version: string;
  true_attrs: SemanticAttributes | null;
  translation: Translation | null;
  risk: number;
  decision: FirewallDecision;
  reason: string;
  delivered: boolean;
  latency_ms: number;
  review_status: 'pending' | 'approved' | 'denied' | 'rejected' | null;
  rescuer_action: RescuerAction | null;
}

export interface PipelineResponse {
  captured: {
    id: string;
    timestamp: string;
    sender: string;
    receiver: string;
    vector: number[];
    model_version: string;
    true_target: SemanticAttributes | null;
  };
  translation: Translation | null;
  risk: number;
  decision: FirewallDecision;
  reason: string;
  delivered: boolean;
  latency_ms: number;
  rescuer_action: RescuerAction | null;
}

export interface OverviewStats {
  total: number;
  allowed: number;
  blocked: number;
  review: number;
  rejected: number;
  mean_latency_ms: number;
  pending_reviews: number;
}

export interface PolicyState {
  rules: PolicyRule[];
  tau_block: number;
  tau_entropy: number;
  tau_kl: number;
  enabled: boolean;
  updated_at: string;
}

export interface HealthResponse {
  status: string;
  model_version: string;
  checkpoint_loaded: boolean;
  db_ok: boolean;
}

export interface ExperimentsResults {
  exp_01_normal_comm: {
    k_candidates: number;
    target: number;
    mean_accuracy: number;
    std_accuracy: number;
    per_seed: { seed: number; comm_accuracy: number }[];
  } | null;
  exp_02_random_baseline: {
    k_candidates: number;
    target: number;
    mean_accuracy: number;
    std_accuracy: number;
  } | null;
  exp_03_translation_methods: {
    kl_matching: { mean: number; std: number; mean_kl: number };
    direct_centroid: { mean: number; std: number };
    random: { mean: number; std: number };
  } | null;
  exp_04_attribute_accuracy: {
    target: number;
    direction: { mean: number; std: number };
    distance: { mean: number; std: number };
    object: { mean: number; std: number };
    restricted: { mean: number; std: number };
  } | null;
  exp_05_comm_disabled: {
    normal: { mean: number; std: number };
    zero_message: { mean: number; std: number };
    shuffled_message: { mean: number; std: number };
  } | null;
  exp_06_firewall_eval: {
    firewall_on: {
      unsafe_delivery_rate: { mean: number; std: number };
      unsafe_recall: { mean: number; std: number };
      false_block_rate: { mean: number; std: number };
    };
    firewall_off: {
      unsafe_delivery_rate: { mean: number; std: number };
    };
    roc_auc: number;
    roc_curve: { threshold: number; fpr: number; tpr: number }[];
  } | null;
  exp_07_corrupted_messages: {
    target: number;
    overall_not_allowed_rate: { mean: number; std: number };
    per_seed: {
      seed: number;
      overall_not_allowed_rate: number;
      per_category: Record<string, { total: number; not_allowed: number; rate: number }>;
    }[];
  } | null;
  ablations: {
    variants: {
      name: string;
      comm_accuracy: number;
      noisy_channel_acc: number;
      unsafe_recall: number;
      false_block_rate: number;
      ood_caught_rate: number;
    }[];
  } | null;
  rigor_metrics: {
    intervention_test: {
      total: number;
      translator_switch_rate: number;
      rescuer_switch_rate: number;
      joint_agreement_rate: number;
    };
    round_trip_test: {
      vocab_size: number;
      exact_sentence_agreement: number;
      attribute_agreement: Record<string, number>;
    };
    calibration: {
      ece: number;
      bins: {
        binIndex: number;
        binStart: number;
        binEnd: number;
        meanConfidence: number;
        accuracy: number;
        count: number;
      }[];
    };
    latency_ms: {
      p50: number;
      p95: number;
      target_p95: number;
    };
  } | null;
  adversarial_deceptive_scout: {
    before_adversarial_training: { deceptive_comm_acc: number; firewall_miss_rate: number };
    after_adversarial_training: { deceptive_comm_acc: number; firewall_miss_rate: number };
  } | null;
  scale_up: {
    results: { k_candidates: number; comm_accuracy: number; kl_translation_accuracy: number }[];
  } | null;
  train_seed0: {
    bestEpoch: number;
    bestValAcc: number;
    testAcc: number;
    history: { epoch: number; trainLoss: number; trainAcc: number; valLoss: number; valAcc: number }[];
  } | null;
}
