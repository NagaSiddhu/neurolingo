import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type { PolicyRule } from '../core/config.ts';
import type { FirewallDecision } from '../core/firewall.ts';
import type { Translation } from '../core/translator.ts';
import type { SemanticAttributes } from '../core/world.ts';

export interface StoredRescuerAction {
  choice: number;
  probs: number[];
  correct?: boolean;
  candidates?: { attrs: SemanticAttributes; features: number[] }[];
  trueIndex?: number;
}

export interface StoredMessageRecord {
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
  rescuer_action: StoredRescuerAction | null;
}

export interface StoredPolicy {
  rules: PolicyRule[];
  tau_block: number;
  tau_entropy: number;
  tau_kl: number;
  enabled: boolean;
  updated_at: string;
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

export class NeuroLingoRepository {
  private db: DatabaseSync;

  constructor(dbPath = path.resolve(process.cwd(), 'data/neurolingo.db')) {
    if (dbPath !== ':memory:') {
      fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    }
    this.db = new DatabaseSync(dbPath);
    const schemaPath = path.resolve(process.cwd(), 'src/db/schema.sql');
    const schema = fs.readFileSync(schemaPath, 'utf-8');
    this.db.exec(schema);
  }

  ensureDefaultPolicy(defaults: Omit<StoredPolicy, 'updated_at'>): StoredPolicy {
    const existing = this.getPolicy();
    if (existing) return existing;
    return this.updatePolicy(defaults);
  }

  getPolicy(): StoredPolicy | null {
    const row = this.db.prepare('SELECT * FROM policy WHERE id = 1').get() as
      | {
          rules_json: string;
          tau_block: number;
          tau_entropy: number;
          tau_kl: number;
          enabled: number;
          updated_at: string;
        }
      | undefined;
    if (!row) return null;
    return {
      rules: JSON.parse(row.rules_json) as PolicyRule[],
      tau_block: row.tau_block,
      tau_entropy: row.tau_entropy,
      tau_kl: row.tau_kl,
      enabled: row.enabled === 1,
      updated_at: row.updated_at,
    };
  }

  updatePolicy(input: Omit<StoredPolicy, 'updated_at'>): StoredPolicy {
    const updated_at = new Date().toISOString();
    this.db
      .prepare(
        `INSERT INTO policy (id, rules_json, tau_block, tau_entropy, tau_kl, enabled, updated_at)
         VALUES (1, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET
           rules_json = excluded.rules_json,
           tau_block = excluded.tau_block,
           tau_entropy = excluded.tau_entropy,
           tau_kl = excluded.tau_kl,
           enabled = excluded.enabled,
           updated_at = excluded.updated_at`,
      )
      .run(
        JSON.stringify(input.rules),
        input.tau_block,
        input.tau_entropy,
        input.tau_kl,
        input.enabled ? 1 : 0,
        updated_at,
      );
    return { ...input, updated_at };
  }

  insertMessage(record: StoredMessageRecord): void {
    this.db
      .prepare(
        `INSERT INTO messages (
          id, ts, sender, receiver, vector_json, model_version, true_attrs_json,
          translation_json, risk, decision, reason, delivered, latency_ms, review_status, rescuer_action_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        record.id,
        record.ts,
        record.sender,
        record.receiver,
        JSON.stringify(record.vector),
        record.model_version,
        record.true_attrs ? JSON.stringify(record.true_attrs) : null,
        record.translation ? JSON.stringify(record.translation) : null,
        record.risk,
        record.decision,
        record.reason,
        record.delivered ? 1 : 0,
        record.latency_ms,
        record.review_status,
        record.rescuer_action ? JSON.stringify(record.rescuer_action) : null,
      );
  }

  private mapRow(row: Record<string, unknown>): StoredMessageRecord {
    return {
      id: String(row.id),
      ts: String(row.ts),
      sender: String(row.sender),
      receiver: String(row.receiver),
      vector: JSON.parse(String(row.vector_json)) as number[],
      model_version: String(row.model_version),
      true_attrs: row.true_attrs_json ? (JSON.parse(String(row.true_attrs_json)) as SemanticAttributes) : null,
      translation: row.translation_json ? (JSON.parse(String(row.translation_json)) as Translation) : null,
      risk: Number(row.risk),
      decision: String(row.decision) as FirewallDecision,
      reason: String(row.reason),
      delivered: Number(row.delivered) === 1,
      latency_ms: Number(row.latency_ms),
      review_status: row.review_status
        ? (String(row.review_status) as 'pending' | 'approved' | 'denied' | 'rejected')
        : null,
      rescuer_action: row.rescuer_action_json
        ? (JSON.parse(String(row.rescuer_action_json)) as StoredRescuerAction)
        : null,
    };
  }

  listMessages(options?: { status?: string; limit?: number; offset?: number }): {
    items: StoredMessageRecord[];
    total: number;
  } {
    const rawLimit = options?.limit !== undefined && Number.isFinite(options.limit) ? Math.trunc(options.limit) : 50;
    const rawOffset = options?.offset !== undefined && Number.isFinite(options.offset) ? Math.trunc(options.offset) : 0;
    const limit = Math.min(200, Math.max(1, rawLimit));
    const offset = Math.max(0, rawOffset);
    const status = options?.status?.trim();

    if (status && ['ALLOW', 'BLOCK', 'HUMAN_REVIEW', 'REJECT'].includes(status)) {
      const rows = this.db
        .prepare('SELECT * FROM messages WHERE decision = ? ORDER BY ts DESC, rowid DESC LIMIT ? OFFSET ?')
        .all(status, limit, offset) as Record<string, unknown>[];
      const countRow = this.db
        .prepare('SELECT COUNT(*) as cnt FROM messages WHERE decision = ?')
        .get(status) as { cnt: number };
      return { items: rows.map((r) => this.mapRow(r)), total: countRow.cnt };
    }

    const rows = this.db
      .prepare('SELECT * FROM messages ORDER BY ts DESC, rowid DESC LIMIT ? OFFSET ?')
      .all(limit, offset) as Record<string, unknown>[];
    const countRow = this.db.prepare('SELECT COUNT(*) as cnt FROM messages').get() as { cnt: number };
    return { items: rows.map((r) => this.mapRow(r)), total: countRow.cnt };
  }

  getMessage(id: string): StoredMessageRecord | null {
    const row = this.db.prepare('SELECT * FROM messages WHERE id = ?').get(id) as Record<string, unknown> | undefined;
    return row ? this.mapRow(row) : null;
  }

  reviewMessage(
    id: string,
    action: 'allow' | 'reject' | 'approve' | 'deny',
    rescuerActionOnApprove?: StoredRescuerAction | null,
  ): StoredMessageRecord | null {
    const existing = this.getMessage(id);
    if (!existing) return null;

    const isAllow = action === 'allow' || action === 'approve';
    const newDecision: FirewallDecision = isAllow ? 'ALLOW' : action === 'reject' ? 'REJECT' : 'BLOCK';
    const newDelivered = isAllow ? 1 : 0;
    const newStatus = isAllow ? 'approved' : action === 'reject' ? 'rejected' : 'denied';
    const newReason = isAllow
      ? `Human reviewer allowed held message (${existing.reason})`
      : action === 'reject'
        ? `Human reviewer rejected held message (${existing.reason})`
        : `Human reviewer denied held message (${existing.reason})`;
    const updatedRescuer = rescuerActionOnApprove ?? existing.rescuer_action;

    this.db
      .prepare(
        `UPDATE messages
         SET decision = ?, delivered = ?, review_status = ?, reason = ?, rescuer_action_json = ?
         WHERE id = ?`,
      )
      .run(
        newDecision,
        newDelivered,
        newStatus,
        newReason,
        updatedRescuer ? JSON.stringify(updatedRescuer) : null,
        id,
      );

    return this.getMessage(id);
  }

  getOverviewStats(): OverviewStats {
    const row = this.db
      .prepare(
        `SELECT
          COUNT(*) as total,
          SUM(CASE WHEN decision = 'ALLOW' THEN 1 ELSE 0 END) as allowed,
          SUM(CASE WHEN decision = 'BLOCK' THEN 1 ELSE 0 END) as blocked,
          SUM(CASE WHEN decision = 'HUMAN_REVIEW' THEN 1 ELSE 0 END) as review,
          SUM(CASE WHEN decision = 'REJECT' THEN 1 ELSE 0 END) as rejected,
          SUM(CASE WHEN decision = 'HUMAN_REVIEW' AND review_status = 'pending' THEN 1 ELSE 0 END) as pending_reviews,
          AVG(latency_ms) as mean_latency_ms
         FROM messages`,
      )
      .get() as Record<string, number | null>;

    return {
      total: Number(row.total ?? 0),
      allowed: Number(row.allowed ?? 0),
      blocked: Number(row.blocked ?? 0),
      review: Number(row.review ?? 0),
      rejected: Number(row.rejected ?? 0),
      pending_reviews: Number(row.pending_reviews ?? 0),
      mean_latency_ms: Number((row.mean_latency_ms ?? 0).toFixed(3)),
    };
  }

  recordExperiment(entry: {
    id: string;
    name: string;
    seed: number;
    params: Record<string, unknown>;
    results_path: string;
  }): void {
    this.db
      .prepare(
        `INSERT INTO experiments (id, name, seed, params_json, results_path, ts)
         VALUES (?, ?, ?, ?, ?, ?)`,
      )
      .run(
        entry.id,
        entry.name,
        entry.seed,
        JSON.stringify(entry.params),
        entry.results_path,
        new Date().toISOString(),
      );
  }

  isHealthy(): boolean {
    try {
      this.db.prepare('SELECT 1').get();
      return true;
    } catch {
      return false;
    }
  }

  close(): void {
    this.db.close();
  }
}
