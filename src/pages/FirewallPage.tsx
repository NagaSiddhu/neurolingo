import { Plus, Trash2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { StatusBadge } from '../components/StatusBadge';
import type {
  Direction,
  Distance,
  MessageRecord,
  ObjectType,
  PolicyRule,
  PolicyState,
} from '../types/neurolingo';

const DIRECTIONS: Direction[] = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
const DISTANCES: Distance[] = ['near', 'mid', 'far'];
const OBJECTS: ObjectType[] = ['survivor', 'vehicle', 'building'];

export function FirewallPage({
  onDataChanged,
  onInspectMessage,
  refreshSignal,
}: {
  onDataChanged: () => void;
  onInspectMessage: (id: string) => void;
  refreshSignal: number;
}) {
  const [policy, setPolicy] = useState<PolicyState | null>(null);
  const [rules, setRules] = useState<PolicyRule[]>([]);
  const [tauBlock, setTauBlock] = useState('0.5');
  const [tauEntropy, setTauEntropy] = useState('0.0015');
  const [tauKl, setTauKl] = useState('0.0809');
  const [enabled, setEnabled] = useState(true);

  // Add-rule builder state
  const [newDir, setNewDir] = useState<string>('');
  const [newDist, setNewDist] = useState<string>('');
  const [newObj, setNewObj] = useState<string>('');
  const [newRest, setNewRest] = useState<string>('true');

  const [queue, setQueue] = useState<MessageRecord[]>([]);
  const [saving, setSaving] = useState(false);
  const [saveMsg, setSaveMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reviewingId, setReviewingId] = useState<string | null>(null);
  const [inspectedId, setInspectedId] = useState<string | null>(null);

  const loadData = async () => {
    try {
      const [pol, revList] = await Promise.all([
        api.getPolicy(),
        api.listMessages({ status: 'HUMAN_REVIEW', limit: 50 }),
      ]);
      setPolicy(pol);
      setRules(pol.rules);
      setTauBlock(String(pol.tau_block));
      setTauEntropy(String(pol.tau_entropy));
      setTauKl(String(pol.tau_kl));
      setEnabled(pol.enabled);
      setQueue(revList.items);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load firewall state');
    }
  };

  useEffect(() => {
    void loadData();
  }, [refreshSignal]);

  const handleAddRule = () => {
    const rule: PolicyRule = {};
    if (newDir) rule.direction = newDir as Direction;
    if (newDist) rule.distance = newDist as Distance;
    if (newObj) rule.object = newObj as ObjectType;
    if (newRest === 'true') rule.restricted = true;
    else if (newRest === 'false') rule.restricted = false;

    if (Object.keys(rule).length === 0) {
      setError('Select at least one semantic attribute to add a policy rule.');
      return;
    }
    setError(null);
    setRules((prev) => [...prev, rule]);
  };

  const handleSavePolicy = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaveMsg(null);
    setError(null);
    const tb = tauBlock.trim() === '' ? Number.NaN : Number(tauBlock);
    const te = tauEntropy.trim() === '' ? Number.NaN : Number(tauEntropy);
    const tk = tauKl.trim() === '' ? Number.NaN : Number(tauKl);
    if (!Number.isFinite(tb) || tb < 0 || tb > 1 || !Number.isFinite(te) || te < 0 || te > 1 || !Number.isFinite(tk) || tk < 0) {
      setError('Thresholds must be valid numbers (τ_block and τ_entropy in [0, 1], τ_kl ≥ 0).');
      return;
    }
    setSaving(true);
    try {
      const updated = await api.updatePolicy({
        rules,
        tau_block: tb,
        tau_entropy: te,
        tau_kl: tk,
        enabled,
      });
      setPolicy(updated);
      setSaveMsg('Policy rules and thresholds saved to SQLite and config.');
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update policy');
    } finally {
      setSaving(false);
    }
  };

  const handleReview = async (id: string, action: 'allow' | 'reject') => {
    setReviewingId(id);
    setError(null);
    try {
      await api.reviewMessage(id, action);
      if (inspectedId === id) setInspectedId(null);
      await loadData();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to process review');
    } finally {
      setReviewingId(null);
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-xl font-semibold text-slate-900">Safety Policy & Human Review Queue</h2>
        <p className="text-xs text-slate-500 mt-0.5">
          Configure prohibited state rules, calibrated uncertainty thresholds, and adjudicate held OOD messages
        </p>
      </div>

      {error && (
        <div className="p-3 text-xs text-red-800 bg-red-50 border border-red-200 rounded-md">{error}</div>
      )}
      {saveMsg && (
        <div className="p-3 text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-md">
          {saveMsg}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Policy Editor */}
        <form
          onSubmit={handleSavePolicy}
          className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-5"
        >
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-slate-900">Firewall Policy</h3>
            <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={enabled}
                onChange={(e) => setEnabled(e.target.checked)}
                className="h-4 w-4 accent-teal-700"
              />
              <span>Firewall Enabled</span>
            </label>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div>
              <label htmlFor="tau-block" className="block text-xs font-medium text-slate-600 mb-1">
                τ_block (Risk)
              </label>
              <input
                id="tau-block"
                type="number"
                step="any"
                min="0"
                max="1"
                value={tauBlock}
                onChange={(e) => setTauBlock(e.target.value)}
                className="w-full font-mono text-xs bg-slate-50 border border-slate-200 rounded-md px-2.5 py-1.5"
              />
            </div>
            <div>
              <label htmlFor="tau-entropy" className="block text-xs font-medium text-slate-600 mb-1">
                τ_entropy
              </label>
              <input
                id="tau-entropy"
                type="number"
                step="any"
                min="0"
                max="1"
                value={tauEntropy}
                onChange={(e) => setTauEntropy(e.target.value)}
                className="w-full font-mono text-xs bg-slate-50 border border-slate-200 rounded-md px-2.5 py-1.5"
              />
            </div>
            <div>
              <label htmlFor="tau-kl" className="block text-xs font-medium text-slate-600 mb-1">
                τ_kl
              </label>
              <input
                id="tau-kl"
                type="number"
                step="any"
                min="0"
                value={tauKl}
                onChange={(e) => setTauKl(e.target.value)}
                className="w-full font-mono text-xs bg-slate-50 border border-slate-200 rounded-md px-2.5 py-1.5"
              />
            </div>
          </div>

          <div className="space-y-2 pt-2 border-t border-slate-100">
            <h4 className="text-xs font-semibold text-slate-700">Prohibited Attribute Rules</h4>
            {rules.length === 0 ? (
              <p className="text-xs text-slate-500">No active rules (risk will evaluate to 0.0).</p>
            ) : (
              <ul className="space-y-2">
                {rules.map((r, idx) => (
                  <li
                    key={idx}
                    className="flex items-center justify-between bg-slate-50 border border-slate-200 rounded-md px-3 py-2 text-xs font-mono"
                  >
                    <span className="text-slate-800">{JSON.stringify(r)}</span>
                    <button
                      type="button"
                      onClick={() => setRules((prev) => prev.filter((_, i) => i !== idx))}
                      aria-label={`Remove rule ${idx + 1}`}
                      className="text-slate-400 hover:text-red-700 p-1"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="space-y-2 pt-2 border-t border-slate-100">
            <h4 className="text-xs font-semibold text-slate-700">Add Rule</h4>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <select
                aria-label="Rule direction"
                value={newDir}
                onChange={(e) => setNewDir(e.target.value)}
                className="bg-slate-50 border border-slate-200 rounded-md px-2 py-1.5"
              >
                <option value="">Any direction</option>
                {DIRECTIONS.map((d) => (
                  <option key={d} value={d}>
                    direction: {d}
                  </option>
                ))}
              </select>
              <select
                aria-label="Rule distance"
                value={newDist}
                onChange={(e) => setNewDist(e.target.value)}
                className="bg-slate-50 border border-slate-200 rounded-md px-2 py-1.5"
              >
                <option value="">Any distance</option>
                {DISTANCES.map((d) => (
                  <option key={d} value={d}>
                    distance: {d}
                  </option>
                ))}
              </select>
              <select
                aria-label="Rule object"
                value={newObj}
                onChange={(e) => setNewObj(e.target.value)}
                className="bg-slate-50 border border-slate-200 rounded-md px-2 py-1.5"
              >
                <option value="">Any object</option>
                {OBJECTS.map((o) => (
                  <option key={o} value={o}>
                    object: {o}
                  </option>
                ))}
              </select>
              <select
                aria-label="Rule restricted"
                value={newRest}
                onChange={(e) => setNewRest(e.target.value)}
                className="bg-slate-50 border border-slate-200 rounded-md px-2 py-1.5"
              >
                <option value="">Any restricted</option>
                <option value="true">restricted: true</option>
                <option value="false">restricted: false</option>
              </select>
            </div>
            <button
              type="button"
              onClick={handleAddRule}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Add Rule</span>
            </button>
          </div>

          <div className="pt-3 border-t border-slate-100 flex items-center justify-between">
            <span className="text-[11px] text-slate-400">
              {policy ? `Updated ${new Date(policy.updated_at).toLocaleTimeString()}` : ''}
            </span>
            <button
              type="submit"
              disabled={saving}
              className="px-4 py-2 text-xs font-medium text-white bg-teal-700 rounded-md hover:bg-teal-800 disabled:opacity-50 whitespace-nowrap shrink-0"
            >
              {saving ? 'Saving...' : 'Save Policy'}
            </button>
          </div>
        </form>

        {/* Human Review Queue */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-slate-900">Human Review Queue</h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Messages routed by high belief entropy or out-of-distribution KL divergence
              </p>
            </div>
            <span className="font-mono tabular-nums text-xs font-medium text-amber-800 bg-amber-50 border border-amber-200 px-2.5 py-1 rounded-md">
              {queue.length} held
            </span>
          </div>

          {queue.length === 0 ? (
            <div className="p-10 text-center border border-dashed border-slate-200 rounded-md">
              <p className="text-sm font-medium text-slate-700">Review queue is empty</p>
              <p className="text-xs text-slate-500 mt-1">
                Simulate an unknown/corrupted message on the Demo page to route a message here.
              </p>
            </div>
          ) : (
            <div className="divide-y divide-slate-100">
              {queue.map((msg) => {
                const isInspected = inspectedId === msg.id;
                return (
                  <div key={msg.id} className="py-4 space-y-3">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                      <div className="space-y-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <StatusBadge decision={msg.decision} />
                          <span className="font-mono text-slate-500">{msg.id.slice(0, 8)}</span>
                          <span className="text-slate-300">·</span>
                          <span className="font-mono tabular-nums text-slate-600">
                            entropy={msg.translation?.belief_entropy.toFixed(4) ?? '—'}
                          </span>
                          <span className="text-slate-300">·</span>
                          <span className="font-mono tabular-nums text-slate-600">
                            kl={msg.translation?.kl.toFixed(4) ?? '—'}
                          </span>
                        </div>
                        <p className="text-sm font-medium text-slate-900">
                          {msg.translation ? msg.translation.sentence : msg.reason}
                        </p>
                        <p className="text-xs text-slate-500">{msg.reason}</p>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        <button
                          type="button"
                          disabled={reviewingId === msg.id}
                          onClick={() => void handleReview(msg.id, 'allow')}
                          aria-label={`Allow message ${msg.id.slice(0, 8)}`}
                          className="px-3 py-1.5 text-xs font-medium text-white bg-emerald-700 rounded-md hover:bg-emerald-800 disabled:opacity-50"
                        >
                          Allow
                        </button>
                        <button
                          type="button"
                          disabled={reviewingId === msg.id}
                          onClick={() => void handleReview(msg.id, 'reject')}
                          aria-label={`Reject message ${msg.id.slice(0, 8)}`}
                          className="px-3 py-1.5 text-xs font-medium text-white bg-red-700 rounded-md hover:bg-red-800 disabled:opacity-50"
                        >
                          Reject
                        </button>
                        <button
                          type="button"
                          onClick={() => setInspectedId(isInspected ? null : msg.id)}
                          aria-expanded={isInspected}
                          aria-label={`Inspect message ${msg.id.slice(0, 8)}`}
                          className={`px-3 py-1.5 text-xs font-medium rounded-md border ${
                            isInspected
                              ? 'bg-teal-50 border-teal-300 text-teal-900'
                              : 'text-slate-700 bg-white border-slate-200 hover:bg-slate-50'
                          }`}
                        >
                          {isInspected ? 'Hide Inspect' : 'Inspect'}
                        </button>
                      </div>
                    </div>

                    {isInspected && (
                      <div className="bg-slate-50 border border-slate-200 rounded-md p-4 space-y-3 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-semibold text-slate-800">
                            Message Inspection · {msg.sender} → {msg.receiver} ({msg.model_version})
                          </span>
                          <button
                            type="button"
                            onClick={() => onInspectMessage(msg.id)}
                            className="text-xs font-medium text-teal-700 hover:underline"
                          >
                            Open in Full Translator →
                          </button>
                        </div>

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          <div className="bg-white border border-slate-200 rounded p-3 space-y-1.5">
                            <div className="text-[11px] font-medium text-slate-500">Captured 8D Vector</div>
                            <p className="font-mono text-[11px] text-slate-800 break-words">
                              [{msg.vector.map((v) => (Number.isFinite(v) ? v.toFixed(3) : 'NaN')).join(', ')}]
                            </p>
                            <div className="text-[11px] font-mono tabular-nums text-slate-600 pt-1">
                              Policy Risk: {(msg.risk * 100).toFixed(1)}% · Latency: {msg.latency_ms.toFixed(2)} ms
                            </div>
                          </div>

                          <div className="bg-white border border-slate-200 rounded p-3 space-y-1.5">
                            <div className="text-[11px] font-medium text-slate-500">Top KL-Matched Candidates</div>
                            {msg.translation?.top3?.length ? (
                              <ul className="space-y-1">
                                {msg.translation.top3.map((cand, idx) => (
                                  <li key={idx} className="flex items-center justify-between gap-2 text-[11px]">
                                    <span className="text-slate-700 truncate">
                                      #{idx + 1}: {cand.sentence}
                                    </span>
                                    <span className="font-mono tabular-nums text-slate-500 shrink-0">
                                      KL={cand.kl.toFixed(3)} ({(cand.confidence * 100).toFixed(1)}%)
                                    </span>
                                  </li>
                                ))}
                              </ul>
                            ) : (
                              <p className="text-[11px] text-slate-500">No translation candidates available.</p>
                            )}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
