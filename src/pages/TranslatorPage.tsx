import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { HorizontalBarChart } from '../components/Charts';
import { StatusBadge } from '../components/StatusBadge';
import type { MessageRecord } from '../types/neurolingo';

const DIRECTION_LABELS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
const DISTANCE_LABELS = ['near', 'mid', 'far'];
const OBJECT_LABELS = ['survivor', 'vehicle', 'building'];
const RESTRICTED_LABELS = ['safe (false)', 'restricted (true)'];

export function TranslatorPage({
  selectedMessageId,
  onSelectMessageId,
  onDataChanged,
}: {
  selectedMessageId: string | null;
  onSelectMessageId: (id: string) => void;
  onDataChanged?: () => void;
}) {
  const [messages, setMessages] = useState<MessageRecord[]>([]);
  const [active, setActive] = useState<MessageRecord | null>(null);
  const [rawVectorInput, setRawVectorInput] = useState('0.25, -0.41, 0.88, -0.12, 0.64, -0.77, 0.19, 0.05');
  const [modelVersionInput, setModelVersionInput] = useState('v1');
  const [processing, setProcessing] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadList = async (preferredId?: string | null) => {
    try {
      const res = await api.listMessages({ limit: 30 });
      setMessages(res.items);
      const targetId = preferredId ?? selectedMessageId ?? res.items[0]?.id ?? null;
      if (targetId) {
        const detail = await api.getMessage(targetId);
        setActive(detail);
        setRawVectorInput(detail.vector.map((v) => (Number.isFinite(v) ? v.toFixed(4) : 'NaN')).join(', '));
        setModelVersionInput(detail.model_version);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load messages');
    }
  };

  useEffect(() => {
    void loadList(selectedMessageId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedMessageId]);

  const handleProcessCustom = async (e: React.FormEvent) => {
    e.preventDefault();
    setProcessing(true);
    setError(null);
    try {
      const parts = rawVectorInput
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
      const vec = parts.map((p) => (p.toLowerCase() === 'nan' ? null : Number(p)));
      if (vec.some((v) => v !== null && Number.isNaN(v))) {
        throw new Error('Vector must contain comma-separated numeric values (or NaN)');
      }
      const res = await api.processVector({ vector: vec, model_version: modelVersionInput });
      await loadList(res.captured.id);
      onSelectMessageId(res.captured.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to process vector');
    } finally {
      setProcessing(false);
    }
  };

  const handleReviewActive = async (action: 'allow' | 'reject') => {
    if (!active) return;
    setReviewing(true);
    setError(null);
    try {
      const updated = await api.reviewMessage(active.id, action);
      setActive(updated);
      await loadList(updated.id);
      onDataChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to review message');
    } finally {
      setReviewing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Neuralese Semantic Translator</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Inspect raw 8-dim vectors, KL-divergence rankings across 144 templates, and normalized belief entropy
          </p>
        </div>

        <div className="w-full md:w-80">
          <label htmlFor="message-picker" className="block text-xs font-medium text-slate-600 mb-1">
            Select Captured Message
          </label>
          <select
            id="message-picker"
            value={active?.id ?? ''}
            onChange={(e) => onSelectMessageId(e.target.value)}
            className="w-full bg-white border border-slate-200 rounded-md px-3 py-2 text-xs text-slate-800 focus:outline-none focus:ring-2 focus:ring-teal-600"
          >
            {messages.length === 0 ? (
              <option value="">No captured messages yet</option>
            ) : (
              messages.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id.slice(0, 8)} · {m.decision} · {m.translation?.sentence.slice(0, 38) ?? 'Invalid'}
                </option>
              ))
            )}
          </select>
        </div>
      </div>

      {/* Custom Vector Probe Form */}
      <form onSubmit={handleProcessCustom} className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
        <div className="flex flex-col lg:flex-row lg:items-end gap-3">
          <div className="flex-1">
            <label htmlFor="raw-vector-input" className="block text-xs font-medium text-slate-700 mb-1">
              Test Raw 8D Neuralese Vector (comma-separated)
            </label>
            <input
              id="raw-vector-input"
              type="text"
              value={rawVectorInput}
              onChange={(e) => setRawVectorInput(e.target.value)}
              className="w-full font-mono text-xs bg-slate-50 border border-slate-200 rounded-md px-3 py-2 text-slate-900 focus:outline-none focus:ring-2 focus:ring-teal-600"
            />
          </div>
          <div className="w-full lg:w-36">
            <label htmlFor="model-version-input" className="block text-xs font-medium text-slate-700 mb-1">
              Model Version
            </label>
            <input
              id="model-version-input"
              type="text"
              value={modelVersionInput}
              onChange={(e) => setModelVersionInput(e.target.value)}
              className="w-full font-mono text-xs bg-slate-50 border border-slate-200 rounded-md px-3 py-2 text-slate-900 focus:outline-none focus:ring-2 focus:ring-teal-600"
            />
          </div>
          <button
            type="submit"
            disabled={processing}
            className="px-4 py-2 text-xs font-medium text-white bg-teal-700 rounded-md hover:bg-teal-800 disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            {processing ? 'Translating...' : 'Translate & Evaluate'}
          </button>
        </div>
        {error && <p className="text-xs text-red-700">{error}</p>}
      </form>

      {!active ? (
        <div className="bg-white border border-slate-200 rounded-lg p-10 text-center text-sm text-slate-500">
          Select a captured message or submit a vector above to inspect its semantic translation.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left: Vector & Uncertainty */}
          <div className="lg:col-span-5 space-y-6">
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">Captured Vector m ∈ [-1, 1]⁸</h3>
                <div className="flex items-center gap-2">
                  <StatusBadge decision={active.decision} />
                  {active.decision === 'HUMAN_REVIEW' && (
                    <>
                      <button
                        type="button"
                        disabled={reviewing}
                        onClick={() => void handleReviewActive('allow')}
                        className="px-2.5 py-1 text-xs font-medium text-white bg-emerald-700 rounded hover:bg-emerald-800 disabled:opacity-50"
                      >
                        Allow
                      </button>
                      <button
                        type="button"
                        disabled={reviewing}
                        onClick={() => void handleReviewActive('reject')}
                        className="px-2.5 py-1 text-xs font-medium text-white bg-red-700 rounded hover:bg-red-800 disabled:opacity-50"
                      >
                        Reject
                      </button>
                    </>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-4 gap-2">
                {active.vector.map((val, idx) => (
                  <div key={idx} className="bg-slate-50 border border-slate-200 rounded-md p-2 text-center">
                    <div className="text-[11px] text-slate-400 font-mono">d{idx}</div>
                    <div className="text-xs font-mono tabular-nums font-medium text-slate-900 mt-0.5">
                      {typeof val === 'number' && Number.isFinite(val) ? val.toFixed(3) : 'NaN'}
                    </div>
                  </div>
                ))}
              </div>

              <div className="pt-3 border-t border-slate-100 space-y-2 text-xs">
                <div className="flex justify-between">
                  <span className="text-slate-500">Belief Entropy (normalized)</span>
                  <span className="font-mono tabular-nums font-semibold text-slate-900">
                    {active.translation ? active.translation.belief_entropy.toFixed(4) : '—'}
                  </span>
                </div>
                <div className="h-2 w-full bg-slate-100 rounded-sm overflow-hidden">
                  <div
                    className="h-full bg-amber-500"
                    style={{ width: `${Math.min(100, (active.translation?.belief_entropy ?? 0) * 100)}%` }}
                  />
                </div>
                <div className="flex justify-between pt-1">
                  <span className="text-slate-500">Policy Risk</span>
                  <span className="font-mono tabular-nums font-semibold text-slate-900">{active.risk.toFixed(4)}</span>
                </div>
                <p className="text-slate-600 pt-1">{active.reason}</p>
              </div>
            </div>

            {/* Marginal Probe Distributions */}
            {active.translation && (
              <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                <h3 className="text-sm font-semibold text-slate-900">Factorized Neural Belief Q(m)</h3>
                <div className="space-y-3 text-xs">
                  {[
                    { title: 'Direction', labels: DIRECTION_LABELS, probs: active.translation.belief[0] },
                    { title: 'Distance', labels: DISTANCE_LABELS, probs: active.translation.belief[1] },
                    { title: 'Object', labels: OBJECT_LABELS, probs: active.translation.belief[2] },
                    { title: 'Restricted', labels: RESTRICTED_LABELS, probs: active.translation.belief[3] },
                  ].map((head) => (
                    <div key={head.title}>
                      <div className="font-medium text-slate-700 mb-1">{head.title}</div>
                      <div className="flex flex-wrap gap-1.5">
                        {head.labels.map((lbl, i) => {
                          const p = head.probs[i] ?? 0;
                          const isTop = p === Math.max(...head.probs);
                          return (
                            <span
                              key={lbl}
                              className={`font-mono tabular-nums px-2 py-0.5 rounded border text-[11px] ${
                                isTop
                                  ? 'bg-teal-50 border-teal-300 text-teal-900 font-semibold'
                                  : 'bg-slate-50 border-slate-200 text-slate-500'
                              }`}
                            >
                              {lbl}: {(p * 100).toFixed(1)}%
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Right: Top-3 KL-Matched English Sentences */}
          <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 space-y-6">
            <div>
              <h3 className="text-base font-semibold text-slate-900">Top-3 KL-Matched Translations</h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Ranked by minimum factorized KL(Q(m) ∥ Pₛ) across all 144 combinatorial sentences
              </p>
            </div>

            {!active.translation ? (
              <div className="p-6 bg-slate-50 border border-slate-200 rounded-md text-sm text-slate-700">
                Translation bypassed: message failed capture validation ({active.reason}).
              </div>
            ) : (
              <>
                <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
                  <div className="text-xs text-slate-500 mb-1">Primary English Translation</div>
                  <p className="text-base font-medium text-slate-900">{active.translation.sentence}</p>
                  <div className="mt-2 flex flex-wrap gap-3 text-xs text-slate-600 font-mono tabular-nums">
                    <span>KL: {active.translation.kl.toFixed(4)}</span>
                    <span>·</span>
                    <span>Confidence: {(active.translation.confidence * 100).toFixed(2)}%</span>
                    {active.true_attrs && (
                      <>
                        <span>·</span>
                        <span>
                          Ground Truth: {active.true_attrs.object} ({active.true_attrs.direction}, {active.true_attrs.distance}
                          {active.true_attrs.restricted ? ', restricted' : ''})
                        </span>
                      </>
                    )}
                  </div>
                </div>

                <div>
                  <h4 className="text-xs font-semibold text-slate-700 mb-3">
                    Confidence Distribution (softmax(-KL / T))
                  </h4>
                  <HorizontalBarChart
                    items={active.translation.top3.map((c, idx) => ({
                      label: `#${idx + 1}: ${c.sentence}`,
                      value: c.confidence * 100,
                      subtext: `KL=${c.kl.toFixed(4)}`,
                      color: idx === 0 ? '#0F766E' : '#64748B',
                    }))}
                  />
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
