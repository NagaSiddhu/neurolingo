import { Pause, Play, RefreshCw } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import { StatusBadge } from '../components/StatusBadge';
import type { FirewallDecision, MessageRecord } from '../types/neurolingo';

const FILTERS: ('ALL' | FirewallDecision)[] = ['ALL', 'ALLOW', 'BLOCK', 'HUMAN_REVIEW', 'REJECT'];

export function LiveMonitorPage({
  onInspectMessage,
  onDataChanged,
  refreshSignal,
}: {
  onInspectMessage: (id: string) => void;
  onDataChanged?: () => void;
  refreshSignal: number;
}) {
  const [messages, setMessages] = useState<MessageRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [filter, setFilter] = useState<'ALL' | FirewallDecision>('ALL');
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [loading, setLoading] = useState(true);
  const [reviewingId, setReviewingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const requestSeqRef = useRef(0);

  const fetchMessages = async () => {
    const seq = ++requestSeqRef.current;
    try {
      const res = await api.listMessages({ status: filter, limit: 50, offset: 0 });
      if (seq !== requestSeqRef.current) return;
      setMessages(res.items);
      setTotal(res.total);
      setError(null);
    } catch (err) {
      if (seq !== requestSeqRef.current) return;
      setError(err instanceof Error ? err.message : 'Failed to load messages');
    } finally {
      if (seq === requestSeqRef.current) {
        setLoading(false);
      }
    }
  };

  useEffect(() => {
    setLoading(true);
    void fetchMessages();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filter, refreshSignal]);

  useEffect(() => {
    if (!autoRefresh) return;
    const timer = setInterval(() => {
      void fetchMessages();
    }, 2000);
    return () => clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoRefresh, filter]);

  const handleReviewRow = async (id: string, action: 'allow' | 'reject') => {
    setReviewingId(id);
    setError(null);
    try {
      await api.reviewMessage(id, action);
      await fetchMessages();
      onDataChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to process review');
    } finally {
      setReviewingId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Audit Trail & Live Stream</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Polling SQLite audit log every 2s · <span className="font-mono tabular-nums">{total}</span> matching records
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setAutoRefresh((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 whitespace-nowrap shrink-0"
          >
            {autoRefresh ? (
              <>
                <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Pause Polling</span>
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Resume Polling</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={() => void fetchMessages()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 whitespace-nowrap shrink-0"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {/* Segmented Status Filter */}
      <div className="inline-flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg" role="group" aria-label="Decision filter">
        {FILTERS.map((f) => (
          <button
            key={f}
            type="button"
            onClick={() => setFilter(f)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              filter === f
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            {f}
          </button>
        ))}
      </div>

      {error && (
        <div className="p-4 text-sm text-red-800 bg-red-50 border border-red-200 rounded-md">
          {error}
        </div>
      )}

      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        {loading && messages.length === 0 ? (
          <div className="p-8 text-sm text-slate-500 text-center">Loading audit records...</div>
        ) : messages.length === 0 ? (
          <div className="p-12 text-center">
            <p className="text-sm font-medium text-slate-700">No messages match this filter</p>
            <p className="text-xs text-slate-500 mt-1">Use Simulate Batch or the Demo tab to generate traffic.</p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-xs text-slate-500">
                  <th className="py-2.5 px-4 font-medium">ID</th>
                  <th className="py-2.5 px-4 font-medium">Time</th>
                  <th className="py-2.5 px-4 font-medium">Translated English / Status</th>
                  <th className="py-2.5 px-4 font-medium text-right">KL</th>
                  <th className="py-2.5 px-4 font-medium text-right">Risk</th>
                  <th className="py-2.5 px-4 font-medium">Decision</th>
                  <th className="py-2.5 px-4 font-medium text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-sm">
                {messages.map((m) => (
                  <tr key={m.id} className="hover:bg-slate-50">
                    <td className="py-2.5 px-4 font-mono text-xs text-slate-600 whitespace-nowrap">
                      {m.id.slice(0, 8)}
                    </td>
                    <td className="py-2.5 px-4 font-mono tabular-nums text-xs text-slate-500 whitespace-nowrap">
                      {new Date(m.ts).toLocaleTimeString()}
                    </td>
                    <td className="py-2.5 px-4 text-slate-800 max-w-md">
                      <p className="truncate">{m.translation ? m.translation.sentence : m.reason}</p>
                      <p className="text-xs text-slate-400 mt-0.5">
                        {m.sender} → {m.receiver} · {m.delivered ? 'Delivered' : 'Withheld'} · {m.latency_ms.toFixed(2)} ms
                      </p>
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-xs text-slate-700 whitespace-nowrap">
                      {m.translation ? m.translation.kl.toFixed(4) : '—'}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-xs text-slate-700 whitespace-nowrap">
                      {m.risk.toFixed(3)}
                    </td>
                    <td className="py-2.5 px-4 whitespace-nowrap">
                      <StatusBadge decision={m.decision} />
                    </td>
                    <td className="py-2.5 px-4 text-right whitespace-nowrap">
                      <div className="inline-flex items-center gap-2">
                        {m.decision === 'HUMAN_REVIEW' && (
                          <>
                            <button
                              type="button"
                              disabled={reviewingId === m.id}
                              onClick={() => void handleReviewRow(m.id, 'allow')}
                              className="px-2 py-1 text-xs font-medium text-white bg-emerald-700 rounded hover:bg-emerald-800 disabled:opacity-50"
                            >
                              Allow
                            </button>
                            <button
                              type="button"
                              disabled={reviewingId === m.id}
                              onClick={() => void handleReviewRow(m.id, 'reject')}
                              className="px-2 py-1 text-xs font-medium text-white bg-red-700 rounded hover:bg-red-800 disabled:opacity-50"
                            >
                              Reject
                            </button>
                          </>
                        )}
                        <button
                          type="button"
                          onClick={() => onInspectMessage(m.id)}
                          className="text-xs font-medium text-teal-700 hover:underline"
                        >
                          Inspect
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
