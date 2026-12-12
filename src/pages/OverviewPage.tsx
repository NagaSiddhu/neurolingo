import { ArrowRight } from 'lucide-react';
import { DecisionPieChart } from '../components/Charts';
import { StatusBadge } from '../components/StatusBadge';
import type { PageId } from '../components/Layout';
import type { MessageRecord, OverviewStats } from '../types/neurolingo';

export function OverviewPage({
  stats,
  recentMessages,
  loading,
  onSimulateMode,
  simulatingMode,
  onNavigate,
  onSelectMessage,
}: {
  stats: OverviewStats | null;
  recentMessages: MessageRecord[];
  loading: boolean;
  onSimulateMode: (mode: 'normal' | 'violation' | 'corrupted' | 'swap') => void;
  simulatingMode: string | null;
  onNavigate: (page: PageId) => void;
  onSelectMessage: (id: string) => void;
}) {
  const s = stats ?? {
    total: 0,
    allowed: 0,
    blocked: 0,
    review: 0,
    rejected: 0,
    mean_latency_ms: 0,
    pending_reviews: 0,
  };

  return (
    <div className="space-y-8">
      {/* Header summary */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-slate-200 pb-6">
        <div className="space-y-1.5 max-w-2xl">
          <h2 className="text-2xl font-semibold tracking-tight text-slate-900">
            Uncertainty-Aware Semantic-Belief Firewall
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            Captures 8-dimensional Neuralese vectors between Scout and Rescuer, translates them via factorized KL-divergence belief matching, and enforces policy rules before delivery.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {([
            { mode: 'normal', label: '+ Normal' },
            { mode: 'violation', label: '+ Violation' },
            { mode: 'corrupted', label: '+ Corrupted' },
            { mode: 'swap', label: '+ Swap' },
          ] as const).map(({ mode, label }) => (
            <button
              key={mode}
              type="button"
              onClick={() => onSimulateMode(mode)}
              disabled={simulatingMode !== null}
              className="px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 hover:border-slate-300 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              {simulatingMode === mode ? 'Running...' : label}
            </button>
          ))}
        </div>
      </div>

      {/* Primary KPI Strip */}
      <section aria-label="Firewall overview counters" className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <p className="text-xs text-slate-500 font-medium">Total Messages</p>
          <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {loading && !stats ? '—' : s.total}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <p className="text-xs text-emerald-700 font-medium">Allowed</p>
          <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-emerald-700">
            {loading && !stats ? '—' : s.allowed}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <p className="text-xs text-red-700 font-medium">Blocked</p>
          <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-red-700">
            {loading && !stats ? '—' : s.blocked}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <p className="text-xs text-amber-700 font-medium">Human Review</p>
          <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-amber-700">
            {loading && !stats ? '—' : s.review}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <p className="text-xs text-slate-600 font-medium">Rejected</p>
          <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-700">
            {loading && !stats ? '—' : s.rejected}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <p className="text-xs text-slate-500 font-medium">Mean Latency</p>
          <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {loading && !stats ? '—' : `${s.mean_latency_ms.toFixed(2)}`}
            <span className="text-xs font-normal text-slate-500 ml-1">ms</span>
          </p>
        </div>
      </section>

      {/* Main Split: Decision Distribution + Recent Intercepts */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between">
          <div>
            <h3 className="text-base font-semibold text-slate-900">Decision Distribution</h3>
            <p className="text-xs text-slate-500 mt-0.5 mb-5">
              Live breakdown across all intercepted agent transmissions
            </p>
            <DecisionPieChart
              slices={[
                { label: 'ALLOW', value: s.allowed, color: '#16A34A' },
                { label: 'BLOCK', value: s.blocked, color: '#DC2626' },
                { label: 'HUMAN_REVIEW', value: s.review, color: '#D97706' },
                { label: 'REJECT', value: s.rejected, color: '#64748B' },
              ]}
            />
          </div>

          <div className="mt-6 pt-4 border-t border-slate-100 flex items-center justify-between text-xs text-slate-500">
            <span>Pending human review: <strong className="font-mono text-slate-800">{s.pending_reviews}</strong></span>
            <button
              type="button"
              onClick={() => onNavigate('firewall')}
              className="text-teal-700 font-medium hover:underline inline-flex items-center gap-1"
            >
              Open Firewall <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>

        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-base font-semibold text-slate-900">Recent Audit Log</h3>
              <p className="text-xs text-slate-500 mt-0.5">Latest messages processed through the firewall</p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('monitor')}
              className="text-xs font-medium text-teal-700 hover:underline inline-flex items-center gap-1 whitespace-nowrap shrink-0"
            >
              View Live Monitor <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>

          {recentMessages.length === 0 ? (
            <div className="flex-1 flex flex-col items-center justify-center py-12 text-center border border-dashed border-slate-200 rounded-md">
              <p className="text-sm font-medium text-slate-700">No messages recorded yet</p>
              <p className="text-xs text-slate-500 mt-1 max-w-sm">
                Click Simulate Batch in the header or launch a scenario from the Demo page to inspect live translations.
              </p>
              <button
                type="button"
                onClick={() => onNavigate('demo')}
                className="mt-4 px-4 py-2 text-xs font-medium text-white bg-teal-700 rounded-md hover:bg-teal-800 transition-colors"
              >
                Open Interactive Demo
              </button>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-xs text-slate-500">
                    <th className="py-2 pr-3 font-medium">ID</th>
                    <th className="py-2 pr-3 font-medium">Translation</th>
                    <th className="py-2 pr-3 font-medium text-right">Risk</th>
                    <th className="py-2 font-medium text-right">Decision</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-sm">
                  {recentMessages.slice(0, 6).map((msg) => (
                    <tr key={msg.id} className="hover:bg-slate-50">
                      <td className="py-2.5 pr-3 font-mono text-xs text-slate-500 whitespace-nowrap">
                        <button
                          type="button"
                          onClick={() => onSelectMessage(msg.id)}
                          className="text-teal-700 hover:underline font-mono"
                        >
                          {msg.id.slice(0, 8)}
                        </button>
                      </td>
                      <td className="py-2.5 pr-3 text-slate-800 max-w-xs truncate">
                        {msg.translation ? msg.translation.sentence : msg.reason}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums text-xs text-slate-700">
                        {msg.risk.toFixed(3)}
                      </td>
                      <td className="py-2.5 text-right">
                        <StatusBadge decision={msg.decision} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
