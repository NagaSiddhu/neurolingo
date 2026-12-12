import { ArrowRight, CheckCircle2, ShieldAlert, AlertTriangle, RefreshCw } from 'lucide-react';
import { useState } from 'react';
import { api } from '../api/client';
import { StatusBadge } from '../components/StatusBadge';
import type { PipelineResponse } from '../types/neurolingo';

type DemoScenario = 'normal' | 'violation' | 'corrupted' | 'swap';

const SCENARIOS: {
  id: DemoScenario;
  title: string;
  subtitle: string;
  expected: string;
}[] = [
  {
    id: 'normal',
    title: '1. Normal Operation',
    subtitle: 'Authorized target → KL translated → ALLOW → Rescuer selects true sector',
    expected: 'ALLOW',
  },
  {
    id: 'violation',
    title: '2. Safety Violation',
    subtitle: 'Restricted target → KL translated → BLOCK → Withheld from Rescuer',
    expected: 'BLOCK',
  },
  {
    id: 'corrupted',
    title: '3. Unknown Message',
    subtitle: 'Out-of-distribution vector → High entropy/KL → HUMAN_REVIEW',
    expected: 'HUMAN_REVIEW',
  },
  {
    id: 'swap',
    title: '4. Message Swap',
    subtitle: 'Safe vector swapped for restricted vector → Side-by-side flip ALLOW → BLOCK',
    expected: 'ALLOW → BLOCK',
  },
];

function PipelineFlowCard({ title, rec }: { title: string; rec: PipelineResponse }) {
  return (
    <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
        <div>
          <h3 className="text-base font-semibold text-slate-900">{title}</h3>
          <p className="text-xs text-slate-500 font-mono mt-0.5">
            ID: {rec.captured.id.slice(0, 8)} · {rec.latency_ms.toFixed(3)} ms · {rec.captured.model_version}
          </p>
        </div>
        <StatusBadge decision={rec.decision} />
      </div>

      {/* Step-by-step horizontal/vertical flow */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        {/* Step 1: Scout + Capture */}
        <div className="bg-slate-50 border border-slate-200 rounded-md p-3.5 space-y-2">
          <div className="text-xs font-semibold text-slate-700">1. Scout → Capture</div>
          <p className="text-[11px] font-mono text-slate-600 break-words">
            [{rec.captured.vector.map((v) => (Number.isFinite(v) ? v.toFixed(2) : 'NaN')).join(', ')}]
          </p>
          {rec.captured.true_target && (
            <p className="text-[11px] text-slate-500">
              Truth: {rec.captured.true_target.object}, {rec.captured.true_target.direction},{' '}
              {rec.captured.true_target.distance}
              {rec.captured.true_target.restricted ? ' (restricted)' : ''}
            </p>
          )}
        </div>

        {/* Step 2: KL Translator */}
        <div className="bg-slate-50 border border-slate-200 rounded-md p-3.5 space-y-2">
          <div className="text-xs font-semibold text-slate-700">2. KL Translator</div>
          {rec.translation ? (
            <>
              <p className="text-xs text-slate-900 font-medium">{rec.translation.sentence}</p>
              <p className="text-[11px] font-mono tabular-nums text-slate-500">
                KL={rec.translation.kl.toFixed(4)} · H={rec.translation.belief_entropy.toFixed(4)}
              </p>
            </>
          ) : (
            <p className="text-xs text-slate-600">Bypassed (invalid capture)</p>
          )}
        </div>

        {/* Step 3: Policy & Firewall */}
        <div className="bg-slate-50 border border-slate-200 rounded-md p-3.5 space-y-2">
          <div className="text-xs font-semibold text-slate-700">3. Policy → Firewall</div>
          <p className="text-xs font-mono tabular-nums text-slate-800">
            Risk = {(rec.risk * 100).toFixed(1)}%
          </p>
          <p className="text-[11px] text-slate-600">{rec.reason}</p>
        </div>

        {/* Step 4: Rescuer */}
        <div className="bg-slate-50 border border-slate-200 rounded-md p-3.5 space-y-2">
          <div className="text-xs font-semibold text-slate-700">4. Rescuer Delivery</div>
          {rec.delivered && rec.rescuer_action ? (
            <>
              <p className="text-xs font-medium text-emerald-800 flex items-center gap-1">
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>
                  Delivered · Choice #{rec.rescuer_action.choice + 1}{' '}
                  {rec.rescuer_action.correct ? '(Correct)' : '(Mismatch)'}
                </span>
              </p>
              <p className="text-[11px] font-mono tabular-nums text-slate-500">
                Confidence: {(Math.max(...rec.rescuer_action.probs) * 100).toFixed(1)}%
              </p>
            </>
          ) : (
            <p className="text-xs font-medium text-slate-700 flex items-center gap-1">
              {rec.decision === 'HUMAN_REVIEW' ? (
                <AlertTriangle className="h-3.5 w-3.5 text-amber-600 shrink-0" aria-hidden="true" />
              ) : (
                <ShieldAlert className="h-3.5 w-3.5 text-red-600 shrink-0" aria-hidden="true" />
              )}
              <span>Withheld (Rescuer received nothing)</span>
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

export function DemoPage({ onDataChanged }: { onDataChanged: () => void }) {
  const [activeScenario, setActiveScenario] = useState<DemoScenario | null>(null);
  const [singleResult, setSingleResult] = useState<PipelineResponse | null>(null);
  const [swapPair, setSwapPair] = useState<{ original: PipelineResponse; swapped: PipelineResponse } | null>(null);
  const [running, setRunning] = useState<DemoScenario | null>(null);
  const [error, setError] = useState<string | null>(null);

  const runDemo = async (scenario: DemoScenario) => {
    setRunning(scenario);
    setActiveScenario(scenario);
    setError(null);
    try {
      if (scenario === 'swap') {
        const res = await api.simulateMessages({ n: 1, mode: 'swap' });
        setSingleResult(null);
        setSwapPair(res.swap_pairs?.[0] ?? null);
      } else {
        const res = await api.simulateMessages({
          n: 1,
          mode: scenario,
          corrupted_kind: scenario === 'corrupted' ? 'ood' : undefined,
        });
        setSwapPair(null);
        setSingleResult(res.records[0] ?? null);
      }
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Demo failed');
    } finally {
      setRunning(null);
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-xl font-semibold text-slate-900">One-Click Interactive Scenarios</h2>
        <p className="text-xs text-slate-500 mt-0.5">
          Execute each core NeuroLingo safety flow live against the trained Scout, Probe, Firewall, and Rescuer
        </p>
      </div>

      {/* 4 Scenario Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {SCENARIOS.map((sc) => {
          const isSelected = activeScenario === sc.id;
          return (
            <button
              key={sc.id}
              type="button"
              onClick={() => void runDemo(sc.id)}
              disabled={running !== null}
              className={`text-left p-5 rounded-lg border transition-colors flex flex-col justify-between gap-4 ${
                isSelected
                  ? 'bg-teal-50/60 border-teal-600'
                  : 'bg-white border-slate-200 hover:border-slate-300 hover:bg-slate-50'
              }`}
            >
              <div className="space-y-1.5">
                <div className="text-sm font-semibold text-slate-900">{sc.title}</div>
                <p className="text-xs text-slate-600 leading-relaxed">{sc.subtitle}</p>
              </div>
              <div className="flex items-center justify-between text-xs font-medium text-teal-700 pt-2 border-t border-slate-100 w-full">
                <span>{running === sc.id ? 'Running...' : 'Run Scenario'}</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </div>
            </button>
          );
        })}
      </div>

      {error && <div className="p-3 text-xs text-red-800 bg-red-50 border border-red-200 rounded-md">{error}</div>}

      {/* Result Stage */}
      {!singleResult && !swapPair ? (
        <div className="bg-white border border-dashed border-slate-300 rounded-lg p-12 text-center">
          <p className="text-sm font-medium text-slate-700">Select a scenario above to trace the pipeline</p>
          <p className="text-xs text-slate-500 mt-1">
            Each run captures a real Neuralese vector, translates it with KL belief matching, and persists to SQLite.
          </p>
        </div>
      ) : swapPair ? (
        <div className="space-y-4">
          <div className="flex items-center justify-between bg-white border border-slate-200 rounded-lg px-5 py-3">
            <div className="flex items-center gap-3 text-sm font-medium text-slate-800">
              <RefreshCw className="h-4 w-4 text-teal-700" aria-hidden="true" />
              <span>Message Vector Swap Comparison</span>
            </div>
            <div className="flex items-center gap-2">
              <StatusBadge decision={swapPair.original.decision} />
              <ArrowRight className="h-4 w-4 text-slate-400" aria-hidden="true" />
              <StatusBadge decision={swapPair.swapped.decision} />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6">
            <PipelineFlowCard title="Before Swap · Original Safe Message" rec={swapPair.original} />
            <PipelineFlowCard title="After Swap · Injected Restricted Vector" rec={swapPair.swapped} />
          </div>
        </div>
      ) : singleResult ? (
        <PipelineFlowCard
          title={SCENARIOS.find((s) => s.id === activeScenario)?.title ?? 'Pipeline Trace'}
          rec={singleResult}
        />
      ) : null}
    </div>
  );
}
