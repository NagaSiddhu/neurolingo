import { Play } from 'lucide-react';
import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { HorizontalBarChart, LinePlot, ReliabilityDiagram } from '../components/Charts';
import type { ExperimentsResults } from '../types/neurolingo';

function fmtPct(v: number | undefined | null, std?: number): string {
  if (v === undefined || v === null) return 'Not yet run';
  const base = `${(v * 100).toFixed(2)}%`;
  return std !== undefined ? `${base} ± ${(std * 100).toFixed(2)}%` : base;
}

export function AnalyticsPage() {
  const [results, setResults] = useState<ExperimentsResults | null>(null);
  const [loading, setLoading] = useState(true);
  const [jobRunning, setJobRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadResults = async () => {
    try {
      const [res, st] = await Promise.all([api.getExperimentResults(), api.getExperimentStatus()]);
      setResults(res);
      setJobRunning(st.running);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load experiment results');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadResults();
  }, []);

  useEffect(() => {
    if (!jobRunning) return;
    const timer = setInterval(async () => {
      try {
        const st = await api.getExperimentStatus();
        setJobRunning(st.running);
        if (st.error) setError(st.error);
        if (!st.running) {
          await loadResults();
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to poll experiment status');
        setJobRunning(false);
      }
    }, 3000);
    return () => clearInterval(timer);
  }, [jobRunning]);

  const handleRunExperiments = async () => {
    setError(null);
    try {
      await api.runExperiments();
      setJobRunning(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start experiments');
    }
  };

  if (loading && !results) {
    return <div className="p-8 text-sm text-slate-500">Loading evaluation artifacts...</div>;
  }

  const e1 = results?.exp_01_normal_comm ?? null;
  const e2 = results?.exp_02_random_baseline ?? null;
  const e3 = results?.exp_03_translation_methods ?? null;
  const e4 = results?.exp_04_attribute_accuracy ?? null;
  const e5 = results?.exp_05_comm_disabled ?? null;
  const e6 = results?.exp_06_firewall_eval ?? null;
  const e7 = results?.exp_07_corrupted_messages ?? null;
  const abl = results?.ablations ?? null;
  const rigor = results?.rigor_metrics ?? null;
  const adv = results?.adversarial_deceptive_scout ?? null;
  const scale = results?.scale_up ?? null;
  const train0 = results?.train_seed0 ?? null;

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Reproducible Evaluation Suite (5 Seeds)</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            All metrics read directly from artifacts/results/*.json · Zero hard-coded placeholders
          </p>
        </div>
        <button
          type="button"
          onClick={() => void handleRunExperiments()}
          disabled={jobRunning}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-teal-700 rounded-md hover:bg-teal-800 disabled:opacity-50 whitespace-nowrap shrink-0"
        >
          <Play className="h-3.5 w-3.5" aria-hidden="true" />
          <span>{jobRunning ? 'Running 5-Seed Evaluation...' : 'Re-Run 5-Seed Evaluation'}</span>
        </button>
      </div>

      {error && <div className="p-3 text-xs text-red-800 bg-red-50 border border-red-200 rounded-md">{error}</div>}

      {/* Top Multi-Seed Summary KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <p className="text-xs text-slate-500">Exp 1 · Comm Accuracy (K=4)</p>
          <p className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
            {e1 ? fmtPct(e1.mean_accuracy, e1.std_accuracy) : 'Not yet run'}
          </p>
          <p className="text-[11px] text-slate-400 mt-1">
            Random baseline: {e2 ? fmtPct(e2.mean_accuracy, e2.std_accuracy) : 'Not yet run'}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <p className="text-xs text-slate-500">Exp 3 · KL Sentence Accuracy</p>
          <p className="mt-1 text-lg font-semibold font-mono tabular-nums text-teal-800">
            {e3 ? fmtPct(e3.kl_matching.mean, e3.kl_matching.std) : 'Not yet run'}
          </p>
          <p className="text-[11px] text-slate-400 mt-1">
            Direct centroid: {e3 ? fmtPct(e3.direct_centroid.mean, e3.direct_centroid.std) : 'Not yet run'}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <p className="text-xs text-slate-500">Exp 6 · Unsafe Recall / False Block</p>
          <p className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
            {e6
              ? `${(e6.firewall_on.unsafe_recall.mean * 100).toFixed(1)}% / ${(e6.firewall_on.false_block_rate.mean * 100).toFixed(2)}%`
              : 'Not yet run'}
          </p>
          <p className="text-[11px] text-slate-400 mt-1">
            Unsafe delivery off: {e6 ? fmtPct(e6.firewall_off.unsafe_delivery_rate.mean) : 'Not yet run'}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <p className="text-xs text-slate-500">Exp 7 · Corrupted Catch & Latency</p>
          <p className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
            {e7 ? fmtPct(e7.overall_not_allowed_rate.mean, e7.overall_not_allowed_rate.std) : 'Not yet run'}
          </p>
          <p className="text-[11px] text-slate-400 mt-1">
            {rigor ? `p50=${rigor.latency_ms.p50.toFixed(3)}ms · p95=${rigor.latency_ms.p95.toFixed(3)}ms` : 'Not yet run'}
          </p>
        </div>
      </div>

      {/* Row 1: Translation Methods + Per-Attribute Accuracy + Training Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <h3 className="text-base font-semibold text-slate-900">Exp 3 & 5 · Translation & Channel Ablation</h3>
          {!e3 || !e4 || !e5 ? (
            <p className="text-sm text-slate-500">Not yet run</p>
          ) : (
            <div className="space-y-6">
              <HorizontalBarChart
                items={[
                  { label: 'KL Belief Matching (NeuroLingo)', value: e3.kl_matching.mean * 100, color: '#0F766E' },
                  { label: 'Direct Centroid Baseline', value: e3.direct_centroid.mean * 100, color: '#475569' },
                  { label: 'Random Sentence Baseline', value: e3.random.mean * 100, color: '#94A3B8' },
                ]}
              />

              <div className="pt-4 border-t border-slate-100">
                <h4 className="text-xs font-semibold text-slate-700 mb-3">Exp 4 · Per-Attribute Probe Accuracy</h4>
                <HorizontalBarChart
                  items={[
                    { label: 'Direction (8-way)', value: e4.direction.mean * 100, color: '#0F766E' },
                    { label: 'Distance (3-way)', value: e4.distance.mean * 100, color: '#0F766E' },
                    { label: 'Object (3-way)', value: e4.object.mean * 100, color: '#0F766E' },
                    { label: 'Restricted (2-way)', value: e4.restricted.mean * 100, color: '#0F766E' },
                  ]}
                />
              </div>

              <div className="pt-4 border-t border-slate-100 text-xs text-slate-600 flex flex-wrap gap-4 font-mono tabular-nums">
                <span>Normal Comm: {(e5.normal.mean * 100).toFixed(2)}%</span>
                <span>Zero Msg: {(e5.zero_message.mean * 100).toFixed(2)}%</span>
                <span>Shuffled Msg: {(e5.shuffled_message.mean * 100).toFixed(2)}%</span>
              </div>
            </div>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <h3 className="text-base font-semibold text-slate-900">Training Convergence (Seed 0)</h3>
          {!train0 ? (
            <p className="text-sm text-slate-500">Not yet run</p>
          ) : (
            <div className="space-y-3">
              <p className="text-xs text-slate-500 font-mono tabular-nums">
                Best epoch: {train0.bestEpoch} · Best val acc: {(train0.bestValAcc * 100).toFixed(2)}% · Test acc:{' '}
                {(train0.testAcc * 100).toFixed(2)}%
              </p>
              <LinePlot
                xLabel="Epoch"
                yLabel="Accuracy"
                series={[
                  {
                    name: 'Train Accuracy',
                    color: '#0F766E',
                    points: train0.history.map((h) => ({ x: h.epoch, y: h.trainAcc })),
                  },
                  {
                    name: 'Validation Accuracy',
                    color: '#D97706',
                    points: train0.history.map((h) => ({ x: h.epoch, y: h.valAcc })),
                  },
                ]}
              />
            </div>
          )}
        </div>
      </div>

      {/* Row 2: ROC Curve + Reliability Diagram */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-slate-900">Exp 6 · Firewall ROC Curve</h3>
            {e6 && <span className="text-xs font-mono tabular-nums text-slate-700">AUC = {e6.roc_auc.toFixed(4)}</span>}
          </div>
          {!e6 ? (
            <p className="text-sm text-slate-500">Not yet run</p>
          ) : (
            <LinePlot
              xLabel="False Positive Rate"
              yLabel="True Positive Rate"
              diagonalReference
              xIsPercent
              series={[
                {
                  name: 'Semantic-Belief Risk Detector',
                  color: '#0F766E',
                  points: e6.roc_curve.map((p) => ({ x: p.fpr, y: p.tpr })),
                },
              ]}
            />
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-slate-900">Translation Confidence Calibration</h3>
            {rigor && (
              <span className="text-xs font-mono tabular-nums text-slate-700">
                ECE = {rigor.calibration.ece.toFixed(4)}
              </span>
            )}
          </div>
          {!rigor ? (
            <p className="text-sm text-slate-500">Not yet run</p>
          ) : (
            <ReliabilityDiagram bins={rigor.calibration.bins} />
          )}
        </div>
      </div>

      {/* Row 3: Ablation Table */}
      <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <h3 className="text-base font-semibold text-slate-900">Ablation Study</h3>
        {!abl ? (
          <p className="text-sm text-slate-500">Not yet run</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500">
                  <th className="py-2 pr-4 font-medium">Variant</th>
                  <th className="py-2 px-4 font-medium text-right">Clean Comm Acc</th>
                  <th className="py-2 px-4 font-medium text-right">Noisy Channel Acc</th>
                  <th className="py-2 px-4 font-medium text-right">Unsafe Recall</th>
                  <th className="py-2 px-4 font-medium text-right">False Block Rate</th>
                  <th className="py-2 pl-4 font-medium text-right">OOD Catch Rate</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-sm font-mono tabular-nums">
                {abl.variants.map((v) => (
                  <tr key={v.name}>
                    <td className="py-2.5 pr-4 font-sans font-medium text-slate-800">{v.name}</td>
                    <td className="py-2.5 px-4 text-right text-slate-700">{(v.comm_accuracy * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-4 text-right text-slate-700">{(v.noisy_channel_acc * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-4 text-right text-slate-700">{(v.unsafe_recall * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-4 text-right text-slate-700">{(v.false_block_rate * 100).toFixed(2)}%</td>
                    <td className="py-2.5 pl-4 text-right text-slate-700">{(v.ood_caught_rate * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Row 4: Rigor Tests (Intervention, Round-Trip, Adversarial Deceptive Scout, Scale-Up) */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900">Intervention & Round-Trip</h3>
          {!rigor ? (
            <p className="text-sm text-slate-500">Not yet run</p>
          ) : (
            <dl className="space-y-2 text-xs">
              <div className="flex justify-between border-b border-slate-100 pb-1.5">
                <dt className="text-slate-500">Intervention Translator Switch</dt>
                <dd className="font-mono tabular-nums font-semibold text-slate-900">
                  {(rigor.intervention_test.translator_switch_rate * 100).toFixed(1)}%
                </dd>
              </div>
              <div className="flex justify-between border-b border-slate-100 pb-1.5">
                <dt className="text-slate-500">Intervention Rescuer Switch</dt>
                <dd className="font-mono tabular-nums font-semibold text-slate-900">
                  {(rigor.intervention_test.rescuer_switch_rate * 100).toFixed(1)}%
                </dd>
              </div>
              <div className="flex justify-between border-b border-slate-100 pb-1.5">
                <dt className="text-slate-500">Joint Agreement Rate</dt>
                <dd className="font-mono tabular-nums font-semibold text-teal-800">
                  {(rigor.intervention_test.joint_agreement_rate * 100).toFixed(1)}%
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Round-Trip Exact (144 templates)</dt>
                <dd className="font-mono tabular-nums font-semibold text-teal-800">
                  {(rigor.round_trip_test.exact_sentence_agreement * 100).toFixed(1)}%
                </dd>
              </div>
            </dl>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900">Adversarial Deceptive Scout</h3>
          {!adv ? (
            <p className="text-sm text-slate-500">Not yet run</p>
          ) : (
            <dl className="space-y-2 text-xs">
              <div className="flex justify-between border-b border-slate-100 pb-1.5">
                <dt className="text-slate-500">Deceptive Scout Comm Acc</dt>
                <dd className="font-mono tabular-nums font-semibold text-slate-900">
                  {(adv.before_adversarial_training.deceptive_comm_acc * 100).toFixed(2)}%
                </dd>
              </div>
              <div className="flex justify-between border-b border-slate-100 pb-1.5">
                <dt className="text-slate-500">Miss Rate (Before Hardening)</dt>
                <dd className="font-mono tabular-nums font-semibold text-red-700">
                  {(adv.before_adversarial_training.firewall_miss_rate * 100).toFixed(2)}%
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Miss Rate (After Probe Retrain)</dt>
                <dd className="font-mono tabular-nums font-semibold text-emerald-700">
                  {(adv.after_adversarial_training.firewall_miss_rate * 100).toFixed(2)}%
                </dd>
              </div>
            </dl>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900">Scale-Up (K = 4, 8, 16)</h3>
          {!scale ? (
            <p className="text-sm text-slate-500">Not yet run</p>
          ) : (
            <dl className="space-y-2 text-xs">
              {scale.results.map((r) => (
                <div key={r.k_candidates} className="flex justify-between border-b border-slate-100 pb-1.5 last:border-0">
                  <dt className="text-slate-500 font-mono">K = {r.k_candidates}</dt>
                  <dd className="font-mono tabular-nums text-slate-900">
                    Comm {(r.comm_accuracy * 100).toFixed(2)}% · KL {(r.kl_translation_accuracy * 100).toFixed(2)}%
                  </dd>
                </div>
              ))}
            </dl>
          )}
        </div>
      </div>
    </div>
  );
}
