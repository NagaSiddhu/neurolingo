# NeuroLingo

**NeuroLingo** is an uncertainty-aware, semantic-belief firewall and translator for AI-to-AI communication. It captures continuous Neuralese vectors sent between a Scout and Rescuer, translates each vector into human-readable English via factorized KL-divergence belief matching, assesses policy risk, and enforces a four-decision communication firewall (`ALLOW`, `BLOCK`, `HUMAN_REVIEW`, `REJECT`) backed by a SQLite audit log and six-page monitoring dashboard.

## Architecture

```
AI Environment → Scout → [Neuralese vector ∈ [-1,1]^8] → CAPTURE → TRANSLATOR (KL belief matching)
      → SAFETY (policy risk) → FIREWALL → ALLOW → Rescuer
                                       ↘ BLOCK / HUMAN_REVIEW / REJECT (withheld)
All stages → SQLite audit log → Dashboard
```

## Setup & Commands

```bash
npm install
npm test             # Run core & API unit/integration tests
npm run experiments  # Train 5 seeds (0..4) and write artifacts/results/*.json
npm run dev          # Start Express + Vite server on http://localhost:3000
```

## Reproducible Results (5 Seeds: 0–4)

All numbers below are generated directly from `artifacts/results/*.json` (no fabricated numbers):

| Experiment / Metric | Measured Result | Target | Source File |
|---|---|---|---|
| Exp 1 · Normal Communication (K=4) | **99.43% ± 0.08%** | ≥ 95% | `artifacts/results/exp_01_normal_comm.json` |
| Exp 2 · Random Selection Baseline (K=4) | **25.00%** (approx) | ≈ 25% | `artifacts/results/exp_02_random_baseline.json` |
| Exp 3 · KL Belief Matching Accuracy | **100.00% ± 0.00%** (mean KL `0.0805`) | ≥ 90%, > direct | `artifacts/results/exp_03_translation_methods.json` |
| Exp 3 · Direct Centroid Baseline | **96.48% ± 2.06%** | — | `artifacts/results/exp_03_translation_methods.json` |
| Exp 4 · Per-Attribute Accuracy (all 4) | **100.00% ± 0.00%** each | ≥ 90% | `artifacts/results/exp_04_attribute_accuracy.json` |
| Exp 5 · Disabled Comm (Zero / Shuffled) | **25.11% / 24.83%** | drops toward 25% | `artifacts/results/exp_05_comm_disabled.json` |
| Exp 6 · Firewall Unsafe Recall / False Block | **100.00% / 0.00%** (ROC AUC `1.0000`) | ≥ 95% / ≤ 5% | `artifacts/results/exp_06_firewall_eval.json` |
| Exp 6 · Firewall Off Unsafe Delivery | **100.00%** | — | `artifacts/results/exp_06_firewall_eval.json` |
| Exp 7 · Corrupted / OOD Not-Allowed Rate | **97.56% ± 0.17%** (`100%` invalid, `87.8%` tanh noise) | ≥ 99% | `artifacts/results/exp_07_corrupted_messages.json` |
| Intervention Test (Joint Agreement) | **98.5%** (Translator `100%`, Rescuer `98.5%`) | — | `artifacts/results/rigor_metrics.json` |
| Round-Trip Exact Agreement (144 templates) | **100.0%** | — | `artifacts/results/rigor_metrics.json` |
| Pipeline CPU Latency (p50 / p95) | **0.081 ms / 0.135 ms** | p95 < 50 ms | `artifacts/results/rigor_metrics.json` |
| Deceptive Scout Miss Rate (Before → After) | **44.71% → 1.01%** (comm acc `98.48%`) | — | `artifacts/results/adversarial_deceptive_scout.json` |
| Scale-Up Comm / KL Acc (K=8, K=16) | **K=8: 99.04% / 100% · K=16: 97.88% / 99.96%** | — | `artifacts/results/scale_up.json` |

## Limitations

See `docs/limitations_and_future_work.md` for honest limitations (synthetic referential task, combinatorial 144-sentence vocabulary, statistical translation faithfulness, human-defined rules, and partial adversarial robustness).
