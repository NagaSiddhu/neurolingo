# Decisions Log

1. **TypeScript + Node.js 22 Runtime Adaptation**:
   - The target runtime environment provides Node.js v22.23.5, Express, Vite, React 19, and built-in `node:sqlite` (`DatabaseSync`), with no Python `pip`/PyTorch/FastAPI packages installed.
   - Accordingly, all ML models (`ScoutNet`, `RescuerNet`, `ProbeNet`), Adam optimization, KL-divergence semantic belief matching, validation threshold calibration, SQLite persistence, Express API routes, and 5-seed experiment suite are implemented natively in pure TypeScript (`src/core/`, `src/db/`, `src/api/`, `src/experiments/`) with identical mathematical architectures, hyperparameters, and API contracts to the PRD.
2. **Threshold Calibration**:
   - `tau_entropy` and `tau_kl` are calibrated strictly on the validation split (`n_val = 5000`, seed 0) targeting >= 95% clean pass rate without routing clean messages to `HUMAN_REVIEW`, yielding `tau_entropy = 0.0015` and `tau_kl = 0.0809`.
3. **Charts**:
   - Interactive SVG charts (`src/components/Charts.tsx`) are implemented natively in React to guarantee deterministic rendering, React 19 compatibility, and exact alignment with the typography and color palette.
