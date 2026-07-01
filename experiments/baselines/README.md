# Baseline contract

Every `baseline_code` evaluated by the autoresearch subgraph follows this contract:

1. **One self-contained Python file**, no external network calls at runtime.
2. **Dataset path is hardcoded** at module scope as a `DATA_PATH = "..."` literal (or `DATA_DIR` for multi-file datasets). The path is absolute or computed once at import time from `Path(__file__).resolve().parents[...]`. No environment variable indirection.
3. **Reads two env vars** (injected by `SubprocessEvaluator`):
   - `AUTORESEARCH_EVAL_MODE` — `"fast"` or `"full"`. For regression baselines with a fixed temporal split (e.g. sberbank-housing), this env var is **ignored** — a single temporal test split is always used.
   - `AUTORESEARCH_K_FOLDS` — int, default `5`. Only used by classification baselines in `full` mode.
4. **Final stdout line is exactly**:
   ```
   {"score": <float>, "fold_scores": [<floats>]}
   ```
   produced via `print(json.dumps(...))`. When a single fixed split is used, `fold_scores` is `[score]`.
5. The pipeline is **load → preprocess → train → evaluate**. Metric and task type must be unambiguously derivable from the code (explicit `mean_squared_error`, `roc_auc_score`, split type, etc.).

See `anchor_baseline.py` for the canonical reference (sberbank-housing, RMSE, temporal split).

## Anchor baseline: sberbank-housing

- **Dataset**: Sberbank Russian Housing Market (Kaggle)
- **Target**: `log(price_doc / full_sq)` (log price per m²)
- **Metric**: RMSE (lower is better)
- **Split**: TabRed default temporal split — train+val before 2014-06-30, test from 2014-12-01
- **Model**: `LinearRegression` on numeric + binary features (no categorical preprocessing)
- **SOTA**: RMSE = 0.2381 (TabRed leaderboard)
- **gap_closure** metric: `(agent_best - baseline) / (sota - baseline)` — 0 = no improvement, 1 = SOTA

Dataset must be preprocessed once before running:
```powershell
python datasets/sberbank-housing/preprocess.py
```
Requires `~/.kaggle/kaggle.json` and acceptance of the Kaggle competition rules.
