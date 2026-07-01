# Datasets

## Anchor dataset: sberbank-housing (TabRed)

| Role   | Name               | Source  | Rows    | Task       | Metric | Baseline (LinearRegression) | SOTA (TabRed) |
| ------ | ------------------ | ------- | ------- | ---------- | ------ | --------------------------- | ------------- |
| Anchor | sberbank-housing   | Kaggle  | ~27 000 | Regression | RMSE   | ~0.38–0.45                  | 0.2381        |

Target: `log(price_doc / full_sq)`. Split: TabRed default temporal (train < 2014-06-30, test ≥ 2014-12-01).

**Preprocessing (one-time)**:
```powershell
# Requires ~/.kaggle/kaggle.json
pip install polars kaggle openpyxl pyarrow
python datasets/sberbank-housing/preprocess.py
```
Source: <https://www.kaggle.com/c/sberbank-russian-housing-market> and <https://github.com/yandex-research/tabred>.

---

# Sanity datasets

All datasets are TabArena candidates: binary classification, ≤ 5000 rows, ≤ 30 features, < 30s per CatBoost fold (defaults), known upper bound.

| Role     | Name             | OpenML ID | Rows | Features | Metric  | Baseline AUC (CatBoost defaults, k=5 CV) | Notes |
| -------- | ---------------- | --------- | ---- | -------- | ------- | ---------------------------------------- | ----- |
| Anchor   | credit-g         | 31        | 1000 | 20       | roc_auc | ~0.78                                    | Mixed categorical/numeric. Classic. |
| Sanity A | diabetes (Pima)  | 37        | 768  | 8        | roc_auc | ~0.83                                    | All numeric. |
| Sanity B | ionosphere       | 59        | 351  | 34→30    | roc_auc | ~0.97                                    | Trimmed to top-30 features by variance. |

Datasets are downloaded on first use into `datasets/anchor/` as CSVs and gitignored.
Fetch them via:

```powershell
python -m experiments.baselines.fetch_datasets
```

Source: <https://www.openml.org/d/{ID}>.

## Why these

- **credit-g** as the anchor — most "interesting" baseline: heterogeneous types, AUC sensitive to categorical handling, well within the 30s/fold budget. We have a strong baseline (CatBoost defaults ~0.78) but headroom up to ~0.80 from feature engineering, so the Improve operator has work to do.
- **Pima diabetes** — purely numeric, simpler than the anchor. Sanity check that the loop also handles trivially-numeric pipelines.
- **Ionosphere** — high feature/row ratio, near the upper feature limit (trimmed). Sanity check on dimensionality handling.

## Closing-the-phase criteria refer to this file

Replace these numbers with measured values once `validate_phase_0.py` is run for the first time. Until then, treat them as targets.
