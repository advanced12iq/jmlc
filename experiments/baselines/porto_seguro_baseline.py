"""Porto Seguro Safe Driver Prediction — binary classification, Normalized Gini.

Baseline is intentionally suboptimal to leave headroom for LLM improvements:
  - Missing sentinel (-1) filled with median; no indicator columns added
  - ps_calc_* features kept (empirically noisy — dropping them helps)
  - Categorical columns ordinal-encoded (target encoding would be better)
  - LightGBM with conservative defaults: num_leaves=31, n_estimators=100
  - No feature interactions, no class-imbalance handling

Dataset: reads train_sample.parquet (~60k rows, 10% stratified sample).
Pre-built by fetch_porto_seguro.py to avoid slow CSV reads on each eval.
Metric: Normalized Gini = 2 * ROC-AUC - 1. Range [0, 1], maximize.
Baseline Gini ≈ 0.255–0.270; room to grow toward ~0.285–0.295 with tuning.

Download once: python experiments/baselines/fetch_porto_seguro.py
"""

import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder

DATA_PATH = str(Path(__file__).resolve().parents[2] / "datasets" / "porto_seguro" / "train_sample.parquet")

# --- load (fast: parquet ~3 MB vs full CSV ~58 MB) ---
df = pd.read_parquet(DATA_PATH)
y = df["target"].astype(int)
X = df.drop(columns=["id", "target"])
X = X.reset_index(drop=True)
y = y.reset_index(drop=True)

# --- preprocess ---
X = X.replace(-1, np.nan)

cat_cols = [c for c in X.columns if c.endswith("_cat")]
num_cols = [c for c in X.columns if c not in cat_cols]

X[num_cols] = X[num_cols].fillna(X[num_cols].median())
X[cat_cols] = X[cat_cols].fillna(X[cat_cols].mode().iloc[0])

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X[cat_cols] = enc.fit_transform(X[cat_cols])


def normalized_gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return 2.0 * float(roc_auc_score(y_true, y_score)) - 1.0


# --- evaluate ---
mode = os.environ.get("AUTORESEARCH_EVAL_MODE", "fast")

if mode == "fast":
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=0
    )
    model = lgb.LGBMClassifier(
        n_estimators=100, learning_rate=0.05, num_leaves=31,
        random_state=0, verbose=-1,
    )
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    score = normalized_gini(y_te, proba)
    print(json.dumps({"score": score, "fold_scores": [score]}))
else:
    k = int(os.environ.get("AUTORESEARCH_K_FOLDS", "5"))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    fold_scores: list[float] = []
    for tr_idx, te_idx in skf.split(X, y):
        model = lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.05, num_leaves=31,
            random_state=0, verbose=-1,
        )
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        proba = model.predict_proba(X.iloc[te_idx])[:, 1]
        fold_scores.append(normalized_gini(y.iloc[te_idx], proba))
    mean_score = float(sum(fold_scores) / len(fold_scores))
    print(json.dumps({"score": mean_score, "fold_scores": fold_scores}))
