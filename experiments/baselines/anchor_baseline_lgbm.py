"""Anchor baseline v2: adult (census-income) binary classification with LightGBM.

Deliberately suboptimal to leave headroom for LLM improvements:
  - Categorical columns label-encoded with OrdinalEncoder (target encoding helps)
  - No feature engineering (interaction terms, polynomial features)
  - No missing-value indicators; median/mode impute only
  - Conservative LightGBM params: 100 trees, num_leaves=31, no tuning
  - No class-weight adjustment despite slight imbalance (~24% positive)

Starting AUC ≈ 0.925. Improvement axes for the agent:
  1. Categorical encoding: OrdinalEncoder → TargetEncoder → one-hot for low-card
  2. Feature interactions: age×hours_per_week, education_num×occupation groups
  3. Hyperparameter tuning: num_leaves, min_child_samples, learning_rate
  4. More estimators with early stopping
  5. Ensemble with CatBoost or XGBoost

Metric: ROC-AUC, maximize. Expected ceiling ~0.937 with full tuning.

Contract: see experiments/baselines/README.md.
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

DATA_PATH = str(Path(__file__).resolve().parents[2] / "datasets" / "anchor" / "adult.csv")

# --- load ---
df = pd.read_csv(DATA_PATH).dropna()
y = (df["class"].str.strip() == ">50K").astype(int)
X = df.drop(columns=["class"])

# --- preprocess ---
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

X[num_cols] = X[num_cols].fillna(X[num_cols].median())
X[cat_cols] = X[cat_cols].fillna(X[cat_cols].mode().iloc[0])

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X[cat_cols] = enc.fit_transform(X[cat_cols])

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
    score = float(roc_auc_score(y_te, proba))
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
        fold_scores.append(float(roc_auc_score(y.iloc[te_idx], proba)))
    mean_score = float(sum(fold_scores) / len(fold_scores))
    print(json.dumps({"score": mean_score, "fold_scores": fold_scores}))
