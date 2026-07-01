"""Sanity B: Ionosphere (OpenML 59). 34 numeric features → trimmed to top-30 by variance."""

import json
import os
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

DATA_PATH = str(Path(__file__).resolve().parents[2] / "datasets" / "anchor" / "ionosphere.csv")

df = pd.read_csv(DATA_PATH)
target_col = "class"
y = (df[target_col].astype(str) == "g").astype(int)
X = df.drop(columns=[target_col])

variances = X.var(numeric_only=True).sort_values(ascending=False)
keep_cols = variances.head(30).index.tolist()
X = X[keep_cols]

mode = os.environ.get("AUTORESEARCH_EVAL_MODE", "fast")

if mode == "fast":
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=0
    )
    model = CatBoostClassifier(verbose=0, random_state=0)
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    score = float(roc_auc_score(y_te, proba))
    print(json.dumps({"score": score, "fold_scores": [score]}))
else:
    k = int(os.environ.get("AUTORESEARCH_K_FOLDS", "5"))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    fold_scores: list[float] = []
    for tr_idx, te_idx in skf.split(X, y):
        model = CatBoostClassifier(verbose=0, random_state=0)
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        proba = model.predict_proba(X.iloc[te_idx])[:, 1]
        fold_scores.append(float(roc_auc_score(y.iloc[te_idx], proba)))
    mean_score = float(sum(fold_scores) / len(fold_scores))
    print(json.dumps({"score": mean_score, "fold_scores": fold_scores}))
