"""Anchor baseline: sberbank-housing regression with LinearRegression.

Target: log(price_doc / full_sq). Metric: RMSE (lower-is-better).
Split: TabRed default temporal split (train+val for training, test for evaluation).
EVAL_MODE and K_FOLDS env vars are ignored — temporal split is the only valid scheme.
Contract: see experiments/baselines/README.md.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "sberbank-housing"

X_num = pd.read_parquet(DATA_DIR / "X_num.parquet")
X_bin = pd.read_parquet(DATA_DIR / "X_bin.parquet")
Y = pd.read_parquet(DATA_DIR / "Y.parquet").iloc[:, 0]

with open(DATA_DIR / "splits.json") as f:
    splits = json.load(f)["splits"]["default"]

X = pd.concat([X_num, X_bin], axis=1).fillna(0.0)

train_idx = splits["train_idx"] + splits["val_idx"]
test_idx = splits["test_idx"]

model = LinearRegression()
model.fit(X.iloc[train_idx], Y.iloc[train_idx])
pred = model.predict(X.iloc[test_idx])
rmse = float(np.sqrt(mean_squared_error(Y.iloc[test_idx], pred)))

print(json.dumps({"score": rmse, "fold_scores": [rmse]}))
