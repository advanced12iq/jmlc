"""Binary classification with LightGBM and ROC AUC."""

import json

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

DATA_PATH = r"c:\data\adult.csv"
df = pd.read_csv(DATA_PATH)
y = (df["income"] == ">50K").astype(int)
X = df.drop(columns=["income"])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
fold_scores = []
for tr, te in skf.split(X, y):
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=0)
    model.fit(X.iloc[tr], y.iloc[tr])
    proba = model.predict_proba(X.iloc[te])[:, 1]
    fold_scores.append(float(roc_auc_score(y.iloc[te], proba)))
mean = float(sum(fold_scores) / len(fold_scores))
print(json.dumps({"score": mean, "fold_scores": fold_scores}))
