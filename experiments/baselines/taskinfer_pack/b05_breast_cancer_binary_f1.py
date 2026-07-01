"""Breast cancer binary classification with F1."""

import json

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = []
for tr, te in skf.split(X, y):
    pipe.fit(X[tr], y[tr])
    scores.append(float(f1_score(y[te], pipe.predict(X[te]))))
mean = float(sum(scores) / len(scores))
print(json.dumps({"score": mean, "fold_scores": scores}))
