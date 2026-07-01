"""Logistic regression binary classification with ROC AUC."""

import json

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=2000, n_features=20, n_informative=10, n_classes=2, random_state=0
)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
scaler = StandardScaler().fit(X_tr)
model = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_tr), y_tr)
proba = model.predict_proba(scaler.transform(X_te))[:, 1]
score = float(roc_auc_score(y_te, proba))
print(json.dumps({"score": score, "fold_scores": [score]}))
