"""Wine multiclass with macro-F1."""

import json

from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = load_wine(as_frame=True)
X, y = data.data, data.target

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
scaler = StandardScaler().fit(X_tr)
model = LogisticRegression(max_iter=2000).fit(scaler.transform(X_tr), y_tr)
preds = model.predict(scaler.transform(X_te))
score = float(f1_score(y_te, preds, average="macro"))
print(json.dumps({"score": score, "fold_scores": [score]}))
