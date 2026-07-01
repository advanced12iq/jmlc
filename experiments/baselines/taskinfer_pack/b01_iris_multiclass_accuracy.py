"""Iris multiclass classification with accuracy."""

import json
import os

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

data = load_iris(as_frame=True)
X, y = data.data, data.target

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
model = RandomForestClassifier(random_state=0)
model.fit(X_tr, y_tr)
score = float(accuracy_score(y_te, model.predict(X_te)))
print(json.dumps({"score": score, "fold_scores": [score]}))
