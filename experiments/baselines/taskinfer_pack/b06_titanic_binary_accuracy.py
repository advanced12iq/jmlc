"""Titanic-like binary classification with accuracy."""

import json

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATA_PATH = r"c:\datasets\titanic.csv"
df = pd.read_csv(DATA_PATH)
y = df["Survived"]
X = df.drop(columns=["Survived"])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
model = GradientBoostingClassifier(random_state=0).fit(X_tr, y_tr)
acc = float(accuracy_score(y_te, model.predict(X_te)))
print(json.dumps({"score": acc, "fold_scores": [acc]}))
