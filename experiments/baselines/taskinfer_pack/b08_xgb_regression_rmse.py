"""Regression with XGBoost and RMSE."""

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

DATA_PATH = r"c:\data\house_prices.csv"
df = pd.read_csv(DATA_PATH)
y = df["SalePrice"]
X = df.drop(columns=["SalePrice"])

kf = KFold(n_splits=5, shuffle=True, random_state=0)
fold_scores = []
for tr, te in kf.split(X):
    model = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, random_state=0)
    model.fit(X.iloc[tr], y.iloc[tr])
    mse = mean_squared_error(y.iloc[te], model.predict(X.iloc[te]))
    fold_scores.append(float(np.sqrt(mse)))
mean = float(sum(fold_scores) / len(fold_scores))
print(json.dumps({"score": mean, "fold_scores": fold_scores}))
