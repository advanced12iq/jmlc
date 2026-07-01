"""California housing regression with MAE."""

import json

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

X, y = fetch_california_housing(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
mae = float(mean_absolute_error(y_te, model.predict(X_te)))
print(json.dumps({"score": mae, "fold_scores": [mae]}))
