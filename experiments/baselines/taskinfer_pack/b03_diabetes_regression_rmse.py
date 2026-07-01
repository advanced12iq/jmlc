"""sklearn diabetes regression with RMSE."""

import json
import math

from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

data = load_diabetes(as_frame=True)
X, y = data.data, data.target

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
model = GradientBoostingRegressor(random_state=0).fit(X_tr, y_tr)
mse = mean_squared_error(y_te, model.predict(X_te))
rmse = float(math.sqrt(mse))
print(json.dumps({"score": rmse, "fold_scores": [rmse]}))
