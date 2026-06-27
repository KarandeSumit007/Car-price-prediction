import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# Load processed data
df = pd.read_csv(r"C:/Users/Sumit Karande/1Internpe/Task 2/processed_data.csv")

# Recover train/test split
train_df = df[df["split"] == 1].copy()
test_df = df[df["split"] == 0].copy()

# Remove split column
train_df.drop(columns=["split"], inplace=True)
test_df.drop(columns=["split"], inplace=True)

# Separate features and target
X_train = train_df.drop("Price", axis=1)
y_train = train_df["Price"]

X_test = test_df.drop("Price", axis=1)
y_test = test_df["Price"]

# log-transform target — same reasoning as rf_train.py, Price is right-skewed
y_train_log = np.log1p(y_train)

# Train model
gbm = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

gbm.fit(X_train, y_train_log)

# Predictions — back to ₹ scale before scoring
y_pred_log = gbm.predict(X_test)
y_pred = np.expm1(y_pred_log)

# Metrics (₹ scale)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("=" * 50)
print("Gradient Boosting Regressor")
print("=" * 50)
print(f"R² Score : {r2:.4f}")
print(f"MAE      : ₹{mae:,.2f}")
print(f"RMSE     : ₹{rmse:,.2f}")

for feature, importance in zip(X_train.columns, gbm.feature_importances_):  # was rf.feature_importances_ — bug, gbm is the model in this script
    print(f"{feature}: {importance:.4f}")

# Save model
with open(r"C:/Users/Sumit Karande/1Internpe/Task 2/GBM.pkl", "wb") as f:
    pickle.dump(gbm, f)

print("\nModel saved as GBM.pkl")