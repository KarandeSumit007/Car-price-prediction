import pandas as pd
import numpy as np
import pickle

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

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

# log-transform target — Price is right-skewed (per EDA), so training on log
# scale keeps the few high-price cars from dominating the loss
y_train_log = np.log1p(y_train)

# Train model
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train_log)

# Predictions — model outputs log scale, convert back before scoring
y_pred_log = rf.predict(X_test)
y_pred = np.expm1(y_pred_log)

# Evaluation (₹ scale — y_test was never log-transformed)
print("R² Score :", r2_score(y_test, y_pred))
print("MAE      :", mean_absolute_error(y_test, y_pred))
print("RMSE     :", mean_squared_error(y_test, y_pred) ** 0.5)

for feature, importance in zip(X_train.columns, rf.feature_importances_):
    print(f"{feature}: {importance:.4f}")

# Save model
with open(r"C:/Users/Sumit Karande/1Internpe/Task 2/randomforest.pkl", "wb") as f:
    pickle.dump(rf, f)

print("\nModel saved as randomforest.pkl")