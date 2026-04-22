import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score

# ==============================
# STEP 1: Load Dataset
# ==============================
df = pd.read_csv("vehicle_dataset_generated.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# ==============================
# STEP 2: Add Health Score Column
# ==============================
def assign_health_score(status):
    if status == "NORMAL":
        return np.random.randint(80, 101)   # 80 to 100
    elif status == "WARNING":
        return np.random.randint(50, 80)    # 50 to 79
    elif status == "CRITICAL":
        return np.random.randint(0, 50)     # 0 to 49
    else:
        return 0

df["health_score"] = df["status"].apply(assign_health_score)

print("\nHealth Score Added!")
print(df[["status", "health_score"]].head())

# ==============================
# STEP 3: Features
# ==============================
feature_columns = [
    "dht_temp", "dht_hum", "mpu_temp",
    "acc_x", "acc_y", "acc_z",
    "gyro_x", "gyro_y", "gyro_z",
    "vibration"
]

X = df[feature_columns]

# ==============================
# STEP 4: Classification Model
# ==============================
y_class = df["status"]

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_class, test_size=0.2, random_state=42
)

classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train_c, y_train_c)

y_pred_c = classifier.predict(X_test_c)

print("\n==============================")
print("CLASSIFICATION RESULTS")
print("==============================")
print("Accuracy:", accuracy_score(y_test_c, y_pred_c))
print("\nClassification Report:\n")
print(classification_report(y_test_c, y_pred_c))

# Save classification model
joblib.dump(classifier, "classifier_model.pkl")
print("Classification model saved as classifier_model.pkl")

# ==============================
# STEP 5: Regression Model
# ==============================
y_reg = df["health_score"]

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

regressor = RandomForestRegressor(n_estimators=100, random_state=42)
regressor.fit(X_train_r, y_train_r)

y_pred_r = regressor.predict(X_test_r)

print("\n==============================")
print("REGRESSION RESULTS")
print("==============================")
print("MAE:", mean_absolute_error(y_test_r, y_pred_r))
print("R2 Score:", r2_score(y_test_r, y_pred_r))

# Save regression model
joblib.dump(regressor, "regressor_model.pkl")
print("Regression model saved as regressor_model.pkl")

# ==============================
# STEP 6: Save Updated Dataset
# ==============================
df.to_csv("vehicle_predictive_maintenance_with_health_score.csv", index=False)
print("\nUpdated dataset saved as vehicle_predictive_maintenance_with_health_score.csv")

print("\nAll Done Successfully!")