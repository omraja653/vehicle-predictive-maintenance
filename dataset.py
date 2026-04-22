import pandas as pd
import numpy as np
import math

# ===============================
# SETTINGS
# ===============================
ROWS_PER_CLASS = 4000   # 4000 NORMAL + 4000 WARNING + 4000 CRITICAL = 12000 total

np.random.seed(42)

# ===============================
# FUNCTION TO GENERATE DATA
# ===============================
def generate_data(n, label):
    if label == "NORMAL":
        dht_temp = np.random.uniform(26, 34, n)
        dht_hum = np.random.uniform(40, 65, n)
        mpu_temp = np.random.uniform(28, 36, n)

        acc_x = np.random.normal(0.02, 0.08, n)
        acc_y = np.random.normal(0.01, 0.08, n)
        acc_z = np.random.normal(1.00, 0.06, n)

        gyro_x = np.random.normal(0.3, 1.2, n)
        gyro_y = np.random.normal(0.2, 1.2, n)
        gyro_z = np.random.normal(0.1, 1.2, n)

    elif label == "WARNING":
        dht_temp = np.random.uniform(33, 42, n)
        dht_hum = np.random.uniform(45, 75, n)
        mpu_temp = np.random.uniform(35, 45, n)

        acc_x = np.random.normal(0.25, 0.25, n)
        acc_y = np.random.normal(0.20, 0.25, n)
        acc_z = np.random.normal(1.25, 0.20, n)

        gyro_x = np.random.normal(6, 4, n)
        gyro_y = np.random.normal(5, 4, n)
        gyro_z = np.random.normal(4, 4, n)

    elif label == "CRITICAL":
        dht_temp = np.random.uniform(40, 58, n)
        dht_hum = np.random.uniform(50, 85, n)
        mpu_temp = np.random.uniform(43, 60, n)

        acc_x = np.random.normal(0.80, 0.50, n)
        acc_y = np.random.normal(0.75, 0.50, n)
        acc_z = np.random.normal(1.80, 0.45, n)

        gyro_x = np.random.normal(18, 10, n)
        gyro_y = np.random.normal(16, 10, n)
        gyro_z = np.random.normal(15, 10, n)

    # Calculate vibration
    vibration = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)

    df = pd.DataFrame({
        "dht_temp": np.round(dht_temp, 2),
        "dht_hum": np.round(dht_hum, 2),
        "mpu_temp": np.round(mpu_temp, 2),
        "acc_x": np.round(acc_x, 3),
        "acc_y": np.round(acc_y, 3),
        "acc_z": np.round(acc_z, 3),
        "gyro_x": np.round(gyro_x, 3),
        "gyro_y": np.round(gyro_y, 3),
        "gyro_z": np.round(gyro_z, 3),
        "vibration": np.round(vibration, 3),
        "status": label
    })

    return df

# ===============================
# GENERATE DATA
# ===============================
print("Generating dataset...")

df_normal = generate_data(ROWS_PER_CLASS, "NORMAL")
df_warning = generate_data(ROWS_PER_CLASS, "WARNING")
df_critical = generate_data(ROWS_PER_CLASS, "CRITICAL")

# Combine all
df = pd.concat([df_normal, df_warning, df_critical], ignore_index=True)

# Shuffle dataset
df = df.sample(frac=1).reset_index(drop=True)

# ===============================
# SAVE FILE
# ===============================
file_name = "vehicle_dataset_generated.csv"
df.to_csv(file_name, index=False)

print("\nDataset Generated Successfully!")
print("Saved as:", file_name)
print("\nTotal Rows:", len(df))

print("\nSample Data:")
print(df.head())