import serial
import pandas as pd
import joblib
import math
import time

# ===============================
# LOAD MODELS
# ===============================
classifier = joblib.load("classifier_model.pkl")
regressor = joblib.load("regressor_model.pkl")

print("Models Loaded Successfully!")

# ===============================
# SERIAL PORT SETTINGS
# ===============================
PORT = "COM13"   # Change if needed
BAUD = 115200

try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)
    print(f"Connected to NodeMCU on {PORT}...\n")
except Exception as e:
    print("Could not connect to serial port.")
    print("Make sure Serial Monitor is CLOSED.")
    print("Error:", e)
    exit()

# ===============================
# LIVE PREDICTION LOOP
# ===============================
while True:
    try:
        # Ignore bad bytes safely
        line = ser.readline().decode("utf-8", errors="ignore").strip()

        if not line:
            continue

        if "Sensor Error" in line or "MPU6050" in line:
            continue

        values = line.split(",")

        if len(values) != 9:
            continue

        # Read sensor values
        dht_temp = float(values[0])
        dht_hum = float(values[1])
        mpu_temp = float(values[2])
        acc_x = float(values[3])
        acc_y = float(values[4])
        acc_z = float(values[5])
        gyro_x = float(values[6])
        gyro_y = float(values[7])
        gyro_z = float(values[8])

        # Calculate vibration
        vibration = math.sqrt(acc_x**2 + acc_y**2 + acc_z**2)

        # Create DataFrame with proper feature names
        input_data = pd.DataFrame([{
            "dht_temp": dht_temp,
            "dht_hum": dht_hum,
            "mpu_temp": mpu_temp,
            "acc_x": acc_x,
            "acc_y": acc_y,
            "acc_z": acc_z,
            "gyro_x": gyro_x,
            "gyro_y": gyro_y,
            "gyro_z": gyro_z,
            "vibration": vibration
        }])

        # Predictions
        status = classifier.predict(input_data)[0]
        health_score = regressor.predict(input_data)[0]

        # ===============================
        # OUTPUT
        # ===============================
        print("===================================")
        print(f"Temperature   : {dht_temp:.2f} °C")
        print(f"Humidity      : {dht_hum:.2f} %")
        print(f"MPU Temp      : {mpu_temp:.2f} °C")
        print(f"Acc X         : {acc_x:.2f}")
        print(f"Acc Y         : {acc_y:.2f}")
        print(f"Acc Z         : {acc_z:.2f}")
        print(f"Gyro X        : {gyro_x:.2f}")
        print(f"Gyro Y        : {gyro_y:.2f}")
        print(f"Gyro Z        : {gyro_z:.2f}")
        print(f"Vibration     : {vibration:.3f}")
        print(f"Status        : {status}")
        print(f"Health Score  : {health_score:.2f}")

        if status == "NORMAL":
            print("Advice        : Vehicle is Healthy ✅")
        elif status == "WARNING":
            print("Advice        : Check vehicle soon ⚠️")
        else:
            print("Advice        : Immediate Maintenance 🚨")

        print("===================================\n")

    except Exception as e:
        print("Runtime Error:", e)