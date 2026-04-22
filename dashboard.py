import streamlit as st
import serial
import pandas as pd
import joblib
import time
from collections import deque
from streamlit_autorefresh import st_autorefresh
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from io import BytesIO
from datetime import datetime

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(page_title="AIML & IoT Vehicle Digital Twin", layout="wide")

# ===============================
# AUTO REFRESH
# ===============================
st_autorefresh(interval=2000, key="auto_refresh")

# ===============================
# CUSTOM CSS
# ===============================
st.markdown("""
    <style>
    .main-title {
        font-size: 42px;
        font-weight: 800;
        text-align: center;
        color: #0F4C81;
        margin-bottom: 5px;
    }
    .sub-title {
        font-size: 22px;
        text-align: center;
        color: #666;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# ===============================
# HEADER
# ===============================
st.markdown('<div class="main-title">🚗 AIML & IoT Project</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Digital Twin Based Vehicle Predictive Maintenance System</div>', unsafe_allow_html=True)
st.markdown("---")

# ===============================
# SETTINGS
# ===============================
PORT = "COM13"
BAUD = 115200

# ===============================
# LOAD MODELS
# ===============================
classifier = joblib.load("classifier_model.pkl")
regressor = joblib.load("regressor_model.pkl")

# ===============================
# SESSION STATE
# ===============================
if "ser" not in st.session_state:
    st.session_state.ser = None
if "connected" not in st.session_state:
    st.session_state.connected = False
if "last_valid_data" not in st.session_state:
    st.session_state.last_valid_data = None
if "miss_count" not in st.session_state:
    st.session_state.miss_count = 0

if "temp_history" not in st.session_state:
    st.session_state.temp_history = deque(maxlen=40)
    st.session_state.humidity_history = deque(maxlen=40)
    st.session_state.vibration_history = deque(maxlen=40)
    st.session_state.health_history = deque(maxlen=40)
    st.session_state.gyro_history = deque(maxlen=40)
    st.session_state.risk_history = deque(maxlen=40)
    st.session_state.status_history = deque(maxlen=7)
    st.session_state.sensor_window = deque(maxlen=5)

# ===============================
# SERIAL FUNCTIONS
# ===============================
def connect_serial():
    try:
        if st.session_state.ser is None or not st.session_state.ser.is_open:
            st.session_state.ser = serial.Serial(PORT, BAUD, timeout=1)
            time.sleep(2)
        st.session_state.connected = True
        return True, None
    except Exception as e:
        st.session_state.connected = False
        return False, str(e)

def disconnect_serial():
    try:
        if st.session_state.ser and st.session_state.ser.is_open:
            st.session_state.ser.close()
    except:
        pass
    st.session_state.ser = None
    st.session_state.connected = False

# ===============================
# TOP CONTROLS
# ===============================
c1, c2, c3 = st.columns([1, 1, 3])

with c1:
    if st.button("🔌 Reconnect"):
        disconnect_serial()
        ok, err = connect_serial()
        if ok:
            st.success(f"Connected to {PORT}")
        else:
            st.error(f"Could not connect to {PORT}: {err}")

with c2:
    if st.button("❌ Disconnect"):
        disconnect_serial()
        st.warning("Disconnected from NodeMCU")

with c3:
    if st.session_state.connected:
        st.info(f"📡 Live Monitoring Active | Port: {PORT} | Refresh: 2 sec")
    else:
        st.warning("⚠ Device not connected")

# ===============================
# AUTO CONNECT
# ===============================
if not st.session_state.connected:
    ok, err = connect_serial()
    if not ok:
        st.error(f"❌ Could not connect to NodeMCU on {PORT}.")
        st.write("- Close Arduino Serial Monitor")
        st.write("- Close live_prediction.py")
        st.write("- Replug NodeMCU")
        st.write("- Check COM port")
        st.stop()

# ===============================
# READ SERIAL DATA
# ===============================
def read_valid_line():
    ser = st.session_state.ser
    if ser is None or not ser.is_open:
        return None

    for _ in range(5):
        try:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            if "Sensor Error" in line or "MPU6050" in line:
                continue
            parts = line.split(",")
            if len(parts) == 10:
                return parts
        except:
            continue
    return None

# ===============================
# PDF REPORT GENERATOR
# ===============================
def generate_pdf_report(report_data):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 20 * mm

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(20 * mm, y, "Vehicle Diagnostic & Predictive Maintenance Report")
    y -= 10 * mm

    pdf.setFont("Helvetica", 11)
    pdf.drawString(20 * mm, y, f"Generated On: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}")
    y -= 10 * mm

    pdf.setFont("Helvetica", 10)
    for line in report_data.split("\n"):
        if y < 20 * mm:
            pdf.showPage()
            pdf.setFont("Helvetica", 10)
            y = height - 20 * mm
        pdf.drawString(20 * mm, y, line[:115])
        y -= 6 * mm

    pdf.save()
    buffer.seek(0)
    return buffer

# ===============================
# GET DATA
# ===============================
values = read_valid_line()

if values:
    st.session_state.last_valid_data = values
    st.session_state.miss_count = 0
else:
    st.session_state.miss_count += 1
    values = st.session_state.last_valid_data

# ===============================
# MAIN DASHBOARD
# ===============================
if values:
    dht_temp = float(values[0])
    dht_hum = float(values[1])
    mpu_temp = float(values[2])
    acc_x = float(values[3])
    acc_y = float(values[4])
    acc_z = float(values[5])
    gyro_x = float(values[6])
    gyro_y = float(values[7])
    gyro_z = float(values[8])
    vibration = float(values[9])

    # Rolling window
    st.session_state.sensor_window.append({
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
    })

    avg_df = pd.DataFrame(list(st.session_state.sensor_window)).mean().to_frame().T

    avg_temp = avg_df["dht_temp"].iloc[0]
    avg_hum = avg_df["dht_hum"].iloc[0]
    avg_mpu_temp = avg_df["mpu_temp"].iloc[0]
    avg_vibration = avg_df["vibration"].iloc[0]
    avg_gyro = (abs(avg_df["gyro_x"].iloc[0]) + abs(avg_df["gyro_y"].iloc[0]) + abs(avg_df["gyro_z"].iloc[0])) / 3

    # ===============================
    # ML SUPPORT (not main decision now)
    # ===============================
    ml_input = avg_df.copy()

    # Normalize vibration to old model-like scale
    ml_input["vibration"] = ml_input["vibration"].clip(upper=2.0)

    ml_status = classifier.predict(ml_input)[0]
    health_score = regressor.predict(ml_input)[0]

    # ===============================
    # REALISTIC LIVE LOGIC
    # ===============================
    severity = 0
    detected_issues = []

    # Temperature
    if avg_temp > 45:
        severity += 3
        detected_issues.append("High operating temperature detected")
    elif avg_temp > 38:
        severity += 1
        detected_issues.append("Moderate temperature rise observed")

    # Real vibration thresholds (NEW)
    if avg_vibration > 8:
        severity += 4
        detected_issues.append("Severe vibration detected")
    elif avg_vibration > 4:
        severity += 2
        detected_issues.append("Abnormal vibration pattern observed")
    elif avg_vibration > 1.5:
        severity += 1
        detected_issues.append("Mild vibration disturbance observed")

    # Gyro disturbance
    if avg_gyro > 3:
        severity += 2
        detected_issues.append("Abnormal motion / rotational instability detected")
    elif avg_gyro > 1:
        severity += 1
        detected_issues.append("Moderate rotational disturbance observed")

    # Health score support
    if health_score < 45:
        severity += 2
        detected_issues.append("AI-estimated vehicle health is below safe level")
    elif health_score < 70:
        severity += 1
        detected_issues.append("Vehicle health score slightly reduced")

    if len(detected_issues) == 0:
        detected_issues.append("No significant abnormality detected")

    # Final status
    if severity <= 2:
        final_status = "NORMAL"
    elif severity <= 5:
        final_status = "WARNING"
    else:
        final_status = "CRITICAL"

    st.session_state.status_history.append(final_status)

    if len(st.session_state.status_history) >= 5:
        final_status = max(set(st.session_state.status_history), key=st.session_state.status_history.count)

    confidence = max(65, min(99, int(100 - severity * 5)))
    risk_score = min(100, severity * 12 + int((100 - health_score) * 0.5))

    # Recommendation logic
    if final_status == "NORMAL":
        recommendation = """
Vehicle condition is healthy and stable.
No immediate service action is required.
Routine inspection and preventive maintenance are sufficient.
"""
        probable_cause = "Vehicle operating under normal thermal and mechanical conditions."
        action_priority = "Low"

    elif final_status == "WARNING":
        recommendation = """
Early signs of abnormality have been detected.
Preventive inspection is recommended to avoid future failure.
Vehicle may continue operation for limited use, but service should be scheduled soon.
"""
        probable_cause = "Possible vibration imbalance, mounting looseness, or moderate dynamic disturbance."
        action_priority = "Medium"

    else:
        recommendation = """
Critical abnormality has been detected.
Immediate servicing is strongly recommended.
Vehicle should be inspected before continued operation.
"""
        probable_cause = "Severe vibration, structural disturbance, abnormal motion, or system degradation."
        action_priority = "High"

    # Save history
    st.session_state.temp_history.append(avg_temp)
    st.session_state.humidity_history.append(avg_hum)
    st.session_state.vibration_history.append(avg_vibration)
    st.session_state.health_history.append(health_score)
    st.session_state.gyro_history.append(avg_gyro)
    st.session_state.risk_history.append(risk_score)

    # ===============================
    # CONNECTION STATUS
    # ===============================
    if st.session_state.miss_count == 0:
        st.success("🟢 Sensor Stream Stable")
    elif st.session_state.miss_count <= 2:
        st.warning("🟡 Temporary sensor packet miss detected")
    else:
        st.error("🔴 Sensor stream unstable / reconnect may be needed")

    st.markdown("---")

    # ===============================
    # LIVE METRICS
    # ===============================
    st.subheader("📊 Live Vehicle Parameters")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("🌡 Temp", f"{avg_temp:.2f} °C")
    m2.metric("💧 Humidity", f"{avg_hum:.2f} %")
    m3.metric("🔥 MPU Temp", f"{avg_mpu_temp:.2f} °C")
    m4.metric("📳 Vibration", f"{avg_vibration:.2f}")
    m5.metric("❤️ Health Score", f"{health_score:.2f}")
    m6.metric("⚠ Risk Score", f"{risk_score}%")

    st.markdown("---")

    # ===============================
    # STATUS SECTION
    # ===============================
    left, mid, right = st.columns([1.2, 1, 1])

    with left:
        st.subheader("🚦 Vehicle Status")
        if final_status == "NORMAL":
            st.success(f"✅ {final_status}")
        elif final_status == "WARNING":
            st.warning(f"⚠️ {final_status}")
        else:
            st.error(f"🚨 {final_status}")

    with mid:
        st.subheader("🎯 Confidence")
        st.info(f"{confidence}%")

    with right:
        st.subheader("🔧 Service Priority")
        if action_priority == "Low":
            st.success(action_priority)
        elif action_priority == "Medium":
            st.warning(action_priority)
        else:
            st.error(action_priority)

    st.markdown("---")

    # ===============================
    # LIVE GRAPHS
    # ===============================
    st.subheader("📈 Real-Time Trends")

    g1, g2 = st.columns(2)
    g3, g4 = st.columns(2)
    g5, g6 = st.columns(2)

    with g1:
        st.write("### Temperature Trend")
        st.line_chart(list(st.session_state.temp_history))

    with g2:
        st.write("### Humidity Trend")
        st.line_chart(list(st.session_state.humidity_history))

    with g3:
        st.write("### Vibration Trend")
        st.line_chart(list(st.session_state.vibration_history))

    with g4:
        st.write("### Health Score Trend")
        st.line_chart(list(st.session_state.health_history))

    with g5:
        st.write("### Gyroscope Activity Trend")
        st.line_chart(list(st.session_state.gyro_history))

    with g6:
        st.write("### Risk Score Trend")
        st.line_chart(list(st.session_state.risk_history))

    st.markdown("---")

    # ===============================
    # SENSOR TABLES
    # ===============================
    s1, s2 = st.columns(2)

    with s1:
        st.subheader("📡 Raw Sensor Readings")
        raw_df = pd.DataFrame({
            "Sensor": ["DHT Temp", "Humidity", "MPU Temp", "Acc X", "Acc Y", "Acc Z", "Gyro X", "Gyro Y", "Gyro Z", "Dynamic Vibration"],
            "Value": [dht_temp, dht_hum, mpu_temp, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, vibration]
        })
        st.dataframe(raw_df, use_container_width=True)

    with s2:
        st.subheader("🧠 Stabilized Sensor Readings")
        stable_df = pd.DataFrame({
            "Sensor": ["Avg Temp", "Avg Humidity", "Avg MPU Temp", "Avg Acc X", "Avg Acc Y", "Avg Acc Z", "Avg Gyro X", "Avg Gyro Y", "Avg Gyro Z", "Avg Dynamic Vibration"],
            "Value": [
                avg_temp, avg_hum, avg_mpu_temp,
                avg_df["acc_x"].iloc[0], avg_df["acc_y"].iloc[0], avg_df["acc_z"].iloc[0],
                avg_df["gyro_x"].iloc[0], avg_df["gyro_y"].iloc[0], avg_df["gyro_z"].iloc[0],
                avg_vibration
            ]
        })
        st.dataframe(stable_df, use_container_width=True)

    st.markdown("---")

    # ===============================
    # AI ANALYSIS
    # ===============================
    a1, a2 = st.columns([1.2, 1])

    with a1:
        st.subheader("🧠 AI Diagnostic Interpretation")
        for issue in detected_issues:
            st.write(f"- {issue}")
        st.write(f"**Probable Cause:** {probable_cause}")

    with a2:
        st.subheader("🛠 Maintenance Recommendation")
        st.write(recommendation)

    st.markdown("---")

    # ===============================
    # DIGITAL TWIN SUMMARY
    # ===============================
    st.subheader("🚘 Digital Twin Summary")
    st.write(f"""
This dashboard represents a **Digital Twin** of the physical vehicle system.

### AI + IoT Interpretation:
- **Raw ML Prediction:** **{ml_status}**
- **Final Stabilized Status:** **{final_status}**
- **Health Score:** **{health_score:.2f}**
- **Risk Score:** **{risk_score}%**
- **Confidence Level:** **{confidence}%**

This system combines:
- **IoT sensor acquisition**
- **Machine learning classification**
- **Machine learning regression**
- **Dynamic vibration detection**
- **Rolling average stabilization**
- **Fault severity interpretation**
- **Predictive maintenance recommendation**
""")

    st.markdown("---")

    # ===============================
    # DETAILED REPORT
    # ===============================
    st.subheader("📄 Detailed AI Generated Diagnostic Report")

    report_text = f"""
VEHICLE DIAGNOSTIC & PREDICTIVE MAINTENANCE REPORT
==================================================

Generated On:
{datetime.now().strftime('%d-%m-%Y %H:%M:%S')}

1. EXECUTIVE SUMMARY
--------------------
This report presents the live health condition of the monitored vehicle system
based on real-time IoT sensor readings and AI-based predictive maintenance analysis.

Final Vehicle Status     : {final_status}
Raw ML Classification    : {ml_status}
Health Score             : {health_score:.2f} / 100
Risk Score               : {risk_score} / 100
Confidence Level         : {confidence} %
Service Priority         : {action_priority}

2. REAL-TIME SENSOR CONDITION OVERVIEW
--------------------------------------
Average Temperature      : {avg_temp:.2f} °C
Average Humidity         : {avg_hum:.2f} %
MPU Temperature          : {avg_mpu_temp:.2f} °C
Average Dynamic Vibration: {avg_vibration:.2f}
Average Gyro Activity    : {avg_gyro:.2f}

3. RAW SENSOR SNAPSHOT
----------------------
DHT Temperature          : {dht_temp:.2f}
Humidity                 : {dht_hum:.2f}
MPU Temperature          : {mpu_temp:.2f}
Acceleration X           : {acc_x:.3f}
Acceleration Y           : {acc_y:.3f}
Acceleration Z           : {acc_z:.3f}
Gyroscope X              : {gyro_x:.3f}
Gyroscope Y              : {gyro_y:.3f}
Gyroscope Z              : {gyro_z:.3f}
Instant Dynamic Vibration: {vibration:.2f}

4. STABILIZED SENSOR ANALYSIS
-----------------------------
Average Acceleration X   : {avg_df["acc_x"].iloc[0]:.3f}
Average Acceleration Y   : {avg_df["acc_y"].iloc[0]:.3f}
Average Acceleration Z   : {avg_df["acc_z"].iloc[0]:.3f}
Average Gyroscope X      : {avg_df["gyro_x"].iloc[0]:.3f}
Average Gyroscope Y      : {avg_df["gyro_y"].iloc[0]:.3f}
Average Gyroscope Z      : {avg_df["gyro_z"].iloc[0]:.3f}

These stabilized values are calculated using rolling average logic to reduce
false alerts caused by temporary sensor spikes or short-duration disturbances.

5. DETECTED OBSERVATIONS
------------------------
{chr(10).join([f"- {issue}" for issue in detected_issues])}

6. AI INTERPRETATION
--------------------
The AI system used:
- a classification model to estimate operating condition
- a regression model to estimate health score
- a real-time severity analysis model using dynamic vibration and motion thresholds

This hybrid AI + rule-based system improves real-world interpretability and
helps convert raw sensor signals into practical maintenance decisions.

7. PROBABLE ROOT CAUSE ANALYSIS
-------------------------------
{probable_cause}

The observed abnormality, if present, may be linked to:
- excessive vibration due to instability
- dynamic motion imbalance
- possible mechanical looseness
- early structural or operational degradation

8. MAINTENANCE RECOMMENDATION
-----------------------------
{recommendation.strip()}

9. SERVICE CENTER ACTION PLAN
-----------------------------
Suggested Technician Actions:
- inspect vibration-sensitive components
- verify mounting stability
- inspect mechanical balancing
- verify operating thermal conditions
- check dynamic motion consistency
- perform preventive maintenance if abnormality persists

10. CUSTOMER / OWNER SUMMARY
----------------------------
This report helps determine whether the vehicle is:
- operating normally
- showing early abnormal behavior
- requiring urgent inspection

This supports:
- predictive maintenance
- reduced unexpected breakdown risk
- easier technician diagnosis
- improved maintenance planning

11. SYSTEM NOTE
---------------
This report is generated using a Digital Twin framework that mirrors
the physical vehicle condition through live IoT sensing and AI interpretation.

==================================================
END OF REPORT
"""

    st.text_area("Detailed Report Preview", report_text, height=550)

    pdf_buffer = generate_pdf_report(report_text)

    st.download_button(
        label="📥 Download Detailed PDF Report",
        data=pdf_buffer,
        file_name="vehicle_diagnostic_report.pdf",
        mime="application/pdf"
    )

else:
    st.warning("⚠️ Waiting for valid sensor data from NodeMCU...")