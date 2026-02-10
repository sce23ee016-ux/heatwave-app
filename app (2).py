import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import joblib

# -----------------------------
# Load Model (if available)
# -----------------------------
try:
    model = joblib.load("heatwave_model.pkl")
except:
    model = None

# -----------------------------
# Title
# -----------------------------
st.title("🌡️ Advanced Heat Wave Prediction System")
st.caption("30-Day Climate Analysis → 7-Day Forecast")

# -----------------------------
# 30-Day Input Section
# -----------------------------
st.header("📅 Enter Last 30 Days Temperature Data")

temps_30 = []

cols = st.columns(5)

for i in range(30):
    with cols[i % 5]:
        t = st.number_input(
            f"Day {i+1} (°C)",
            min_value=20.0,
            max_value=55.0,
            value=35.0,
            key=f"d{i}"
        )
        temps_30.append(t)

# Extra weather factors
st.subheader("Additional Climate Factors")

humidity = st.number_input("Avg Humidity (%)", 10.0, 100.0, 60.0)
rainfall = st.number_input("Total Rainfall (mm)", 0.0, 500.0, 5.0)
wind = st.number_input("Avg Wind Speed (km/h)", 0.0, 50.0, 10.0)

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("🔮 Predict Next 7 Days Heat Wave Risk"):

    st.subheader("Prediction Results")

    # Convert to array
    temps_array = np.array(temps_30)

    # -------------------------
    # If ML model exists
    # -------------------------
    if model is not None:
        data = np.array([list(temps_30) + [humidity, rainfall, wind]])
        preds = model.predict(data)
        prob = model.predict_proba(data)[0][1]
    else:
        # Rule-based fallback
        avg_temp = np.mean(temps_array)
        prob = avg_temp / 50
        preds = [1 if prob > 0.6 else 0]

    # -------------------------
    # Generate 7-Day Forecast
    # -------------------------
    future_preds = []
    future_probs = []

    base_temp = np.mean(temps_array[-7:])

    for i in range(7):
        temp_variation = np.random.uniform(-1.5, 2.5)
        simulated_temp = base_temp + temp_variation

        p = simulated_temp / 50
        future_probs.append(p)

        if p > 0.6:
            future_preds.append(1)
        else:
            future_preds.append(0)

    # -------------------------
    # Display Results
    # -------------------------
    for i in range(7):
        if future_preds[i] == 1:
            st.error(
                f"Day {i+1}: 🔥 Heat Wave Likely "
                f"({future_probs[i]*100:.2f}%)"
            )
        else:
            st.success(
                f"Day {i+1}: ✅ No Heat Wave "
                f"({future_probs[i]*100:.2f}%)"
            )

    # -------------------------
    # Graph — Last 30 Days
    # -------------------------
    st.subheader("📊 Last 30 Days Temperature Trend")

    fig1, ax1 = plt.subplots()
    ax1.plot(range(1,31), temps_30, marker='o')
    ax1.set_xlabel("Days")
    ax1.set_ylabel("Temperature (°C)")
    st.pyplot(fig1)

    # -------------------------
    # Graph — Next 7 Days
    # -------------------------
    st.subheader("🔮 Forecast Temperature Trend")

    future_temps = [
        base_temp + np.random.uniform(-1.5, 2.5)
        for _ in range(7)
    ]

    fig2, ax2 = plt.subplots()
    ax2.plot(range(1,8), future_temps, marker='o')
    ax2.set_xlabel("Future Days")
    ax2.set_ylabel("Predicted Temp (°C)")
    st.pyplot(fig2)
