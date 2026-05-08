import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

from utils import predict_aqi, get_aqi_category, get_health_advice

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="AQI Predictor", layout="centered")

st.title("🌍 Air Quality Prediction System")
st.write("Predict AQI using your trained ML model")

st.success("Model loaded successfully ✅")

# ---------------- SAFE DATA LOADING ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "data", "dataset.csv")

df_full = None
df_city = None
city_sample = None

if os.path.exists(DATASET_PATH):
    try:
        df_full = pd.read_csv(DATASET_PATH)

        st.success("Dataset loaded successfully ✅")

        cities = sorted(df_full["City"].dropna().unique())
        selected_city = st.selectbox("🌍 Select City", cities)

        df_city = df_full[df_full["City"] == selected_city]
        st.caption(f"📍 Showing data for: {selected_city} ({len(df_city)} records)")

        # Safe latest row
        df_city_clean = df_city.dropna()

        if len(df_city_clean) > 0:
            city_sample = df_city_clean.iloc[-1]

    except Exception as e:
        st.error(f"Dataset error: {e}")
else:
    st.error(f"Dataset not found at: {DATASET_PATH}")

# ---------------- INPUT SECTION ----------------
st.subheader("📊 Pollution Data")

col1, col2 = st.columns(2)

def safe_value(col, default):
    if city_sample is not None and col in city_sample:
        return float(city_sample[col])
    return default

with col1:
    pm25 = st.number_input("PM2.5", value=safe_value("PM2.5", 50.0))
    no = st.number_input("NO", value=safe_value("NO", 20.0))
    nox = st.number_input("NOx", value=safe_value("NOx", 40.0))
    so2 = st.number_input("SO2", value=safe_value("SO2", 10.0))
    benzene = st.number_input("Benzene", value=safe_value("Benzene", 2.0))

with col2:
    pm10 = st.number_input("PM10", value=safe_value("PM10", 80.0))
    no2 = st.number_input("NO2", value=safe_value("NO2", 30.0))
    co = st.number_input("CO", value=safe_value("CO", 1.0))
    o3 = st.number_input("O3", value=safe_value("O3", 50.0))
    toluene = st.number_input("Toluene", value=safe_value("Toluene", 5.0))

# ---------------- HISTORY ----------------
st.subheader("📈 Previous AQI Values")

col3, col4, col5 = st.columns(3)

with col3:
    lag1 = st.number_input("AQI (t-1)", value=safe_value("AQI_lag1", 300.0))

with col4:
    lag2 = st.number_input("AQI (t-2)", value=safe_value("AQI_lag2", 280.0))

with col5:
    rolling = st.number_input("Rolling Mean AQI", value=safe_value("AQI_rolling_mean", 290.0))

# ---------------- AQI COLOR ----------------
def aqi_color(aqi):
    if aqi <= 50: return "#2ecc71"
    elif aqi <= 100: return "#a3e635"
    elif aqi <= 200: return "#f1c40f"
    elif aqi <= 300: return "#e67e22"
    elif aqi <= 400: return "#e74c3c"
    else: return "#8e44ad"

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict AQI"):

    features = [
        pm25, pm10, no, no2, nox,
        co, so2, o3, benzene, toluene,
        lag1, lag2, rolling
    ]

    try:
        aqi = predict_aqi(features)
        category = get_aqi_category(aqi)
        advice = get_health_advice(aqi)

        color = aqi_color(aqi)

        st.markdown(
            f"<div style='padding:12px;border-radius:10px;background:{color};color:white;font-weight:600;'>"
            f"Predicted AQI: {aqi:.2f} — {category}</div>",
            unsafe_allow_html=True
        )

        st.warning(f"💡 Health Advice: {advice}")

        st.caption("⚠️ Prediction may vary ±150 AQI due to model limitations")

        if aqi > lag1:
            st.warning("📈 AQI expected to worsen compared to yesterday")
        else:
            st.success("📉 AQI expected to improve compared to yesterday")

        st.info(f"Estimated AQI range: {aqi-150:.0f} – {aqi+150:.0f}")

    except Exception as e:
        st.error(f"Prediction error: {e}")

# ---------------- MODEL GRAPH ----------------
st.subheader("📊 Model Performance")

try:
    RESULTS_PATH = os.path.join(BASE_DIR, "data", "results.csv")

    if os.path.exists(RESULTS_PATH):
        df_graph = pd.read_csv(RESULTS_PATH)

        fig, ax = plt.subplots()
        ax.plot(df_graph["Actual"][:100], label="Actual AQI")
        ax.plot(df_graph["Predicted"][:100], label="Predicted AQI")
        ax.legend()
        ax.set_title("Actual vs Predicted AQI")

        st.pyplot(fig)
    else:
        st.warning("results.csv not found")

except:
    st.warning("Graph error")

# ---------------- CITY TREND ----------------
if df_city is not None:
    st.subheader("📍 City AQI Trend")

    try:
        fig2, ax2 = plt.subplots()
        ax2.plot(df_city["AQI"].dropna().values[:100])
        ax2.set_title("City AQI Trend")
        st.pyplot(fig2)
    except:
        st.warning("City graph error")