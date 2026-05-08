import os
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# ---------------- PATH SETUP ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "lstm_model.h5")
SCALER_X_PATH = os.path.join(BASE_DIR, "models", "scaler_X.pkl")
SCALER_Y_PATH = os.path.join(BASE_DIR, "models", "scaler_y.pkl")

# ---------------- LOAD MODEL ----------------
model = load_model(MODEL_PATH)
scaler_X = joblib.load(SCALER_X_PATH)
scaler_y = joblib.load(SCALER_Y_PATH)

# ---------------- PREDICTION FUNCTION ----------------
def predict_aqi(features):
    features = np.array(features).reshape(1, -1)

    scaled = scaler_X.transform(features)

    # LSTM expects 3D input
    scaled = scaled.reshape(1, scaled.shape[1], 1)

    pred = model.predict(scaled)
def predict_aqi(features):
    features = np.array(features).reshape(1, -1)

    # Scale input
    scaled = scaler_X.transform(features)

    # 🔥 FIX: match LSTM expected shape (time_steps = 10)
    time_steps = 10
    scaled = np.repeat(scaled, time_steps, axis=0)
    scaled = scaled.reshape(1, time_steps, scaled.shape[1])

    # Predict
    pred = model.predict(scaled)

    # Convert back
    return float(scaler_y.inverse_transform(pred)[0][0])
    return float(scaler_y.inverse_transform(pred)[0][0])

# ---------------- AQI CATEGORY ----------------
def get_aqi_category(aqi):
    if aqi is None:
        return "Unknown"

    if aqi < 0:
        return "Invalid"

    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"

# ---------------- HEALTH ADVICE ----------------
def get_health_advice(aqi):
    if aqi <= 100:
        return "Air quality is fine. Enjoy your day!"
    elif aqi <= 200:
        return "Sensitive people should limit outdoor activity."
    elif aqi <= 300:
        return "Avoid prolonged outdoor exposure."
    elif aqi <= 400:
        return "Stay indoors. Use masks if going out."
    else:
        return "Health alert! Avoid going outside."