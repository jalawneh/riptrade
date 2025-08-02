# --- modules/ml_breakout_predictor.py ---
import pandas as pd
import os
import joblib
import numpy as np


# Path to trained model
MODEL_PATH = "models/breakout_model.pkl"

# Try loading model once
# Try loading the ML model with logging
model = None
try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"[ML] Model loaded successfully: {type(model)}")
    else:
        print(f"[ML] Model file not found at: {MODEL_PATH}")
except Exception as e:
    print(f"[ML] Failed to load model from {MODEL_PATH}: {e}")
    model = None


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = [
        "Volatility (%)", "Volume Ratio", "Gap-Up %", "RSI",
        "Score", "Risk Score", "Open Bias Score"
    ]

    for col in required_columns:
        if col not in df.columns:
            print(f"[ML] Missing column: {col}, filling with 0.0")
            df[col] = 0.0

    # Extract and cast to float
    features = df[required_columns].copy()
    features = features.astype("float")

    return features




def predict_breakout(row: pd.Series, model):
    if model is None:
        print("[ML] Model is None!")
        return "N/A", 0.0

    try:
        ticker = row.get("Ticker", "Unknown")
        print(f"[ML] Running predict_breakout() on Ticker: {ticker}")

        # --- Extract features
        features = np.array([
            row.get("Volatility (%)", 0),
            row.get("Volume Ratio", 0),
            row.get("Gap-Up %", 0),
            row.get("RSI", 0),
            row.get("Score", 0),
            row.get("Risk Score", 0),
            row.get("Open Bias Score", 0),
        ], dtype=np.float32)

        features = np.nan_to_num(features).reshape(1, -1)

        print(f"[ML] Feature vector for {ticker}:", features)

        # --- Run model
        proba = model.predict_proba(features)[0][1]
        pred = model.predict(features)[0]

        prediction = "PASS" if pred == 1 else "FAIL"
        confidence = round(proba * 100, 1)

        print(f"[ML] Prediction: {prediction}, Confidence: {confidence}% for {ticker}")

        return prediction, confidence

    except Exception as e:
        print(f"[ML Predictor] Failed to run model for row: {e}")
        return "Error", 0.0


def load_model():
    return model


