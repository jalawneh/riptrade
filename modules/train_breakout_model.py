# --- modules/train_breakout_model.py ---
import os
import pandas as pd
import joblib
from datetime import datetime, timedelta
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# ✅ Ensure necessary folders exist
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

LOG_PATH = "data/scan_logs.csv"
MODEL_PATH = "models/breakout_model.pkl"


def load_recent_logs(path=LOG_PATH, days=60):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No scan logs found at {path}")
    
    df = pd.read_csv(path)
    df["Scan Date"] = pd.to_datetime(df["Scan Date"], errors="coerce")
    cutoff = datetime.now() - timedelta(days=days)
    return df[df["Scan Date"] >= cutoff]


def prepare_training_data(df):
    df = df.copy()

    # Define target: +2% breakout based on actual Close vs Open
    df["Target"] = (df["Last Close ($)"] > df["Open ($)"] * 1.02).astype(int)

    # ✅ Use actual system-wide feature names
    features = [
        "Volatility (%)", "Volume Ratio", "Gap-Up %", "RSI",
        "Score", "Risk Score", "Open Bias Score"
    ]

    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")

    return df[features], df["Target"]


def train_and_save_model(X, y, save_path=MODEL_PATH):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = XGBClassifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"\n✅ Accuracy: {acc:.2f}")
    print(f"\n📋 Classification Report:\n{report}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    print(f"✅ Model saved to {save_path}")

    return acc, report, y_test, y_pred


def log_training_stats(acc, y_test, y_pred, log_path="logs/training_log.csv"):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    df_log = pd.DataFrame([{
        "Timestamp": now,
        "Sample Size": len(y_test),
        "Accuracy": round(acc, 4)
    }])

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    df_log.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)


# ✅ Entry point for standalone training
if __name__ == "__main__":
    df_logs = load_recent_logs()
    X, y = prepare_training_data(df_logs)
    acc, report, y_test, y_pred = train_and_save_model(X, y)
    log_training_stats(acc, y_test, y_pred)
