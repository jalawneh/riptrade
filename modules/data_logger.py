# --- modules/data_logger.py ---
import os
import pandas as pd
from datetime import datetime, timedelta

# ✅ Ensure folder exists
os.makedirs("data", exist_ok=True)

LOG_FILE = "data/scan_logs.csv"


def log_scan_results(df, scan_type="premarket"):
    if df.empty:
        return

    today = datetime.now().strftime("%Y-%m-%d")

    # Ensure Scan Date column exists
    df = df.copy()
    df["Scan Date"] = today
    df["Scan Type"] = scan_type

    # Load existing logs if file exists
    if os.path.exists(LOG_FILE):
        existing = pd.read_csv(LOG_FILE)
        df = df.dropna(how='all')
        existing = existing.dropna(how='all')
        combined = pd.concat([existing, df], ignore_index=True)
    else:
        combined = df

    # Keep only last 60 days
    combined["Scan Date"] = pd.to_datetime(combined["Scan Date"], errors="coerce")
    cutoff = datetime.now() - timedelta(days=60)
    recent_only = combined[combined["Scan Date"] >= cutoff]

    # Overwrite the same file with filtered logs
    recent_only.to_csv(LOG_FILE, index=False)
