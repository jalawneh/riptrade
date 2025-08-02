import os
import pandas as pd
from datetime import datetime

def log_training_stats(acc, y_test, y_pred, log_path="logs/training_log.csv"):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    df_log = pd.DataFrame([{
        "Timestamp": now,
        "Sample Size": len(y_test),
        "Accuracy": round(acc, 4)
    }])
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    df_log.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
