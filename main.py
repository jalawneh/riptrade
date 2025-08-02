# --- main.py ---
import streamlit as st
from datetime import datetime
from streamlit_autorefresh import st_autorefresh
from utils.init_state import init_allocation_state
from ui.menu import display_sidebar
from modules.risk_allocation import show_risk_allocation
from modules.profit_plan import show_profit_plan
from modules.gpt_summary import show_gpt_summary
from modules.scan_market import scan_market
from modules.scan_premarket import scan_premarket  # 🆕 New Import
from ui.ui_helpers import inject_red_button_style
# 🔍 ML Model Status Display
from pathlib import Path
import os
from modules.train_breakout_model import load_recent_logs, prepare_training_data, train_and_save_model
from modules.train_utils import log_training_stats  # ✅ Add this import
import pandas as pd
from dotenv import load_dotenv
from ui.ui_helpers import display_scan_results
import matplotlib.pyplot as plt


# ✅ MUST be the first Streamlit command
st.set_page_config(page_title="Day Trading Scanner", layout="wide")

if "market_df" not in st.session_state:
    st.session_state["market_df"] = None

inject_red_button_style()

load_dotenv()

if "run_market_now" not in st.session_state:
    st.session_state.run_market_now = False

def show_trend_chart():
    if st.session_state.get("track_trends") and st.session_state.get("scan_history"):
        st.markdown("### 📈 Ticker Trend Visualization")

        df_all = pd.concat(st.session_state.scan_history, ignore_index=True)
        tickers = df_all["Ticker"].unique()

        if len(tickers) > 0:
            selected = st.selectbox("📊 Select a Ticker", tickers)
            df_ticker = df_all[df_all["Ticker"] == selected].copy()

            # Ensure numeric types
            df_ticker["Gap-Up %"] = pd.to_numeric(df_ticker["Gap-Up %"], errors="coerce")
            df_ticker["Breakout Confidence (%)"] = pd.to_numeric(df_ticker["Breakout Confidence (%)"], errors="coerce")
            df_ticker["Volume"] = pd.to_numeric(df_ticker["Volume"], errors="coerce")

            import matplotlib.pyplot as plt
            fig, ax1 = plt.subplots(figsize=(10, 4))
            ax2 = ax1.twinx()

            # Plot percentage metrics on ax1
            if "Gap-Up %" in df_ticker.columns:
                ax1.plot(df_ticker["Scan Time"], df_ticker["Gap-Up %"], label="Gap-Up %", marker='o', color='blue')
            if "Breakout Confidence (%)" in df_ticker.columns:
                ax1.plot(df_ticker["Scan Time"], df_ticker["Breakout Confidence (%)"], label="Breakout Confidence", marker='o', color='orange')

            # Plot volume on ax2
            if "Volume" in df_ticker.columns:
                ax2.plot(df_ticker["Scan Time"], df_ticker["Volume"], label="Volume", marker='x', color='green')

            # Labels and legends
            ax1.set_xlabel("Scan Time")
            ax1.set_ylabel("Gap-Up % / Breakout Confidence")
            ax2.set_ylabel("Volume")

            ax1.set_title(f"📈 Metric Trends for {selected}")
            ax1.legend(loc='upper left')
            ax2.legend(loc='upper right')
            ax1.grid(True)

            st.pyplot(fig)



def show_global_alert():
    # Inside show_global_alert()
    today = datetime.now().strftime("%Y-%m-%d")
    if st.session_state.get("alert_shown_on") != today:
        st.session_state["alert_shown_on"] = today
        st.info(...)  # Show alert

    if "early_watchlist" in st.session_state:
        df = st.session_state["early_watchlist"]
        early_hits = df[df["Premarket Tag"] == "📈 Early Watchlist"]

        if not early_hits.empty:
            tickers = ', '.join(early_hits["Ticker"].tolist())
            st.info(f"📣 **{len(early_hits)} early breakout candidates detected!** 👉 {tickers}")


st.markdown("<h1 style='text-align: center; font-size: 60px;'>\U0001F4C8 Day Trader AI Agent</h1>", unsafe_allow_html=True)

# --- Session Init ---
init_allocation_state()

try:
    df_logs = load_recent_logs()
    X, y = prepare_training_data(df_logs)
    acc, report, y_test, y_pred = train_and_save_model(X, y)  # ✅ Make sure train_and_save_model returns these
    log_training_stats(acc, y_test, y_pred)  # ✅ Append stats to log
    st.success("✅ ML Model retrained successfully!")
    st.info(f"🔍 Accuracy: {acc:.2%}")
except Exception as e:
    st.error(f"❌ Model retraining failed: {e}")


# --- Sidebar Menu ---
choice = display_sidebar()

# ✅ Optional: retrain breakout model on startup
if st.session_state.get("enable_retrain_model"):
    
    try:
        df_logs = load_recent_logs()
        X, y = prepare_training_data(df_logs)
        train_and_save_model(X, y)
        st.success("✅ ML Model retrained successfully!")
    except Exception as e:
        st.error(f"❌ Model retraining failed: {e}")

# --- Action Routing ---
if choice == "Scan Market":
    show_global_alert()

    if st.session_state.get("run_market_now"):
        df = scan_market()
        st.session_state["market_df"] = df  # ✅ Save results
        st.session_state.run_market_now = False  # reset after run

    else:
        # ✅ Only show prior scan if it exists
        
        st.markdown("## 🔍 Market Scan Results (Cached)")
        df = st.session_state.get("market_df", None)

        if df is not None:
            top30 = df.sort_values(by="Score", ascending=False).head(50)
            display_scan_results(top30, title="(Previous) Market Scan")
        else:
            st.info("ℹ️ No previous market scan available. Please run one.")

elif choice == "Premarket Scan":
    now = datetime.now()
    market_open = now.replace(hour=7, minute=30, second=0)
    market_close = now.replace(hour=9, minute=15, second=59)

    # --- Toggle Logic ---
    st.sidebar.subheader("🔄 Auto Scan Control")
    if "auto_scan_enabled" not in st.session_state:
        st.session_state.auto_scan_enabled = True
    auto_enabled = st.sidebar.checkbox("✅ Enable Auto-Scan (3 min)", value=st.session_state.auto_scan_enabled)
    st.session_state.auto_scan_enabled = auto_enabled

    # Show trend tracking toggle only if auto-scan is ON
    if auto_enabled:
        if "track_trends" not in st.session_state:
            st.session_state.track_trends = True
        track_trends = st.sidebar.checkbox("📊 Track Trend History", value=st.session_state.track_trends)
        st.session_state.track_trends = track_trends
    else:
        st.session_state.track_trends = False


    # 🧪 Developer Testing
    st.sidebar.subheader("🧪 Developer Testing")
    st.session_state["testing_mode"] = st.sidebar.checkbox(
        "Override Time Window", value=st.session_state.get("testing_mode", False)
    )

    # ML model info
    model_path = Path("models/breakout_model.pkl")
    if model_path.exists():
        timestamp = datetime.fromtimestamp(model_path.stat().st_mtime)
        st.sidebar.success(f"✅ ML Model: Updated On {timestamp.strftime('%Y-%m-%d  %H:%M')}")
    else:
        st.sidebar.warning("❌ ML Model not available yet.")

    # --- Countdown + Refresh ---
    override = st.session_state.get("testing_mode", False)
    within_time = market_open <= now <= market_close
    if auto_enabled and (within_time or override):
        minutes_since_cycle = now.minute % 3
        seconds_until_next = (3 - minutes_since_cycle) * 60 - now.second
        mins, secs = divmod(seconds_until_next, 60)
        #st.warning("🔁 st_autorefresh triggered")
        st.info(f"⏳ Next scan in **{mins:02}:{secs:02}** minutes (auto-scan is ON)")
        st.toast(f"📡 Scan fired at {datetime.now().strftime('%I:%M:%S %p')}")
        st.sidebar.markdown(f"🕒 Last Scan: {datetime.now().strftime('%I:%M:%S %p')}")

        # 🔁 Trigger refresh
        st_autorefresh(interval=3 * 60 * 1000, limit=100, key="premarket_refresh")
    else:
        st.warning("🛑 Auto-Scan is OFF or out of time window.")

    # --- Show last scan if available ---
    if "early_watchlist" in st.session_state:
        st.markdown("### 📋 Last Premarket Scan Snapshot (before refresh)")
        df_preview = st.session_state["early_watchlist"]
        display_cols = [
            "Ticker", "Company Name", "Gap-Up %", "Premarket % Change",
            "Volume", "Premarket Tag", "Breakout Confidence (%)", "ML Breakout Prediction", "Scan Time"
        ]
        for col in display_cols:
            if col not in df_preview.columns:
                df_preview[col] = pd.NA
        st.dataframe(df_preview[display_cols])

    # 📈 Show trend chart if tracking is enabled
    show_trend_chart()


    # --- Rerun only if auto-scan is on and refresh is triggered ---
    refresh_key = st.session_state.get("premarket_refresh")
    override = st.session_state.get("testing_mode", False)
    within_time = market_open <= now <= market_close
    should_scan = auto_enabled and (within_time or override)

    if st.session_state.get("run_premarket_now") or (refresh_key and should_scan):
        scan_premarket(force_run=True)
        st.session_state.run_premarket_now = False
        st.success("✅ Auto scan triggered on refresh.")

    # Track only if auto-refresh triggered AND trend tracking is enabled
    if refresh_key and should_scan and st.session_state.get("track_trends", False):
        if "early_watchlist" in st.session_state:
            df = st.session_state["early_watchlist"].copy()
            df["Scan Time"] = datetime.now().strftime('%H:%M:%S')

            tracked_cols = [
                "Ticker", "Gap-Up %", "Volume", "Breakout Confidence (%)",
                "ML Breakout Prediction", "Scan Time"
            ]
            df = df[[col for col in tracked_cols if col in df.columns]]

            if "scan_history" not in st.session_state:
                st.session_state.scan_history = []
            st.session_state.scan_history.append(df)

            if len(st.session_state.scan_history) > 20:
                st.session_state.scan_history = st.session_state.scan_history[-20:]
elif choice == "Risk Allocation":
    show_global_alert()
    show_risk_allocation()
elif choice == "Generate Profit Plan":
    show_global_alert()
    show_profit_plan()
elif choice == "GPT Market Summary":
    show_global_alert()
    show_gpt_summary()
elif choice == "🧠 View Training Logs":
    st.markdown("## 🧠 ML Training History")

    log_path = "logs/training_log.csv"
    if os.path.exists(log_path):
        df_logs = pd.read_csv(log_path)
        st.dataframe(df_logs)
    else:
        st.warning("⚠️ No training log found yet.")

# layout.py or top of main.py

def show_global_alert():
    # Inside show_global_alert()
    today = datetime.now().strftime("%Y-%m-%d")
    if st.session_state.get("alert_shown_on") != today:
        st.session_state["alert_shown_on"] = today
        st.info(...)  # Show alert

    if "early_watchlist" in st.session_state:
        df = st.session_state["early_watchlist"]
        early_hits = df[df["Premarket Tag"] == "📈 Early Watchlist"]

        if not early_hits.empty:
            tickers = ', '.join(early_hits["Ticker"].tolist())
            st.info(f"📣 **{len(early_hits)} early breakout candidates detected!** 👉 {tickers}")

