import streamlit as st
import pandas as pd
from datetime import datetime
from modules.scan_utils import gather_candidate_tickers, bulk_fetch_price_data, analyze_stock, merge_scan_results
from modules.ml_breakout_predictor import predict_breakout, load_model
import yfinance as yf


model = load_model()

def scan_premarket(force_run=False):

    st.markdown("## 🌅 Early Premarket Watchlist")
    st.caption("Scans for breakout candidates before market open (7:30–9:15am CT)")

    # ✅ Reuse previous results unless force_refresh is True
    if not force_run:
        if "early_watchlist" in st.session_state:
            df = st.session_state["early_watchlist"]
            st.success("🔁 Showing previous Premarket Scan results.")
            display_table(df)
            return
        else:
            st.warning("ℹ️ No previous scan available. Please run the scan.")
            return


    # ✅ Fresh scan begins (this version assumes the menu controls the trigger)
    tickers = gather_candidate_tickers(include_extra_sources=True)
    price_lookup = bulk_fetch_price_data(tickers)

    from concurrent.futures import ThreadPoolExecutor

    def analyze_if_valid(ticker):
        raw_price_data = price_lookup.get(ticker)
        price_data = {}

        # Step 1: Try to extract from DataFrame
        if isinstance(raw_price_data, pd.DataFrame):
            try:
                if len(raw_price_data) >= 2:
                    price_data["previous_close"] = raw_price_data["Close"].iloc[-2].item()
                    price_data["current"] = raw_price_data["Close"].iloc[-1].item()
                    print(f"[✅ {ticker}] Extracted from DF → Prev: {price_data['previous_close']}, Curr: {price_data['current']}")
                else:
                    print(f"[⚠️ {ticker}] Not enough data in DataFrame")
            except Exception as e:
                print(f"[❌ {ticker}] Error reading DataFrame → {e}")

        # Step 2: Fallback to .info if missing or NaN
        if (
            "previous_close" not in price_data or "current" not in price_data or
            pd.isna(price_data["previous_close"]) or pd.isna(price_data["current"])
        ):
            try:
                info = yf.Ticker(ticker).info
                price_data["previous_close"] = info.get("previousClose", price_data.get("previous_close"))
                price_data["current"] = info.get("currentPrice", price_data.get("current"))
                print(f"[ℹ️ Fallback info] {ticker} → Prev: {price_data['previous_close']}, Curr: {price_data['current']}")
            except Exception as e:
                print(f"[❌ {ticker}] Fallback info() failed → {e}")

        # Step 3: Analyze with whatever we have
        stock = analyze_stock(ticker, price_data)
        if not stock or stock.get("Volume", 0) < 100_000:
            return None

        # Step 4: Compute % change safely
        if (
            "Premarket % Change" not in stock or stock["Premarket % Change"] is None
        ) and price_data.get("previous_close") and price_data.get("current"):
            try:
                prev = price_data["previous_close"]
                curr = price_data["current"]
                if not pd.isna(prev) and not pd.isna(curr):
                    change = round(((curr - prev) / prev) * 100, 2)
                    stock["Premarket % Change"] = change
                    print(f"[📊 {ticker}] Premarket % Change = {change}%")
                else:
                    print(f"[⚠️ {ticker}] NaN detected in prices")
            except Exception as e:
                print(f"[❌ {ticker}] Error computing % change → {e}")
                stock["Premarket % Change"] = 0.0

        # Step 5: Apply final filter
        if (stock.get("Gap-Up %") or 0) < 2.0 and (stock.get("Premarket % Change") or 0) < 2.0:
            return None

        return stock






    # 🔁 Run analysis in parallel
    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(executor.map(analyze_if_valid, tickers))

    # 🚿 Filter out None results
    results = [r for r in results if r]


    if not results:
        st.warning("⚠️ No qualified candidates found. Check again closer to market open.")
        return

    df = pd.DataFrame(results)

    # ✅ Minimal set of ML input features
    features = ["Volatility (%)", "Volume Ratio", "Gap-Up %", "RSI", "Score", "Risk Score", "Open Bias Score"]
    for col in features:
        if col not in df.columns:
            df[col] = 0.0
    df[features] = df[features].fillna(0.0).infer_objects(copy=False)

    # ✅ ML Predictions
    # ✅ ML Predictions (Parallel)
    from concurrent.futures import ThreadPoolExecutor
    def predict_row(row):
        return predict_breakout(row, model)
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            preds = list(executor.map(predict_row, [row for _, row in df.iterrows()]))
        df["ML Breakout Prediction"], df["Breakout Confidence (%)"] = zip(*preds)
        df["Breakout Confidence (%)"] = df["Breakout Confidence (%)"].astype(float).round(1)

        def label_conf(conf):
            if conf >= 80: return "🟢 Strong"
            if conf >= 60: return "🟡 Moderate"
            if conf >= 40: return "🟠 Weak"
            return "🔴 Low"

        df["ML Confidence Signal"] = df["Breakout Confidence (%)"].apply(label_conf)
    except Exception as e:
        st.error("ML prediction failed.")
        df["ML Breakout Prediction"] = "Error"
        df["Breakout Confidence (%)"] = 0.0
        df["ML Confidence Signal"] = "🔴 Low"

    # ✅ Add tag and time
    df["Premarket Tag"] = df["Gap-Up %"].apply(lambda x: "📈 Early Watchlist" if x >= 3 else "👀 Watch")
    df["Scan Time"] = datetime.now().strftime("%H:%M:%S")

    # ✅ Save to session (independent df)
    st.session_state["early_watchlist"] = df.copy()

    # ✅ Show final trimmed table
    display_table(df)


def display_table(df):
    shown_cols = [
        "Ticker", "Company Name", "Gap-Up %", "Premarket % Change", "Volume",
        "Premarket Tag", "Breakout Confidence (%)", "ML Breakout Prediction",
        "ML Confidence Signal", "Scan Time"
    ]

    def highlight_prediction(val):
        if val == "PASS":
            return "background-color: #d4edda; color: green; font-weight: bold"
        elif val == "FAIL":
            return "background-color: #f8d7da; color: red; font-weight: bold"
        return ""

    def highlight_confidence(val):
        if isinstance(val, (float, int)) and val >= 70:
            return "background-color: #d1ecf1; color: blue"
        return ""

    styled = df[shown_cols].style.format({
        "Breakout Confidence (%)": "{:.1f}%"
    }).applymap(highlight_prediction, subset=["ML Breakout Prediction"])\
      .applymap(highlight_confidence, subset=["Breakout Confidence (%)"])

    st.markdown("### 🔬 ML Breakout Candidates")
    st.dataframe(styled, use_container_width=True)
