# modules/scan_market.py

import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np
import concurrent.futures
from io import StringIO
import plotly.graph_objects as go
from modules.scan_utils import (
    fetch_movers, analyze_stock,
    get_high_volume_movers, get_earnings_movers,
    get_social_sentiment_tickers, get_watchlist_tickers,
    gather_candidate_tickers
)
from utils.openai_helper import analyze_stock_summary_and_details
import os
from modules.scan_utils import bulk_fetch_price_data
from datetime import datetime
from ui.ui_helpers import show_full_column_definitions
import pytz
from pytz import timezone
from modules.data_logger import log_scan_results
from modules.ml_breakout_predictor import predict_breakout
from modules.ml_breakout_predictor import load_model


model = load_model()

price_range = st.session_state.get("price_range", (5.0, 50.0))
min_volume = st.session_state.get("min_volume", 500_000)
min_volatility = st.session_state.get("min_volatility", 2.0)


# Show column descriptions at the top
show_full_column_definitions()

# Constants
AVAILABLE_MODELS = ["gpt-3.5-turbo", "gpt-4", "gpt-4o"]
DEFAULT_MODEL = "gpt-3.5-turbo"

# .env flag to globally control AI usage (e.g., for production)
USE_OPENAI = os.getenv("USE_OPENAI", "false").lower() == "true"
AI_STOCK_LIMIT = 50


# Capture the AI toggle state from menu (set by menu.py)
# If not explicitly set yet, default to True
enable_ai = st.session_state.get("enable_ai_analysis", True)


def run_ai_batch(df):
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        return list(executor.map(analyze_stock_summary_and_details, [row for _, row in df.iterrows()]))

def compute_updated_risk_score(row):
    volatility = row.get("Volatility (%)", 0)
    vol_ratio = row.get("Volume Ratio", 0)
    gap_pct = abs(row.get("Gap-Up %", 0))
    rsi_penalty = max(0, 50 - row.get("RSI", 50))  # low RSI = bearish
    ai_score_penalty = (10 - row.get("AI Recommendation (0–10)", 0)) * 5
    price_change_penalty = min(abs(row.get("Change (%)", 0)), 15)  # big swings = risk

    score = (
        0.50 * volatility +                      # ❗ Volatility dominates
        0.15 * (1 - min(vol_ratio, 2.0)/2.0) * 100 +  # Low volume = risk
        0.10 * gap_pct +                         # Gaps matter
        0.10 * rsi_penalty +                     # RSI < 50 = pressure
        0.10 * ai_score_penalty +                # Weak AI sentiment
        0.05 * price_change_penalty              # Wild daily moves
    )
    return round(score, 2) if pd.notnull(score) else np.nan


import numpy as np  # make sure this is imported at the top of the module

def compute_strength_score_with_cap_tier(row):
    price_change = row.get("Change (%)", 0)
    volatility = row.get("Volatility (%)", 0)
    volume_ratio = row.get("Volume Ratio", 0)  # ✅ no min-cap here
    market_cap = row.get("Market Cap", 0)

    try:
        ai_score = float(row.get("AI Recommendation (0–10)", 0))
    except (ValueError, TypeError):
        ai_score = 0


    # Tiered thresholds by cap class
    if market_cap >= 10e9:
        price_threshold = 10    # Large Cap
        vol_threshold = 5
    elif market_cap >= 2e9:
        price_threshold = 15   # Mid Cap
        vol_threshold = 10
    else:
        price_threshold = 25   # Small/Micro Cap
        vol_threshold = 30

    # --- Price Score
    normalized_price = min(price_change / price_threshold, 1.0)
    price_score = normalized_price * 40 if price_change >= 0 else (price_change / 30) * 25

    # --- Volatility Score
    normalized_vol = min(volatility / vol_threshold, 1.0)
    volatility_score = normalized_vol * 20

    # ✅ Volume Score: log-scaled to reflect conviction
    volume_score = min(np.log1p(volume_ratio), np.log1p(10)) / np.log1p(10) * 25

    # --- AI Score
    ai_score_scaled = (ai_score / 10) * 15

    return round(price_score + volatility_score + volume_score + ai_score_scaled, 2)


def classify_risk_tier(score):
    if score < 10:
        return "Low"
    elif score < 20:
        return "Medium"
    else:
        return "High"


def scan_market():
    from ui.ui_helpers import display_scan_results

    # 🔒 Prevent automatic execution unless explicitly triggered
    if not st.session_state.get("run_market_now", False):
        st.info("Click **Run Market Scan** in the sidebar to start scanning with filters.")
        return

    st.markdown("## 🔍 Market Scan Results")
    show_full_column_definitions()

    # Model label
    model_used = st.session_state.get("gpt_model", "gpt-3.5-turbo")
    st.caption(f"🤖 Model in use: `{model_used}`")

    # Sidebar UI
    with st.sidebar.expander("🔧 Filter Settings"):
        price_range = st.slider("Price Range ($)", 1.0, 500.0, (5.0, 50.0), step=0.5, key="price_range")
        min_volume = st.slider("Minimum Volume", 100_000, 5_000_000, 500_000, step=100_000, key="min_volume")
        min_volatility = st.slider("Minimum Volatility (%)", 0.5, 10.0, 2.0, step=0.1, key="min_volatility")

    with st.sidebar.expander("📘 Advanced Filters"):
        include_extra_sources = st.checkbox("Include Additional Sources (Volume, Earnings, Sentiment, Watchlist)", value=True, key="include_extra_sources")
        show_excluded = st.checkbox("Show Excluded Stocks by Filter", value=False, key="show_excluded")

    st.sidebar.markdown(f"""
    **Current Settings**
    - Price: ${price_range[0]:.2f} to ${price_range[1]:.2f}  
    - Volume ≥ {min_volume:,}  
    - Volatility ≥ {min_volatility:.1f}%
    """)

    # ✅ If not scanning, show cached data
    if "market_df" in st.session_state and st.session_state["market_df"] is not None:
        df = st.session_state["market_df"]
        top30 = df.sort_values(by="Score", ascending=False).head(50)
        st.session_state["top10"] = top30
        st.success("🔁 Showing previous Market Scan results.")
        st.markdown("🕒 **Data Last Updated:** `(cached)`")
        display_scan_results(top30, title="(Previous) Market Scan")
        return

    tickers = gather_candidate_tickers(include_extra_sources)
    price_lookup = bulk_fetch_price_data(tickers)

    def analyze_with_data(ticker):
        return analyze_stock(ticker, price_lookup.get(ticker))

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        all_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(analyze_with_data, ticker): ticker for ticker in tickers}
            for future in concurrent.futures.as_completed(futures):
                ticker = futures[future]
                try:
                    result = future.result()
                    if result:
                        all_results.append(result)
                except Exception as e:
                    print(f"[Error] Failed to analyze {ticker}: {e}")


    excluded_by_price, excluded_by_volume, excluded_by_volatility = [], [], []
    results = []

    for r in all_results:
        if not r:
            print("[ScanMarket] Skipped invalid result.")
            continue

        if not (price_range[0] <= r["Last Close ($)"] <= price_range[1]):
            excluded_by_price.append(f"{r['Ticker']} (${r['Last Close ($)']:.2f})")
            continue

        if r["Volume"] < min_volume:
            excluded_by_volume.append(f"{r['Ticker']} ({r['Volume']:,})")
            continue

        if r["Volatility (%)"] < min_volatility:
            excluded_by_volatility.append(f"{r['Ticker']} ({r['Volatility (%)']:.2f}%)")
            continue

        results.append(r)


    if show_excluded:
        st.sidebar.markdown(f"""
        ### ❌ Excluded Stocks
        <span style='font-size: 13px'>
        🔻 **Price Filter** ({len(excluded_by_price)}):<br> {' • '.join(excluded_by_price)}<br><br>
        📉 **Volume Filter** ({len(excluded_by_volume)}):<br> {' • '.join(excluded_by_volume)}<br><br>
        ⚖️ **Volatility Filter** ({len(excluded_by_volatility)}):<br> {' • '.join(excluded_by_volatility)}
        </span>
        """, unsafe_allow_html=True)

    if len(results) < 20:
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            relaxed = list(executor.map(analyze_stock, tickers))
        results = [r for r in relaxed if r and
                   price_range[0] <= r["Last Close ($)"] <= price_range[1] and
                   r["Volume"] >= (min_volume * 0.6) and
                   r["Volatility (%)"] >= (min_volatility * 0.8)]

    if not results:
        st.warning("⚠️ No stocks matched your criteria.")
        return

    df = pd.DataFrame(results)

    # ➕ Add placeholder columns for early premarket info
    df["Premarket Tag"] = ""
    df["Pre Scan Time"] = ""
    df["Early ML Breakout Prediction"] = ""
    df["Early Breakout Confidence (%)"] = ""

    # ✅ Retrieve premarket scan results (stored as DataFrame now)
    early_watchlist = st.session_state.get("early_watchlist")

    # ✅ Convert DataFrame to map
    early_map = {}
    if early_watchlist is not None and not early_watchlist.empty:
        for _, item in early_watchlist.iterrows():
            ticker = item.get("Ticker")
            if ticker:
                early_map[ticker] = item

   
    for i, row in df.iterrows():
        ticker = row["Ticker"]
        if ticker in early_map:
            df.at[i, "Premarket Tag"] = early_map[ticker].get("Premarket Tag", "")
            df.at[i, "Pre Scan Time"] = early_map[ticker].get("Scan Time", "")
            df.at[i, "Early ML Breakout Prediction"] = early_map[ticker].get("ML Breakout Prediction", "")
            
            # Ensure consistent float type
            confidence = early_map[ticker].get("Breakout Confidence (%)", None)
            df.at[i, "Early Breakout Confidence (%)"] = confidence if confidence not in ["", None] else np.nan

    # 🔧 Ensure Early Breakout Confidence is numeric
    # 🔧 Ensure Early Breakout Confidence is numeric and compatible with Arrow
    df["Early Breakout Confidence (%)"] = (
        pd.to_numeric(df["Early Breakout Confidence (%)"], errors="coerce")
        .fillna(np.nan)
        .astype(float)
    )


    #---add

    # ⏱️ Timestamp
    df["Scan Time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 🧠 AI Score Columns (GPT-based)
    try:
        from modules.openai_helper import analyze_stock_summary_and_details
        ai_results = df.apply(analyze_stock_summary_and_details, axis=1)

        df["AI Recommendation (0–10)"] = [r.get("score") for r in ai_results]
        df["AI Score Label"] = [r.get("score_label") for r in ai_results]
        df["AI Summary"] = [r.get("summary") for r in ai_results]
        df["AI Notes"] = [r.get("ai_notes") for r in ai_results]
    except Exception as e:
        print("[AI Screener] Error during GPT scan:", e)
        print(f"[AI Screener] Falling back for {len(df)} rows. AI disabled or error triggered.")

        fallback_cols = ["AI Recommendation (0–10)", "AI Score Label", "AI Summary", "AI Notes"]
        for col in fallback_cols:
            df[col] = pd.NA

   
    #----end add

        # 🛡️ Ensure Ticker column exists and is clean before ML prediction
    if "Ticker" not in df.columns:
        print("[ScanMarket] Ticker column missing from scan results. Creating fallback.")
        df["Ticker"] = "UNKNOWN"
    else:
        df["Ticker"] = df["Ticker"].fillna("UNKNOWN")

    # ✅ Ensure all expected columns exist (to prevent KeyErrors later)
    expected_cols = [
        'Ticker', 'Company Name', 'Sector',
        'Previous Close ($)', 'Last Close ($)', 'Open ($)', 'Change (%)',
        'Premarket Price', 'Premarket % Change', 'Premarket Time',
        'Premarket Score', 'Premarket Signal',
        'Postmarket Price', 'Postmarket % Change', 'Postmarket Time',
        'Postmarket Score', 'Postmarket Signal',
        'Volume', 'Avg Volume', 'Volatility (%)', 'Volume Ratio', 'Gap-Up %', 'RSI',
        'Score', 'Risk Score', 'AI Recommendation (0–10)', 'AI Score Label', 'Risk Tier',
        'AI Notes', 'AI Summary',
        'Market State', 'Open Bias Score', 'Open Bias Signal', 'Bias+Strength Tag',
        'ML Breakout Prediction', 'Breakout Confidence (%)',
        # 👇 Add these three
        'Premarket Tag', 'Scan Time', 'Source'
    ]

    for col in expected_cols:
        if col not in df.columns:
            df[col] = pd.NA


    # 🧠 Fix: Respect actual market state if present
    valid_states = ["PRE", "POST", "REGULAR", "CLOSED"]
    df["Market State"] = df["Market State"].where(df["Market State"].isin(valid_states), "UNKNOWN")

    # ✅ Determine local time (Central Time for US markets)
    central_tz = timezone("US/Central")
    now_central = datetime.now(central_tz).time()

    # ✅ Prioritize 'CLOSED' if most tickers say so
    if not df["Market State"].mode().empty:
        detected_state = df["Market State"].mode()[0]
        if detected_state == "CLOSED":
            market_state = "POST"  # treat as post-market for analysis
        elif detected_state in ["PRE", "POST", "REGULAR"]:
            market_state = detected_state
        else:
            market_state = "UNKNOWN"
    else:
        # Fallback: infer from local market hours in Central Time
        if now_central < datetime.strptime("08:00", "%H:%M").time():
            market_state = "CLOSED"
        elif now_central < datetime.strptime("09:30", "%H:%M").time():
            market_state = "PRE"
        elif now_central < datetime.strptime("16:00", "%H:%M").time():
            market_state = "REGULAR"
        else:
            market_state = "POST"

    # ✅ Optional debug
    print("Detected Market States:", df["Market State"].value_counts().to_dict())
    print("Final Market State used:", market_state)

    df["Market State"] = market_state


    df["Scan Timestamp"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    df["Scan Time"] = datetime.now().strftime("%H:%M:%S")
    df["Source"] = "Market"

    change = df["Change (%)"].abs().clip(upper=30)

    # 🧠 Step 1: Determine available data
    df["has_premarket"] = df["Premarket Score"].apply(
        lambda x: pd.notna(x) and x != "N/A" and float(x) != 0
    )
    df["has_postmarket"] = df["Postmarket Score"].apply(
        lambda x: pd.notna(x) and x != "N/A" and float(x) != 0
    )

    # 🧠 Step 2: Compute Open Bias Score with adaptive weights
    def calculate_open_bias(row):
        if not row.get("has_premarket"):
            return None  # Suppress score if no premarket data

        score = 0

        try:
            if row["Market State"] == "REGULAR":
                # Use PRE data during regular market if available
                pre = pd.to_numeric(row["Premarket % Change"], errors='coerce')
                gap = pd.to_numeric(row["Gap-Up %"], errors='coerce')

                score += 0.6 * np.clip(pre if not np.isnan(pre) else 0, -30, 30)
                score += 0.3 * np.clip(gap if not np.isnan(gap) else 0, -30, 30)

            else:
                pre = pd.to_numeric(row["Premarket % Change"], errors='coerce')
                post = pd.to_numeric(row["Postmarket % Change"], errors='coerce')
                gap = pd.to_numeric(row["Gap-Up %"], errors='coerce')

                score += 0.4 * np.clip(post if not np.isnan(post) else 0, -30, 30)
                score += 0.5 * np.clip(pre if not np.isnan(pre) else 0, -30, 30)
                score += 0.1 * np.clip(gap if not np.isnan(gap) else 0, -30, 30)

        except Exception as e:
            print("Bias score calc error:", e)
            return None

        # ✅ Normalize to 0–100%
        normalized = (score + 30) / 60 * 100
        return round(normalized, 2)


    df["Open Bias Score"] = df.apply(calculate_open_bias, axis=1)
    # 🧹 Hide Open Bias Score where it's not valid
    df.loc[~df["has_premarket"], "Open Bias Score"] = np.nan


    # 🔖 Interpret Bias Signal with robust handling
    def label_open_bias(row):
        score = row.get("Open Bias Score")
        has_data = row.get("has_premarket", False)

        if not has_data or pd.isna(score):
            return None  # 👈 this ensures clean rendering
        elif score >= 70:
            return "🟢 Strong Bias"
        elif score >= 50:
            return "🟡 Mild Bias"
        elif score >= 30:
            return "⚠️ Weak Bias"
        else:
            return "🔴 No Clear Bias"

    # Apply properly
    df["Open Bias Signal"] = df.apply(label_open_bias, axis=1)


    volatility = df["Volatility (%)"].clip(upper=100)
    volume_mil = (df["Volume"] / 1_000_000).clip(upper=20)

    # ➕ Add Avg Volume field for Triple-Match logic
    df["Avg Volume"] = df.get("Avg Volume", df["Volume"] / 2.5)

    market_state = df["Market State"].iloc[0] if "Market State" in df.columns else "UNKNOWN"
  
    # Step 2: Inject AI results first
    if USE_OPENAI and st.session_state.get("use_ai", True):
        top_ai_df = df.sort_values(by="Change (%)", ascending=False).head(AI_STOCK_LIMIT)
        ai_results = run_ai_batch(top_ai_df)

        for i, (idx, result) in enumerate(zip(top_ai_df.index, ai_results)):
            score = result["score"]
            df.at[idx, 'AI Summary'] = result["summary"]
            df.at[idx, 'AI Notes'] = result["ai_notes"]
            df.at[idx, 'AI Recommendation (0–10)'] = score
            df.at[idx, 'AI Score Label'] = result.get("score_label", "")

    # ✅ Step 3: Now compute strength score with AI value available
    df["Custom Score (100pt, Tiered Volatility)"] = df.apply(compute_strength_score_with_cap_tier, axis=1)
    df["Score"] = df["Custom Score (100pt, Tiered Volatility)"]

    # ✅ Step 4: Then do risk score calculations
    df["Risk Score"] = df.apply(compute_updated_risk_score, axis=1)
    df["Risk Tier"] = df["Risk Score"].apply(classify_risk_tier)

    if model is None:
        df["ML Breakout Prediction"] = "N/A"
        df["Breakout Confidence (%)"] = 0.0
    else:
        # ✅ Define the required feature columns
        required_features = [
            "Volatility (%)", "Volume Ratio", "Gap-Up %",
            "RSI", "Score", "Risk Score", "Open Bias Score"
        ]
        
        # ✅ Fill missing columns with NA if needed
        for col in required_features:
            if col not in df.columns:
                df[col] = pd.NA

        # ✅ Apply predictions with error handling
        try:
            preds = df.apply(lambda row: predict_breakout(row, model), axis=1)
            df["ML Breakout Prediction"], df["Breakout Confidence (%)"] = zip(*preds)
        except Exception as e:
            print("[ML Predictor] Failed to run model:", e)
            df["ML Breakout Prediction"] = "Error"
            df["Breakout Confidence (%)"] = 0.0


   
    log_scan_results(df, scan_type="market")

    st.session_state['allocated_stocks'] = df

    # ✅ OPTIONAL – only affect display, not underlying data
    # During REGULAR market, keep Premarket Signal (it's still relevant)
    # but hide Postmarket Signal (prior day data is less relevant)
    if market_state == "REGULAR":
        df.loc[:, ['Postmarket Signal']] = ""

    # 🔢 Ensure % change fields are numeric for calculations
    df["Premarket % Change"] = pd.to_numeric(df["Premarket % Change"], errors="coerce")
    df["Postmarket % Change"] = pd.to_numeric(df["Postmarket % Change"], errors="coerce")
    df["Gap-Up %"] = pd.to_numeric(df["Gap-Up %"], errors="coerce")

    # 🧹 Clean up "Flat" or irrelevant signals when % Change is 0
    df["Premarket % Change"] = df["Premarket % Change"].fillna(0).infer_objects(copy=False)
    df.loc[df["Premarket % Change"] == 0, "Premarket Signal"] = ""

    df["Postmarket % Change"] = df["Postmarket % Change"].fillna(0)
    df.loc[df["Postmarket % Change"] == 0, "Postmarket Signal"] = ""

    # ✅ Ensure critical ML and AI fields are filled
    if 'Score' not in df.columns or df["Score"].isna().all():
        df["Score"] = df["Custom Score (100pt, Tiered Volatility)"]

    if 'Risk Score' not in df.columns:
        df["Risk Score"] = df.apply(compute_updated_risk_score, axis=1)

    if 'Risk Tier' not in df.columns:
        df["Risk Tier"] = df["Risk Score"].apply(classify_risk_tier)
 
    # This way, Open Bias Score still works, and Score stays clean.
    df["Bias+Strength Tag"] = np.where(
        (df["Open Bias Score"] >= 70) & (df["Score"] >= 70),
        "🔥 Breakout Watch",
        None  # More appropriate than empty string
    )


    
    # 🧹 Suppress Premarket Score and Signal when no real premarket data
    df.loc[df["has_premarket"] == False, ["Premarket Score", "Premarket Signal"]] = None

    # 🧹 Suppress Postmarket Signal when no real postmarket data
    df.loc[df["has_postmarket"] == False, "Postmarket Signal"] = None



    # Start with default columns
    top30_cols = [
        'Ticker', 'Company Name', 'Sector',
        'Previous Close ($)', 'Last Close ($)', 'Open ($)', 'Change (%)',

        'Premarket Price', 'Premarket % Change', 'Premarket Time',
        'Premarket Score', 'Premarket Signal',

        'Postmarket Price', 'Postmarket % Change', 'Postmarket Time',
        'Postmarket Score', 'Postmarket Signal',

        'Volume', 'Avg Volume', 'Volatility (%)', 'Volume Ratio', 'Gap-Up %', 'RSI',
        'Score', 'Risk Score', 'AI Recommendation (0–10)', 'AI Score Label', 'Risk Tier',
        'AI Notes', 'AI Summary',

        'Market State',
        'Open Bias Score', 'Open Bias Signal',
        'Bias+Strength Tag'
    ]

    top30_cols += [
        "Premarket Tag",
        "Pre Scan Time",
        "Early ML Breakout Prediction",
        "Early Breakout Confidence (%)"
    ]



    # ✅ Safely append ML columns only if they exist
    if 'ML Breakout Prediction' in df.columns:
        top30_cols.append('ML Breakout Prediction')
    if 'Breakout Confidence (%)' in df.columns:
        top30_cols.append('Breakout Confidence (%)')

    # Final filtered table
    top30 = df.sort_values(by="Score", ascending=False).head(50)[top30_cols]


 
    # ✅ Format numerical values
    cols_to_format = [
        'Previous Close ($)', 'Last Close ($)', 'Open ($)', 'Change (%)',
        'Premarket Price', 'Premarket % Change',
        'Postmarket Price', 'Postmarket % Change',
        'Volatility (%)', 'Volume Ratio', 'Gap-Up %', 'RSI',
        'Score', 'AI Recommendation (0–10)', 'Risk Score',
        'Open Bias Score'  # ✅ Add this
    ]

    cols_to_format += ['Breakout Confidence (%)']
    cols_to_format += ['Early Breakout Confidence (%)']


    # Format time columns
    if 'Premarket Time' in top30.columns:
        top30['Premarket Time'] = pd.to_datetime(
            top30['Premarket Time'], errors='coerce'
        ).dt.strftime("%m-%d  %H:%M")

    if 'Postmarket Time' in top30.columns:
        top30['Postmarket Time'] = pd.to_datetime(
            top30['Postmarket Time'], errors='coerce'
        ).dt.strftime("%m-%d  %H:%M")


    # ✅ Optional: Filter master_df by Source type
    if "master_df" in st.session_state:
        all_data = st.session_state["master_df"]

        source_filter = st.radio("📊 Show Results From:", options=[
            "All", "📈 Early Watchlist Only", "Regular Scan Only"
        ], index=0)

        if source_filter == "📈 Early Watchlist Only":
            all_data = all_data[all_data["Source"] == "Premarket"]
        elif source_filter == "Regular Scan Only":
            all_data = all_data[all_data["Source"] != "Premarket"]

        # Replace top30 with filtered subset from master_df
        if not all_data.empty:
            if "Score" not in all_data.columns:
                st.warning("⚠️ 'Score' column not found. Showing raw data.")
                top30 = all_data.head(50)
            else:
                top30 = all_data.sort_values(by="Score", ascending=False).head(50)


    # ✅ Save this scan result under the correct session key
    st.session_state["market_df"] = df  # ⬅️ store full market scan result
    st.session_state["top10"] = top30   # optional: keep top10 if used elsewhere

    # ✅ Display
    st.markdown(f"🕒 **Data Last Updated:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`")
    display_scan_results(top30, title=f"{market_state} – Scan Results")
    
    return df



