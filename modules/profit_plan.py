import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np
import plotly.graph_objects as go
from utils.openai_helper import call_openai_chat, get_final_score_justification
import time
import os
from ui.ui_helpers import show_column_definitions
import openai
from dotenv import load_dotenv

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

USE_OPENAI = os.getenv("USE_OPENAI", "False").lower() == "true"

def show_profit_plan():
    st.title("\U0001F4B0 Smart Profit Plan")

    if 'allocated_stocks' not in st.session_state:
        st.warning("⚠️ Please run the Risk Allocation module first.")
        return

    df = st.session_state.allocated_stocks.copy()

    # Ensure all required columns exist for Triple Match logic
    for col in ["Sector", "Volume", "Avg Volume", "Sentiment"]:
        if col not in df.columns:
            if col in ["Volume", "Avg Volume"]:
                df[col] = 1  # default to avoid divide-by-zero
            else:
                df[col] = ""


    # === ENHANCEMENT: Triple-Match Predictive Signals ===
    high_momentum_sectors = ["Consumer Cyclical", "Technology", "AI", "EV", "Clean Energy", "Semiconductors", "Fintech"]

    df["Sector Strength"] = df["Sector"].apply(lambda x: x in high_momentum_sectors)
    if "Volume Ratio" not in df.columns:
        df["Volume Ratio"] = df.apply(
            lambda row: row["Volume"] / row["Avg Volume"] if row["Avg Volume"] else 0,
            axis=1
        )

    df["PreMarket Volume Surge"] = df["Volume Ratio"] >= 2

    def detect_catalyst(text):
        if not isinstance(text, str):
            return False

        text_lower = text.lower()

        # Try to extract reason line after '📘 why' regardless of format
        if "📘 why" in text_lower:
            # Split on 📘 why and extract until 📉 risk or end
            reason_line = text_lower.split("📘 why")[-1].split("📉")[0]
        else:
            reason_line = text_lower

        keywords = ["news", "earnings", "sentiment", "speculation", "developments", "upgrade", "partnership"]

        return any(kw in reason_line for kw in keywords)


    # Ensure Sentiment column exists using AI Notes or AI Summary as fallback
    if "Sentiment" not in df.columns:
        if "AI Notes" in df.columns:
            df["Sentiment"] = df["AI Notes"]
        elif "AI Summary" in df.columns:
            df["Sentiment"] = df["AI Summary"]
        else:
            df["Sentiment"] = ""

    # Also handle the case where Sentiment column exists but is empty
    if df["Sentiment"].isnull().all() or df["Sentiment"].eq("").all():
        if "AI Notes" in df.columns:
            df["Sentiment"] = df["AI Notes"]
        elif "AI Summary" in df.columns:
            df["Sentiment"] = df["AI Summary"]


    df["Has Catalyst"] = df["Sentiment"].apply(detect_catalyst)
    df["Triple Match"] = df["Sector Strength"] & df["PreMarket Volume Surge"] & df["Has Catalyst"]
    df["Catalyst Tag"] = df["Triple Match"].apply(lambda x: "🔥 Triple-Match Surge" if x else "")
    # 🧠 Step 3: Evaluate trade quality using MQS
    df[["MQS", "Red Flags", "Trade Valid"]] = df.apply(evaluate_trade_quality, axis=1)



    with st.sidebar.expander("📊 Plan Configuration", expanded=True):
        budget = st.number_input("Enter your total investment budget ($):", min_value=100, value=3000)
        profit_goal = st.number_input("Enter your desired profit goal ($):", min_value=10, value=100)

        auto_boost = st.checkbox("⚡ Auto-prioritize Triple-Match Stocks", value=False)
        boost_pct = 0.15  # default boost

        if auto_boost:
            boost_pct = st.slider(
                "📈 Triple-Match Boost (% of score range):",
                min_value=0.05,
                max_value=0.30,
                value=0.15,
                step=0.01,
                help="Adjust how much weight to give Triple-Match candidates (based on score range)."
            )


    if auto_boost:
        df.loc[df["Triple Match"], "Score"] += 3

    run_plan = st.sidebar.button("\U0001F680 Run Profit Plan")

    if not run_plan:
        st.info("Click 'Run Profit Plan' to generate results using your budget and risk preferences.")
        return

    risk_allocations = {
        "Low": st.session_state.low_risk,
        "Medium": st.session_state.med_risk,
        "High": st.session_state.high_risk
    }

    if auto_boost:
        score_range = df["Score"].max() - df["Score"].min()
        boost_value = score_range * boost_pct
        df.loc[df["Triple Match"], "Score"] += boost_value
        st.info(f"⚡ Triple-Match boost applied: +{boost_value:.2f} to scores")

    # ✅ Map Risk Tier to numerical values for gradient
    risk_map = {"Low": 1, "Medium": 2, "High": 3}
    df["Risk Tier Num"] = df["Risk Tier"].map(risk_map)

    df["Premarket Score (R)"] = df["Premarket Score"]

    with st.expander("📊 Show Analysis Table", expanded=False):
        ordered_cols = [
            "Ticker", "Company Name", "Sector", "Volume", "Avg Volume", "Volume Ratio",
            "Score", "Risk Score", "Risk Tier", "Previous Close ($)", "Last Close ($)",
            "Open ($)", "Change (%)", "Volatility (%)", "RSI", "Gap-Up %", "AI Recommendation (0–10)", 
            "AI Score Label", "Open Bias Score", "Open Bias Signal", "Bias+Strength Tag", 
            "Premarket Score", "Sector Strength", "PreMarket Volume Surge", "Has Catalyst", 
            "Triple Match", "Catalyst Tag", "Premarket Price", "Premarket % Change", 
            "Premarket Time", "Premarket Score (R)", "Premarket Signal", "Postmarket Price", 
            "Postmarket % Change", "Postmarket Time", "Postmarket Score", "Postmarket Signal", 
            "Sentiment", "AI Summary", "Market State",
            # 🆕 Highlight columns
            "MQS", "Red Flags"
        ]

        styled_df = df[ordered_cols].sort_values(by="Score", ascending=False).reset_index(drop=True)

        def color_mqs(val):
            if pd.isnull(val):
                return ""
            if val >= 5:
                return "background-color: #d4edda"  # green
            elif val >= 4:
                return "background-color: #fff3cd"  # yellow
            else:
                return "background-color: #f8d7da"  # red

        def color_flags(val):
            if isinstance(val, str) and val.strip():
                return "background-color: #f8d7da"  # red
            return ""

        st.dataframe(
            styled_df.style
                .format({
                    col: (lambda x: f"{x:,.0f}" if pd.notnull(x) else "")
                    for col in ["Volume", "Avg Volume"]
                } | {
                    col: (lambda x: f"{x:.2f}" if pd.notnull(x) else "")
                    for col in [
                        "Volume Ratio", "PreMarket Volume Surge", "Risk Score", "Score", 
                        "Previous Close ($)", "Last Close ($)", "Open ($)", "Change (%)", 
                        "Volatility (%)", "RSI", "Gap-Up %", "Open Bias Score", "Premarket Price", 
                        "Premarket % Change", "Premarket Score", "Premarket Score (R)",
                        "Postmarket Price", "Postmarket % Change", "Postmarket Score", 
                        "AI Recommendation (0–10)", "MQS"
                    ]
                })
                .background_gradient(subset=["Score", "AI Recommendation (0–10)"], cmap="Greens")
                .background_gradient(subset=["Risk Score"], cmap="Oranges")
                .applymap(color_mqs, subset=["MQS"])
                .applymap(color_flags, subset=["Red Flags"])
        )



    # === ❌ Red Flag Warnings ===
    with st.expander("❌ Red Flag Warnings", expanded=False):
        warnings = []

        for _, row in df.iterrows():
            issues = []

            if row.get("Volatility (%)", 0) > 8:
                issues.append("🚨 High volatility")

            if isinstance(row.get("Sentiment", ""), str) and "bearish" in row["Sentiment"].lower():
                issues.append("📉 Bearish sentiment")

            if row.get("Premarket Signal", "") == "" and row.get("Postmarket Signal", "") == "":
                issues.append("🔕 No pre/post-market signals")

            if row.get("Bias+Strength Tag", "") == "⚠️ Weak Bias":
                issues.append("⚠️ Weak opening bias")

            if row.get("AI Score Label", "") == "🔴 Avoid":
                issues.append("🔴 AI flagged as avoid")

            if issues:
                warnings.append({
                    "Ticker": row["Ticker"],
                    "Company Name": row.get("Company Name", ""),
                    "Sector": row.get("Sector", ""),
                    "Score": row.get("Score", 0),
                    "AI Recommendation (0–10)": row.get("AI Recommendation (0–10)", 0),
                    "Issues": "; ".join(issues)
                })

        if warnings:
            df_warn = pd.DataFrame(warnings)
            st.dataframe(
                df_warn.style.format({
                    "Score": "{:.2f}",
                    "AI Recommendation (0–10)": "{:.2f}"
                })
            )
        else:
            st.success("✅ No major red flags detected.")



    # === 🧠 Automatically Show Expert Picks ===
    # === 🧠 Expert-Based Top 4 Picks Section ===
    with st.expander("🧠 Honorable Picks", expanded=False):
        expert_picks = df[
            (df["Triple Match"]) &
            (df["Score"] >= 30) &
            (df["AI Recommendation (0–10)"] >= 6) &
            (df["Sentiment"].str.lower().str.contains("momentum|surge|speculation|bullish|growth|buying", na=False))
        ].sort_values(by="Score", ascending=False).head(4)

        st.dataframe(
            expert_picks[[
                "Ticker", "Score", "AI Recommendation (0–10)", "AI Score Label",
                "Risk Tier", "Catalyst Tag", 
                "Open Bias Signal", "Bias+Strength Tag", "Premarket Signal", "Postmarket Signal",
                "Sector", "Sentiment"
            ]].style
            .format({
                "Score": "{:.2f}",
                "AI Recommendation (0–10)": "{:.2f}"
            })
            .background_gradient(
                subset=["AI Recommendation (0–10)"],
                cmap="Greens"
            )
        )

    # 🎯 Select key features to limit token usage
    selected_cols = [
        "Ticker", "Risk Tier", "Score", "Risk Score", "Change (%)",
        "Volatility (%)", "Volume", "PreMarket Volume Surge", 
        "AI Recommendation (0–10)", "Triple Match", 
        "Open Bias Signal", "Bias+Strength Tag", "Sentiment"
    ]

    compressed_df = df[selected_cols].copy()

    # ✅ Add this after the 'Honorable Picks' expander
    with st.expander("🤖 AI Recommended Picks", expanded=False):
        if not df.empty:
            prompt = f"""
    You're an AI day trading expert. From the dataset provided, select the top 5 stocks for today's day trade based on the user's maximum risk thresholds:
    - Low Risk ≤ {st.session_state.low_risk}%
    - Medium Risk ≤ {st.session_state.med_risk}%
    - High Risk ≤ {st.session_state.high_risk}%

    Prioritize low-risk picks first. Consider medium- and high-risk stocks only if they offer a clearly superior reward-to-risk ratio and no suitable low-risk options remain. Focus on stocks with strong momentum, favorable technical indicators, and short-term profit potential. Return exactly 5 picks, each with a brief, data-backed explanation.
    """

            messages = [
                {"role": "system", "content": "You are a financial analyst AI."},
                {"role": "user", "content": prompt + "\n\n" + compressed_df.to_csv(index=False)}
            ]

            try:
                with st.spinner("Generating AI picks..."):
                    client = openai.OpenAI()
                    response = client.chat.completions.create(
                        model=st.session_state.get("openai_model", "gpt-4"),
                        messages=messages,
                        max_tokens=1000,
                        temperature=0.7
                    )
                    st.markdown(response.choices[0].message.content)

            except Exception as e:
                st.error(f"AI Recommendation failed: {e}")
        else:
            st.info("No data available for AI recommendation.")



    # Call this below the Expert Picks output
    show_column_definitions()

    #----debug
    # === Show rejected trades (MQS < 4 or red flags) ===
    rejected = df[df["Trade Valid"] == False]
    if not rejected.empty:
        st.warning(f"⚠️ {len(rejected)} stock(s) were excluded due to red flags or low MQS.")
        with st.expander("🔍 View Excluded Stocks", expanded=False):
            excluded_cols = [
                "Ticker", "Score", "MQS", "Red Flags", "Risk Tier",
                "Change (%)", "RSI", "Volume Ratio", "Sector Strength",
                "Has Catalyst", "Triple Match", "AI Recommendation (0–10)", "Open Bias Signal"
            ]

            def style_mqs(val):
                if val >= 5: return "background-color: #d4edda"   # Green
                elif val >= 4: return "background-color: #fff3cd" # Yellow
                else: return "background-color: #f8d7da"          # Red

            def style_flags(val):
                return "background-color: #f8d7da" if val else ""

            def style_rsi(val):
                return "background-color: #f8d7da" if val > 75 else ""

            def style_sector(val):
                return "background-color: #f8d7da" if val == 0 else ""

            def style_volume_ratio(val):
                return "background-color: #d4edda" if val >= 1.5 else ""

            def style_catalyst(val):
                return "background-color: #f8d7da" if val is False else ""

            def style_ai_score(val):
                return "background-color: #d4edda" if val >= 6.5 else ""

            def style_bias(val):
                return "background-color: #d4edda" if val in ["🟢 Strong Bias", "🟡 Mild Bias"] else ""

            def style_triple(val):
                return "background-color: #d4edda" if val else ""

            st.dataframe(
                rejected[excluded_cols].style
                .format({
                    "Score": "{:.2f}",
                    "MQS": "{:.2f}",
                    "RSI": "{:.2f}",
                    "Volume Ratio": "{:.2f}",
                    "Sector Strength": "{:.0f}",
                    "Change (%)": "{:.2f}",
                    "AI Recommendation (0–10)": "{:.2f}"
                })
                .applymap(style_mqs, subset=["MQS"])
                .applymap(style_flags, subset=["Red Flags"])
                .applymap(style_rsi, subset=["RSI"])
                .applymap(style_sector, subset=["Sector Strength"])
                .applymap(style_volume_ratio, subset=["Volume Ratio"])
                .applymap(style_catalyst, subset=["Has Catalyst"])
                .applymap(style_ai_score, subset=["AI Recommendation (0–10)"])
                .applymap(style_bias, subset=["Open Bias Signal"])
                .applymap(style_triple, subset=["Triple Match"])
            )

    #----debug

    # 🧠 Step 4: Filter only high-quality trades before plan generation
    df = df[df["Trade Valid"] == True].copy()


    # ✅ Boost now happens BEFORE calling plan generator
    plan, total_spent, total_profit = generate_profit_plan(df, budget, risk_allocations)


    # ✅ Store plan for use in GPT Summary
    st.session_state["profit_plan"] = plan


    st.markdown("### \U0001F4CA Profit Plan Results")

    if not plan.empty:
        st.success("✅ Profit plan generated successfully.")
        st.write(f"Total Budget Used: ${total_spent:.2f}")
        st.write(f"Estimated Total Profit: ${total_profit:.2f} (Goal: ${profit_goal:.2f})")

        # Optional: re-order columns
        display_cols = [
            "Ticker", "Company Name", "Risk Tier", "AI Score", "Score",
            "Buy Price ($)", "Predicted Sell Price ($)", "Shares",
            "Allocation $", "Estimated Profit $", "Sector", "Sentiment", "Catalyst Tag",
            "Open Bias Signal", "Bias+Strength Tag", "Premarket Signal", "Postmarket Signal"
        ]


        plan = plan[display_cols]


        # 🎨 Apply consistent full-column coloring and formatting
        styled = plan.style \
            .set_properties(subset=["Buy Price ($)"], **{'background-color': '#d0f0c0'}) \
            .set_properties(subset=["Predicted Sell Price ($)"], **{'background-color': '#dceeff'}) \
            .set_properties(subset=["Estimated Profit $"], **{'background-color': '#fff8d6'}) \
            .format({
                "Buy Price ($)": "${:.2f}",
                "Predicted Sell Price ($)": "${:.2f}",
                "Allocation $": "${:.2f}",
                "Estimated Profit $": "${:.2f}",
                "Score": "{:.2f}",
                "AI Score": "{:.2f}",
                "Shares": "{:.0f}"
            })

        # 🧾 Display with section heading
        st.markdown("### 🧾 Final Investment Plan")
        
        st.dataframe(styled, use_container_width=True)

        for _, row in plan.iterrows():
            show_stock_dashboard(row)
    else:
        st.warning("No valid investment plan generated. Adjust your parameters or check data.")



def generate_profit_plan(df, budget, allocations):
    # ✅ PRE-FILTER: Remove junk stocks before scoring and tier allocation
    df = df[
        (df["AI Recommendation (0–10)"] >= 5) &
        (df["AI Score Label"] != "🔴 Avoid")
    ].copy()

    # ✅ Reset ranking to use actual Score, not percentiles
    df["Risk Tier"] = df["Risk Tier"].fillna("Medium")

    # ✅ Sort by Score, then AI Recommendation, then Volume, then lowest Volatility
    df_sorted = df.sort_values(
        by=["Score", "AI Recommendation (0–10)", "Volume", "Volatility (%)"],
        ascending=[False, False, False, True]
    ).copy()

    plan_rows = []
    total_spent = 0
    total_profit = 0


    used_risk_alloc = {"Low": 0, "Medium": 0, "High": 0}
    total_allocated = 0

    for _, row in df_sorted.iterrows():
        risk = row["Risk Tier"]
        # -----debug
        print(f"🔍 Evaluating {row['Ticker']} — Score: {row.get('Score')}, Risk: {row['Risk Tier']}, Used Alloc: {used_risk_alloc[risk]:.2f}, Total Alloc: {total_allocated:.2f}")
        #----Debug
        if risk not in allocations:
            continue
        if total_allocated >= 1.0:
            break
        # Always include if there's allocation space AND it's one of the top 5 best stocks
        top_5_cutoff = df_sorted["Score"].nlargest(5).min()
        is_top_5 = row.get("Score", 0) >= top_5_cutoff

        # Allow if within risk, OR it’s one of the top 5, OR it’s safer than the alternative
        within_risk = used_risk_alloc[risk] + 0.2 <= allocations[risk] / 100
        score_override = is_top_5 or risk == "Low"

        if total_allocated + 0.2 <= 1.0 and (within_risk or score_override):

            # 💰 Calculate tier budget
            tier_budget = budget * 0.2

            # 💵 Get price and compute shares
            price = row.get("Last Close ($)", 0)
            shares = int(tier_budget // price)

            # ❌ Not enough budget to buy even 1 share
            if shares == 0:
                print(f"❌ SKIPPED: {row['Ticker']} — Not enough budget to buy even 1 share at ${price:.2f}")
                continue

            # 💸 Calculate cost and profit
            cost = shares * price
            volatility_pct = row.get("Volatility (%)", 3)
            est_sell_price = price * (1 + (volatility_pct / 100))
            potential_profit = (est_sell_price - price) * shares

            # ✅ Debug confirmation
            print(f"✅ INCLUDED: {row['Ticker']} — Reason: {'Within risk' if within_risk else 'Score override'}, Shares: {shares}, Cost: {cost:.2f}")


            plan_rows.append({
                "Ticker": row["Ticker"],
                "Company Name": row.get("Company Name", row["Ticker"]),
                "Risk Tier": risk,
                "AI Score": row.get("AI Recommendation (0–10)", row.get("AI Score", "N/A")),
                "Score": row.get("Score", "N/A"),
                "Buy Price ($)": round(price, 2),
                "Predicted Sell Price ($)": round(est_sell_price, 2),
                "Shares": shares,
                "Allocation $": round(cost, 2),
                "Estimated Profit $": round(potential_profit, 2),
                "Sector": row.get("Sector", "N/A"),
                "Sentiment": row.get("Sentiment", ""),
                "Catalyst Tag": row.get("Catalyst Tag", ""),
                "Open Bias Signal": row.get("Open Bias Signal", ""),
                "Bias+Strength Tag": row.get("Bias+Strength Tag", ""),
                "Premarket Signal": row.get("Premarket Signal", ""),
                "Postmarket Signal": row.get("Postmarket Signal", "")
            })

            total_spent += cost
            total_profit += potential_profit
            used_risk_alloc[risk] += 0.2
            total_allocated += 0.2

    return pd.DataFrame(plan_rows), total_spent, total_profit

def evaluate_trade_quality(row):
    score = 0
    red_flags = []

    # ✅ Momentum Quality Scoring
    if row.get("Volume Ratio", 0) >= 1.5:
        score += 1
    if row.get("Triple Match", False):
        score += 2
    if row.get("Has Catalyst", False):
        score += 1
    if row.get("RSI", 0) < 75:
        score += 1
    if row.get("AI Recommendation (0–10)", 0) >= 6.5:
        score += 1
    if row.get("Open Bias Signal") in ["🟡 Mild Bias", "🟢 Strong Bias"]:
        score += 1

    # ❌ Risk Factors
    if row.get("RSI", 0) > 75:
        red_flags.append("Overbought (RSI > 75)")
    if row.get("Risk Tier") == "High":
        red_flags.append("High Risk Tier")
    if not row.get("Has Catalyst", True):
        red_flags.append("No Fresh Catalyst")
    if row.get("Sector Strength", 1) == 0:
        red_flags.append("Weak Sector")

    # 🛡️ Add fallback reason if excluded but no clear flags
    if score < 4 and not red_flags:
        red_flags.append("Low MQS due to overall weakness")

    return pd.Series({
        "MQS": score,
        "Red Flags": "; ".join(red_flags),
        "Trade Valid": score >= 4 and not red_flags
    })



def show_stock_dashboard(row):
    ticker = row['Ticker']
    stock = yf.Ticker(ticker)
    hist_daily = stock.history(period="30d", interval="1d")  # ✅ added here

    # 📈 Pull data for trend alignment across timeframes
    hist_hour = stock.history(period="1d", interval="1h")
    hist_7d = stock.history(period="7d", interval="1h")
    hist_30d = stock.history(period="30d", interval="1d")
    hist_90d = stock.history(period="90d", interval="1d")

    # 📉 Helper to determine trend direction based on slope
    def get_trend_direction(hist_df):
        if len(hist_df) > 1:
            x = np.arange(len(hist_df))
            y = hist_df['Close'].values
            slope = np.polyfit(x, y, 1)[0]
            if slope > 0.01:
                return "uptrend"
            elif slope < -0.01:
                return "downtrend"
            else:
                return "sideways"
        return "sideways"

    # 🔁 Get trend directions for each timeframe
    trend_hourly = get_trend_direction(hist_hour)
    trend_7d = get_trend_direction(hist_7d)
    trend_30d = get_trend_direction(hist_30d)
    trend_90d = get_trend_direction(hist_90d)

    # 🧠 Use hourly trend for Technical Outlook #1
    trend_desc = trend_hourly  # used in point 1 of GPT summary

    # 🧠 Compute alignment summary for display and GPT prompt
    trends = [trend_hourly, trend_7d, trend_30d, trend_90d]
    up = trends.count("uptrend")
    down = trends.count("downtrend")

    if up == 4:
        trend_summary = "All timeframes show aligned uptrends — strong bullish signal."
    elif up == 3:
        trend_summary = "Most trends are upward — potential positive momentum building."
    elif down == 4:
        trend_summary = "All timeframes aligned in downtrend — strong bearish signal."
    elif down == 3:
        trend_summary = "Most trends point downward — negative pressure likely."
    else:
        trend_summary = "Trend signals are mixed — proceed with caution."


    # Fetch hourly data once for both chart and AI reasoning
    hist_hour = stock.history(period="1d", interval="1h")
    if len(hist_hour) > 1:
        x_vals = np.arange(len(hist_hour))
        y_vals = hist_hour['Close'].values
        z = np.polyfit(x_vals, y_vals, 1)
        hourly_slope = z[0]
        hourly_trend_desc = "uptrend" if hourly_slope > 0.01 else "downtrend" if hourly_slope < -0.01 else "sideways"
    else:
        hourly_trend_desc = "sideways"

    tabs = st.tabs([
        "⏰ Hourly", "🗓️ Last 7 Days", "🗓️ Last 30 Days", "🗓️ Last 90 Days",
        "📉 RSI", "📊 Analyst Overview", "🧠 AI Justification"
    ])

    # ✅ PLACE THIS HELPER FUNCTION HERE
    def add_bollinger_and_trend(fig, hist_df, label_prefix=""):
        if len(hist_df) > 1:
            x = np.arange(len(hist_df))
            y = hist_df['Close'].values
            trend = np.poly1d(np.polyfit(x, y, 1))(x)
            fig.add_trace(go.Scatter(x=hist_df.index, y=trend, name=f"{label_prefix}Trend", line=dict(dash='dot')))

        if len(hist_df) >= 20:
            hist_df['SMA20'] = hist_df['Close'].rolling(20).mean()
            hist_df['stddev'] = hist_df['Close'].rolling(20).std()
            hist_df['Upper'] = hist_df['SMA20'] + 2 * hist_df['stddev']
            hist_df['Lower'] = hist_df['SMA20'] - 2 * hist_df['stddev']
            fig.add_trace(go.Scatter(x=hist_df.index, y=hist_df['Upper'], name=f"{label_prefix}Upper Band", line=dict(dash='dot')))
            fig.add_trace(go.Scatter(x=hist_df.index, y=hist_df['Lower'], name=f"{label_prefix}Lower Band", line=dict(dash='dot')))

    with tabs[0]:  # ⏰ Hourly
        hist_hour = stock.history(period="1d", interval="1h")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist_hour.index, y=hist_hour['Close'], name="Hourly Close", mode='lines'))
        fig.add_trace(go.Scatter(x=hist_hour.index, y=hist_hour['Close'].rolling(3).mean(), name="3H MA"))
        fig.add_trace(go.Scatter(x=hist_hour.index, y=hist_hour['Close'].rolling(6).mean(), name="6H MA"))
        
        add_bollinger_and_trend(fig, hist_hour, label_prefix="Hourly ")

        fig.update_layout(title=f"{ticker} - Intraday Chart", template="plotly_white", xaxis_title="Hour", yaxis_title="Price ($)")
        st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:  # Last 7 Days
        hist_7d = stock.history(period="7d", interval="1h")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist_7d.index, y=hist_7d['Close'], name="Close", mode='lines'))
        fig.add_trace(go.Scatter(x=hist_7d.index, y=hist_7d['Close'].rolling(3).mean(), name="3H MA"))
        fig.add_trace(go.Scatter(x=hist_7d.index, y=hist_7d['Close'].rolling(6).mean(), name="6H MA"))
        add_bollinger_and_trend(fig, hist_7d, label_prefix="7D ")
        fig.update_layout(title=f"{ticker} - Last 7 Days", template="plotly_white", xaxis_title="Hour", yaxis_title="Price ($)")
        st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:  # Last 30 Days
        hist_30d = stock.history(period="30d", interval="1d")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist_30d.index, y=hist_30d['Close'], name="Close", mode='lines'))
        fig.add_trace(go.Scatter(x=hist_30d.index, y=hist_30d['Close'].rolling(5).mean(), name='5-Day MA'))
        fig.add_trace(go.Scatter(x=hist_30d.index, y=hist_30d['Close'].rolling(10).mean(), name='10-Day MA'))
        add_bollinger_and_trend(fig, hist_30d, label_prefix="30D ")
        fig.update_layout(title=f"{ticker} - Last 30 Days", template="plotly_white", xaxis_title="Date", yaxis_title="Price ($)")
        st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:  # Last 90 Days
        hist_90d = stock.history(period="90d", interval="1d")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist_90d.index, y=hist_90d['Close'], name="Close", mode='lines'))
        fig.add_trace(go.Scatter(x=hist_90d.index, y=hist_90d['Close'].rolling(10).mean(), name='10-Day MA'))
        fig.add_trace(go.Scatter(x=hist_90d.index, y=hist_90d['Close'].rolling(20).mean(), name='20-Day MA'))
        add_bollinger_and_trend(fig, hist_90d, label_prefix="90D ")
        fig.update_layout(title=f"{ticker} - Last 90 Days", template="plotly_white", xaxis_title="Date", yaxis_title="Price ($)")
        st.plotly_chart(fig, use_container_width=True)

    with tabs[4]:
        delta = hist_daily['Close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss
        hist_daily['RSI'] = 100 - (100 / (1 + rs))

        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=hist_daily.index, y=hist_daily['RSI'], name="RSI"))
        fig_rsi.update_layout(title=f"{ticker} - RSI (14)", template="plotly_white", xaxis_title="Date", yaxis_title="RSI")
        st.plotly_chart(fig_rsi, use_container_width=True)

    with tabs[5]:
        info = stock.info
        price = info.get("currentPrice", "N/A")
        change = info.get("regularMarketChange", "N/A")
        pct = info.get("regularMarketChangePercent", "N/A")
        volume = info.get("volume", "N/A")
        target = info.get("targetMeanPrice", "N/A")
        consensus = info.get("recommendationKey", "N/A")
        opinions = info.get("numberOfAnalystOpinions", "N/A")
        
        st.markdown(f"## **{ticker}**")
        st.markdown("### 🧠 Market Analyst Summary  \n<sub>Based on real-time market data</sub>", unsafe_allow_html=True)
        if USE_OPENAI and (consensus == "N/A" or opinions == "N/A"):
            st.info("⚠️ Incomplete analyst data. Using AI estimate...")
            prompt = f"""
            Provide a simple analyst-style summary for {ticker}:
            - Price: {price}, Change: {change} ({pct}%), Volume: {volume}
            - Analyst Consensus: {consensus}, Target: {target}, Opinions: {opinions}
            Respond with: tone + rating (Strong Buy, Buy, Hold, Sell) + reason.
            """
            summary = call_openai_chat(prompt)
            st.markdown(summary or "⚠️ AI failed to respond.")
        else:
            st.markdown(f"""
            - **Price**: ${price}  
            - **Change**: {change} ({pct}%)  
            - **Target Price**: ${target}  
            - **Consensus**: {consensus}  
            - **Analyst Opinions**: {opinions}
            """)

    with tabs[6]:
        st.markdown(f"## **{row['Ticker']}**")  # Bold Ticker Header

        if USE_OPENAI:
            st.markdown("### 🧠 Technical Outlook  \n<sub>Generated using AI + technical indicators</sub>", unsafe_allow_html=True)

            # ✅ Use pre-computed RSI from hist_daily
            latest_rsi = round(hist_daily['RSI'].dropna().iloc[-1], 2) if not hist_daily['RSI'].dropna().empty else "N/A"

            # ✅ Show both trend insights visually
            st.markdown(f"**Technical Outlook for {ticker}:**")
            st.markdown(f"• Hourly Trend: **{trend_desc}**")
            st.markdown(f"• 📊 Multi-Timeframe Alignment: {trend_summary}")

            # ✅ Send both trend and alignment into GPT prompt
            chart_prompt = f"""
            You are a trading assistant analyzing {ticker}.

            - Current RSI: {latest_rsi}
            - Technical Score: {row.get("Score", "N/A")}
            - Hourly Trend: {trend_desc}
            - Multi-Timeframe Alignment: {trend_summary}

            Summarize the technical outlook in 5 bullet points:
            1. Overall price trend (based on hourly trend)
            2. RSI condition (use the real RSI value!)
            3. Pattern/momentum
            4. Support/resistance
            5. Entry recommendation

            Then add a separate line summarizing the multi-timeframe trend alignment.
            Only use the alignment summary provided — do not recalculate.
            """

            analysis = call_openai_chat(chart_prompt)
            if analysis:
                st.info(analysis)
            else:
                st.warning("⚠️ AI failed to respond. Please check OpenAI connection.")

            st.markdown("### 🧠 AI Score Justification  \n<sub>AI reasoning behind recommendation score</sub>", unsafe_allow_html=True)
            score_summary = get_final_score_justification(str(row))
            if score_summary:
                st.info(score_summary)

