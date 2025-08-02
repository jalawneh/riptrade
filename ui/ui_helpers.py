import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import pandas as pd

def highlight_risk_tier(val):
    color = {
        "Low": "background-color: #d4edda; color: #155724",     # Greenish
        "Medium": "background-color: #fff3cd; color: #856404",  # Yellowish
        "High": "background-color: #f8d7da; color: #721c24"     # Reddish
    }.get(val, "")
    return color


def display_scan_results(df, title="📊 Scan Results", show_charts=True):
    st.markdown(f"### {title}")


    def highlight_premarket(val):
        return 'background-color: #e6f7ff'  # Light blue

    def highlight_postmarket(val):
        return 'background-color: #fff3e6'  # Light orange


    # Reorder columns to push all premarket/postmarket fields to the end
    cols_to_end = [
        "Premarket Price", "Premarket % Change", "Premarket Time", "Premarket Score", "Premarket Signal",
        "Postmarket Price", "Postmarket % Change", "Postmarket Time", "Postmarket Score", "Postmarket Signal"
    ]

    # Get all other columns first
    remaining_cols = [col for col in df.columns if col not in cols_to_end]

    # Reorder DataFrame
    df = df[remaining_cols + cols_to_end]

    
    
    styled = df.style

    # Conditional styling based on column existence
    if "Change (%)" in df.columns:
        styled = styled.background_gradient(cmap="Greens", subset=["Change (%)"])
    if "Volatility (%)" in df.columns:
        styled = styled.background_gradient(cmap="YlGnBu", subset=["Volatility (%)"])
    if "Volume Ratio" in df.columns:
        styled = styled.background_gradient(cmap="PuBu", subset=["Volume Ratio"])
    if "Risk Score" in df.columns:
        styled = styled.background_gradient(cmap="Oranges", subset=["Risk Score"])
    if "AI Recommendation (0–10)" in df.columns:
        styled = styled.background_gradient(cmap="Greens", subset=["AI Recommendation (0–10)"])
    if "Risk Tier" in df.columns:
        styled = styled.map(highlight_risk_tier, subset=["Risk Tier"])

    # ✅ Chain methods on the `styled` object directly
    styled = styled.format({
        "Volume": lambda x: f"{x:,.0f}" if pd.notnull(x) else "N/A",
        "Avg Volume": lambda x: f"{x:,.0f}" if pd.notnull(x) else "N/A",
        "Previous Close ($)": lambda x: f"${x:.2f}" if pd.notnull(x) else "N/A",
        "Last Close ($)": lambda x: f"${x:.2f}" if pd.notnull(x) else "N/A",
        "Open ($)": lambda x: f"${x:.2f}" if pd.notnull(x) else "N/A",
        "Change (%)": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
        "Volatility (%)": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
        "Volume Ratio": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
        "Gap-Up %": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
        "RSI": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
        "Score": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
        "Postmarket Score": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
        "Premarket Score": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
        "Risk Score": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
        "AI Recommendation (0–10)": lambda x: f"{x:.1f}" if pd.notnull(x) else "N/A",
        "Premarket Price": lambda x: f"${x:.2f}" if pd.notnull(x) else "N/A",
        "Premarket % Change": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
        "Postmarket Price": lambda x: f"${x:.2f}" if pd.notnull(x) else "N/A",
        "Postmarket % Change": lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A",
    }).map(highlight_premarket, subset=[
        "Premarket Price", "Premarket % Change", "Premarket Time", "Premarket Score", "Premarket Signal"
    ]).map(highlight_postmarket, subset=[
        "Postmarket Price", "Postmarket % Change", "Postmarket Time", "Postmarket Score", "Postmarket Signal"
    ])

    st.write(styled)

    if show_charts:
        for i, row in df.reset_index().iterrows():
            col1, col2 = st.columns([2, 1])
            with col1:
                st.subheader(f"{i+1}. {row['Ticker']} - {row['Company Name']}")
                st.markdown(f"""
                **Sector**: {row['Sector']}  
                **Volume**: {row['Volume']:,}  
                **Change**: {row['Change (%)']}%  
                **Volatility**: {row['Volatility (%)']}%  
                **AI Score**: {row['AI Recommendation (0–10)']}
                """)
                with st.expander("📘 AI Notes"):
                    st.markdown(row.get("AI Notes", "⚠️ None"))

            with col2:
                try:
                    hist = yf.Ticker(row['Ticker']).history(period="90d", interval="1d")
                    if hist.empty or len(hist) < 2:
                        st.warning("⚠️ No recent price data available.")
                        continue

                    hist['EMA5'] = hist['Close'].ewm(span=5).mean()
                    hist['EMA20'] = hist['Close'].ewm(span=20).mean()

                    fig = go.Figure()
                    fig.add_trace(go.Candlestick(
                        x=hist.index,
                        open=hist['Open'],
                        high=hist['High'],
                        low=hist['Low'],
                        close=hist['Close'],
                        name='Price',
                        increasing_line_color='green',
                        decreasing_line_color='red',
                        showlegend=False
                    ))
                    fig.add_trace(go.Scatter(x=hist.index, y=hist['EMA5'], name="EMA 5", line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=hist.index, y=hist['EMA20'], name="EMA 20", line=dict(color='orange')))

                    fig.update_layout(
                        height=260,
                        margin=dict(l=0, r=0, t=10, b=0),
                        xaxis=dict(showticklabels=False),
                        yaxis=dict(showticklabels=False),
                        template="plotly_white"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"⚠️ Failed to load chart for {row['Ticker']}. Error: {str(e)}")



def show_column_definitions():
        with st.expander("ℹ️ Column Definitions"):
                st.markdown("""
            ### ℹ️ Column Definitions

            #### **Score**
            🔹 Composite value (0–100) based on:

            - 📈 **Change %** — Daily price movement  
            - ⚡ **Volatility %** — Daily price swing  
            - 📊 **Volume** — Trading activity (scaled)  
            - 🤖 **AI Recommendation (0–10)** — GPT sentiment-based score

            **Higher = Stronger technical setup**  
            **Lower = Weak/no momentum**

            ---

            #### **AI Recommendation (0–10)**
            🧠 GPT-based confidence score

            - 10 = Strong Buy  
            - 7–9 = Likely Buy  
            - 4–6 = Moderate or uncertain  
            - 0–3 = Avoid

            **Higher = Bullish signal**  
            **Lower = Bearish or avoid**

            ---

            #### **AI Score Label**
            🔖 Human-readable AI classification:

            - 🟢 **Strong Buy**  
            - 🟡 **Moderate Opportunity**  
            - 🔴 **Avoid**  
            - ⚠️ **Caution**

            Used in classification logic

            ---

            #### **Volatility (%)**
            🔁 Daily average price range over 30 days

            - **Higher = More risk/opportunity**  
            - **Lower = More stable**

            ---

            #### **Catalyst Tag**
            #### 🔥 **Triple-Match Predictive Price Surge**
            **Catalyst Tag: 🔥 Triple-Match Surge** appears when a stock meets all 3 leading indicators:
            1- Belongs to a high-momentum sector (e.g., AI, EV, Consumer Cyclical)
            2- Pre-market volume ≥ 2× average
            3- Breaking news, earnings, parternship, analyst upgrade or speculation catalyst

            ⏰ **Timing Tip:**
            Run scans during these optimal windows (Central Time):
            - **6:15 AM** – Basic scan (volume + headline check)
            - **7:15 AM** – Best time to catch all 3 signals
            - **8:00–8:30 AM** – Confirm strength via VWAP hold

            Triple-Match setups are most actionable **before 8:30 AM CT** for early entry trades.


            #### **Volume**
            📊 Total shares traded today

            - Compared to average — used in volume ratio  
            - High volume = strength or news  
            - Low volume = lack of conviction

            ---

            #### **Volume Ratio**
            ⚖️ Today's volume / average volume

            - > 1.5 = Unusual volume surge  
            - < 1.0 = Weak trading interest

            ---

            #### **Gap-Up %**
            📈 Open price gap vs. previous close

            - Positive gap = bullish signal  
            - Negative gap = selling pressure

            ---

            #### **RSI**
            📉 Relative Strength Index (0–100)

            - <30 = Oversold  
            - >70 = Overbought  
            - 50–60 = Neutral/bullish range

            ---

            #### **Risk Score (0–100)**
            📊 Composite risk measure from:

            - **Volatility**
            - **Volume Ratio**
            - **RSI**
            - **Gap-Up %**
            - **Change %**
            - **AI Sentiment**

            **Lower = Safer**  
            **Higher = More risk exposure**

            ---

            #### **Risk Tier**
            🔺 Algorithmic tiering based on risk indicators

            - 🟢 **Low** = Stable behavior, good sentiment  
            - 🟡 **Medium** = Some risk, watch closely  
            - 🔴 **High** = Volatile or negative signals

            ---

            #### **AI Notes**
            🧠 GPT summary of market activity or news driver

            ---

            #### **AI Summary**
            🧠 GPT sentiment headline (bullish or bearish)
            """)

import streamlit as st

def show_full_column_definitions():
    with st.expander("ℹ️ Column Definitions"):
        st.markdown("""
### ℹ️ Column Definitions

---

#### **Score**
🔹 Composite technical momentum score (0–100), based on:

- 📈 **% Change** — Daily price move  
- ⚡ **Volatility** — Intra-day range  
- 📊 **Volume** — Compared to average  
- 🤖 **AI Recommendation (0–10)**

**Higher = Stronger setup**

---

#### **AI Recommendation (0–10)**
🧠 GPT-based confidence rating:

- 10 = Strong Buy  
- 7–9 = Likely Buy  
- 4–6 = Neutral  
- 0–3 = Avoid

---

#### **Open Bias Score**
📊 Normalized (0–100) bias based on pre/post-market strength:

- Combines:
  - **Premarket/Postmarket % Change**
  - **Gap-Up %**

- Normalized using a ±30 range, then scaled to 0–100

---

#### **Open Bias Signal**
🧭 Label derived from **Open Bias Score**:

- 🟢 ≥ 70 → Strong Bias  
- 🟡 ≥ 50 → Mild Bias  
- ⚠️ ≥ 30 → Weak Bias  
- 🔴 < 30 or None → No Clear Bias

---

#### **Bias+Strength Tag**
🔥 **"Breakout Watch"** tag appears when:

- `Open Bias Score ≥ 70`  
- `Score ≥ 70`

Signals strong pre/post-market + high overall setup

---

#### **Premarket Score (0–100)**
📊 Measures early activity based on:

- **% Change** from yesterday's close  
- **Gap-Up %**  
- **Volume Ratio**

All inputs scaled and capped to avoid distortion

---

#### **Premarket Signal**
🧠 Derived from Premarket Score:

- 🟢 ≥ 70 = Strong  
- 🟡 ≥ 50 = Moderate  
- ⚠️ ≥ 30 = Weak  
- 🔴 < 30 = Flat  
- ⚫ None = No Data

---

#### **Postmarket Score (0–100)**
📊 Same logic as Premarket Score, but based on post-close movement

---

#### **Postmarket Signal**
🧠 Based on Postmarket Score:

- 🟢 ≥ 70 = Strong  
- 🟡 ≥ 50 = Moderate  
- ⚠️ ≥ 30 = Weak  
- 🔴 < 30 = Flat  
- ⚫ None = No Data

---

#### **Gap-Up %**
📈 Open or after-hours gap vs. previous close:

- **Positive** = Bullish pressure  
- **Negative** = Early selling

---

#### **Volume Ratio**
⚖️ Volume today / Average volume

- > 1.5 = Surge  
- < 1.0 = Low activity

---

#### **RSI**
📉 Relative Strength Index:

- < 30 = Oversold  
- > 70 = Overbought  
- Neutral = 50–60

---

#### **Risk Score (0–100)**
📊 Composite risk exposure metric derived from:

- ⚡ **Volatility (%)** — Most heavily weighted  
- 📉 **RSI < 50** — Penalizes bearish pressure  
- 🤖 **AI Recommendation** — Low sentiment = higher risk  
- 📈 **Gap-Up %** — Big gaps imply instability  
- 📊 **Volume Ratio** — Low relative volume = risk  
- 📍 **% Change** — Extreme price moves = caution

**Weighting:**

- 50% Volatility  
- 15% Volume Ratio (inverse-scaled)  
- 10% Gap-Up %  
- 10% RSI Penalty (if RSI < 50)  
- 10% AI Score Penalty (if AI < 10)  
- 5% Daily % Change (capped at 15%)

**Lower score = safer setup**  
**Higher score = more volatility, weaker sentiment, or instability**

---

#### **Risk Tier**
🔺 Risk classification using:

- Volatility, RSI, Volume Ratio, Gap %, Change %, AI Score

- 🟢 Low = Safer  
- 🟡 Medium = Mixed signals  
- 🔴 High = Volatile or bearish

---

#### **AI Summary / Notes**
🧠 GPT-generated summary of context, catalyst, or trade setup

---

#### **Market State**
🕒 Indicates which session the scanner is operating in:

- **PRE** = Pre-market hours  
- **REGULAR** = Regular trading session  
- **POST** = After-hours (post-market)

Determined based on real-time clock vs. U.S. market hours.

**Impacts logic for:**

- 📊 **Open Bias Score** — Uses pre/post data depending on market state  
- 🧠 **Signal interpretation** — PRE and POST activity only shown when relevant  
- 📈 **Breakout Detection** — Focuses on PRE data if scanning during open market
        """)

def inject_red_button_style():
    st.markdown("""
        <style>
        div.stButton > button {
            background-color: #d9534f;
            color: white;
            border: none;
            padding: 0.5em 1em;
            border-radius: 6px;
            font-weight: 600;
        }
        div.stButton > button:hover {
            background-color: #c9302c;
        }
        </style>
    """, unsafe_allow_html=True)

import streamlit as st

