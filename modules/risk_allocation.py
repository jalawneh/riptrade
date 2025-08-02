import streamlit as st
import pandas as pd
import requests
from bs4 import BeautifulSoup
from textblob import TextBlob
from utils.openai_helper import call_openai_chat, is_ai_enabled

# =================== Top of risk_allocation.py ===================

ROW_COLOR_MAP = {
    "Low": "#EAF7F1",       # Very light green
    "Medium": "#FFF8E6",    # Very light yellow
    "High": "#FAE5E5"       # Very light red
}

CELL_COLOR_MAP = {
    "Low": "#A3D5C3",       # Darker green
    "Medium": "#F1DCA7",    # Darker yellow
    "High": "#F5A3A3"       # Darker red
}

def color_risk_tier(val):
    return f"background-color: {CELL_COLOR_MAP.get(val, '')}"

def assign_final_risk_tier(row):
    label = str(row.get("AI Score Label", "")).strip().lower()
    risk = str(row.get("Risk Tier", "")).strip().lower()

    if "caution" in label and risk == "high":
        return None
    if "avoid" in label and risk == "high":
        return None
    if "caution" in label:
        return "High"
    if "avoid" in label and risk == "medium":
        return "High"
    if "avoid" in label and risk == "low":
        return "Medium"
    if any(x in label for x in ["strong buy", "buy"]) and risk == "medium":
        return "Low"
    if any(x in label for x in ["strong buy", "buy"]) and risk == "low":
        return "Low"
    if "moderate opportunity" in label:
        return "Medium"
    return None

def scrape_yahoo_finance():
    url = 'https://finance.yahoo.com'
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    articles = []
    for item in soup.find_all('h3'):
        title = item.get_text()
        link = item.find('a')['href']
        articles.append({'title': title, 'link': link})
    return articles

def scrape_cnbc():
    url = 'https://www.cnbc.com'
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    articles = []
    for item in soup.find_all('h3', class_='Card-title'):
        title = item.get_text()
        link = item.find('a')['href']
        articles.append({'title': title, 'link': link})
    return articles

def scrape_marketwatch():
    url = 'https://www.marketwatch.com'
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    articles = []
    for item in soup.find_all('h3'):
        title = item.get_text()
        link = item.find('a')['href']
        articles.append({'title': title, 'link': link})
    return articles

def analyze_sentiment(articles):
    sentiments = []
    for article in articles:
        text = article['title']
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        sentiment = 'Neutral'
        if polarity > 0:
            sentiment = 'Bullish'
        elif polarity < 0:
            sentiment = 'Bearish'
        sentiments.append({'title': article['title'], 'sentiment': sentiment, 'polarity': polarity})
    return sentiments



def get_market_sentiment():
    articles = scrape_yahoo_finance() + scrape_cnbc() + scrape_marketwatch()
    sentiments = analyze_sentiment(articles)

    bullish_count = sum(1 for s in sentiments if s['sentiment'] == 'Bullish')
    bearish_count = sum(1 for s in sentiments if s['sentiment'] == 'Bearish')

    if bullish_count > bearish_count:
        trend_label = 'Bullish'
        sentiment_score = 7
    elif bearish_count > bullish_count:
        trend_label = 'Bearish'
        sentiment_score = 3
    else:
        trend_label = 'Neutral'
        sentiment_score = 5

    key_drivers = []
    if trend_label == 'Bullish':
        key_drivers += [
            "Positive earnings reports from major corporations indicate strong market confidence.",
            "Growth in major stock indices like S&P 500 and Nasdaq reflecting investor optimism."
        ]
    elif trend_label == 'Bearish':
        key_drivers += [
            "Increased geopolitical instability, including trade tensions and political unrest, is dampening market sentiment.",
            "High levels of volatility in the VIX indicate market fear and risk aversion."
        ]
    else:
        key_drivers.append("Mixed economic indicators, with strong GDP growth but concerns over inflation and interest rates.")

    key_drivers.append("Recent volatility in stock markets and concerns over inflation and interest rates are driving mixed sentiment.")

    return sentiment_score, trend_label, sentiments, key_drivers


def show_risk_allocation():
    st.title("⚖️ Set Risk Allocation")

    st.markdown("### 🎛️ Your Risk Preferences")
    with st.form("allocation_form"):
        col1, col2, col3 = st.columns(3)
        low = col1.number_input("Low Risk %", 0, 100, st.session_state.low_risk)
        med = col2.number_input("Medium Risk %", 0, 100, st.session_state.med_risk)
        high = col3.number_input("High Risk %", 0, 100, st.session_state.high_risk)
        submitted = st.form_submit_button("Save Allocation")

    if submitted:
        if low + med + high != 100:
            st.error("❌ The total must equal 100%.")
        else:
            st.session_state.low_risk = low
            st.session_state.med_risk = med
            st.session_state.high_risk = high
            st.success("✅ Allocations saved.")

    # --- Market Sentiment Analysis ---
    if is_ai_enabled():
        st.markdown("---")
        st.markdown("### 🤖 AI Market Sentiment")

        sentiment_score, trend_label, sentiments, key_drivers = get_market_sentiment()
        st.info(f"Sentiment Score: {sentiment_score}")
        st.info(f"Trend Label: {trend_label}")

        st.markdown("### 🗭 Sentiment Summary")
        st.write(f"The market is currently **{trend_label}** with a sentiment score of {sentiment_score}.")
        st.write("**Key Drivers:**")
        for driver in key_drivers:
            st.write(f"- {driver}")

        with st.expander("📋 Full News Breakdown"):
            for s in sentiments:
                st.write(f"- **{s['title']}** (Sentiment: {s['sentiment']}, Polarity: {s['polarity']:.2f})")

        if sentiment_score < 4:
            st.warning("📉 Bearish market — consider reducing exposure to high-risk assets.")
        elif sentiment_score > 6:
            st.success("📈 Bullish market — higher-risk positions may be rewarded.")
        else:
            st.info("⚖️ Neutral market — maintain a balanced risk distribution.")

    # --- Risk Tier Breakdown from Market Scan ---
    if 'top10' not in st.session_state:
        st.warning("⚠️ Please run the Market Scan first.")
        return

    df = st.session_state.get("top10", pd.DataFrame())

    if df.empty:
        st.warning("⚠️ No market scan results found. Please run the Market Scan first.")
        return

    st.markdown("---")
    st.markdown("### 📊 Risk Classification of Candidates")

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



    
 #   classified = df.copy()

    classified = df.copy()

    # Assign new Final Risk Tier using combined AI label + Risk Tier logic
    classified["Final Risk Tier"] = classified.apply(assign_final_risk_tier, axis=1)
    classified.dropna(subset=["Final Risk Tier"], inplace=True)

    # (Optional) Ensure consistent column naming for downstream modules
    classified.rename(columns={"AI Recommendation (0–10)": "AI Recommendation (0–10)"}, inplace=True)

    # Ensure required display columns exist
    for col in [
        'Score', 'Open Bias Signal', 'Bias+Strength Tag',
        'Premarket Signal', 'Postmarket Signal'
    ]:
        if col not in classified.columns:
            classified[col] = ""


    st.session_state['allocated_stocks'] = classified

        # Show Risk Classification Table by Tier
    for tier in ['Low', 'Medium', 'High']:
        group = classified[classified['Final Risk Tier'] == tier]
        st.markdown(f"#### {tier} Risk Stocks ({len(group)})")
        if group.empty:
            st.write("- None")
        else:
            columns = [
                'Ticker', 'Company Name',
                'Score',
                'AI Score Label', 'Risk Tier',
                'Open Bias Signal', 'Bias+Strength Tag',
                'Premarket Signal', 'Postmarket Signal'
            ]
            valid_cols = [col for col in columns if col in group.columns]

            styled = (
                group[valid_cols]
                .style
                .format({"Score": "{:.2f}"})  # ✅ Format Score to 2 decimal places
                .apply(lambda _: [f"background-color: {ROW_COLOR_MAP.get(tier, '#ffffff')}"] * len(valid_cols), axis=1)
                .applymap(color_risk_tier, subset=["Risk Tier"])
            )


            st.dataframe(styled, use_container_width=True)


    st.success("✅ Stocks classified into risk tiers and ready for allocation!")


