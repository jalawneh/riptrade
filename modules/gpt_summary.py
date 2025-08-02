import streamlit as st
from utils.openai_helper import call_openai_chat
from utils.news_sources import fetch_all_news, fetch_news_impact_for_tickers
from utils.openai_helper import generate_market_prompt  # ✅ correct


@st.cache_data(show_spinner=False)
def get_gpt_insight(prompt):
    return call_openai_chat(prompt)


def show_gpt_summary(df=None, profit_plan=None):
    import streamlit as st
    from utils.news_sources import fetch_all_news
    from utils.openai_helper import generate_market_prompt

    if df is None:
        df = st.session_state.get("top10")
    if profit_plan is None:
        profit_plan = st.session_state.get("profit_plan")

   
    st.title("📊 GPT Market Summary")

    if df is None or df.empty:
        st.warning("⚠️ Please run a market scan first.")
        return

    # === GPT Summary of Market News (run once only) ===
    st.markdown("## 🧠 GPT Summary of Market News")

    if "gpt_market_summary" not in st.session_state or "market_news_articles" not in st.session_state:
        with st.spinner("Fetching latest financial news and running GPT..."):
            all_articles = fetch_all_news()
            if not all_articles:
                st.warning("No market news articles available.")
                return
            prompt = generate_market_prompt(df)
            summary = get_gpt_insight(prompt)
            st.session_state["gpt_market_summary"] = summary
            st.session_state["market_news_articles"] = all_articles

    st.markdown(st.session_state["gpt_market_summary"])

    # === Optional: Show Top Headlines ===
    if st.button("📜 Show Top News Headlines"):
        st.markdown("### 🗞️ Top News Headlines")
        for art in st.session_state["market_news_articles"]:
            st.markdown(f"#### 🌐 [{art['title']}]({art['link']})")
            st.markdown(f"**Source:** `{art['source']}` · **Type:** `{art.get('type', 'N/A')}`")
            st.markdown(art.get('summary', 'No summary provided.'))
            st.markdown("---")

    # === Ticker-Specific News Impact ===
    st.markdown("## 🧠 Ticker-Specific News Impact")

    use_profit_plan_tickers = st.radio(
        "🗂️ Which tickers should we analyze for company-specific news?",
        options=["All Selected Tickers", "Profit Plan Only"],
        index=1,
        key="news_source_radio"
    )

    # === Ticker-Specific News Impact ===
    st.markdown("## 🧠 Ticker-Specific News Impact")

    # ✅ Make sure the checkbox renders BEFORE button click
    if "show_gpt_commentary" not in st.session_state:
        st.session_state["show_gpt_commentary"] = False

    st.session_state["show_gpt_commentary"] = st.checkbox(
        "🔍 Show GPT Commentary for Each Article",
        value=st.session_state["show_gpt_commentary"]
    )


    if st.button("🔍 Fetch Ticker-Specific News Impact"):
        if use_profit_plan_tickers == "Profit Plan Only":
            tickers = extract_tickers_from_profit_plan(profit_plan)
            if tickers:
                fetch_and_render_ticker_news(tickers, profit_plan, get_gpt_insight, st.session_state["show_gpt_commentary"])

            else:
                st.info("📌 No Profit Plan tickers available.")
        else:
            tickers = extract_tickers_from_scan(df)
            if tickers:
                fetch_and_render_ticker_news(tickers, profit_plan, get_gpt_insight, st.session_state["show_gpt_commentary"])

            else:
                st.info("📌 No scanned tickers found.")


# ticker news helper function
def fetch_and_render_ticker_news(tickers, profit_plan, get_gpt_insight, show_gpt_commentary):
    import streamlit as st
    from utils.news_sources import fetch_news_impact_for_tickers
    

    with st.spinner("Fetching company-specific news and sentiment..."):
        ticker_news = fetch_news_impact_for_tickers(
            tickers=tickers,
            news_days=3,
            articles_per_ticker=3,
            use_gpt_sentiment=True
        )


    if not ticker_news:
        st.warning("No recent news found for selected tickers.")
        return

    
    profit_tickers = extract_tickers_from_profit_plan(profit_plan) if profit_plan is not None else []

    #-----article rendering loop

    for article in ticker_news:
        article_ticker = article['ticker'].upper()
        is_profit_ticker = article_ticker in [t.upper() for t in profit_tickers]

        ticker_display = f"💰 {article['ticker']}" if is_profit_ticker else article['ticker']

        st.markdown(f"#### {ticker_display} · 🌐 [{article['title']}]({article['link']})")
        st.markdown(f"**Source:** `{article['source']}`")
        st.markdown(f"**Summary:** {article['summary'] or 'N/A'}")

        # ✅ GPT Commentary moved right under Summary
        if show_gpt_commentary and article.get("summary"):
            gpt_prompt = f"""
            Analyze this company news for stock trading impact:

            Title: {article['title']}
            Summary: {article['summary']}

            Provide a 1–2 sentence insight on how this may affect the stock price.
            """
            with st.spinner("💬 GPT analyzing impact..."):
                gpt_response = get_gpt_insight(gpt_prompt)
            st.markdown(f"**AI Insight:** {gpt_response}")
        elif show_gpt_commentary:
            st.markdown("⚠️ No summary available for GPT analysis.")

        # ✅ Show Profit Plan sentiment (from "Sentiment" column)
        plan_entry = None
        if is_profit_ticker and (
            (isinstance(profit_plan, list) and len(profit_plan) > 0) or
            (hasattr(profit_plan, "empty") and not profit_plan.empty)
        ):
            if isinstance(profit_plan, list):
                plan_entry = next(
                    (item for item in profit_plan if isinstance(item, dict) and item.get("Ticker", "").upper() == article_ticker),
                    None
                )
            elif hasattr(profit_plan, "empty"):
                match = profit_plan[profit_plan["Ticker"].str.upper() == article_ticker]
                if not match.empty:
                    plan_entry = match.iloc[0].to_dict()

        if plan_entry:
            sentiment = plan_entry.get("Sentiment")
            if sentiment:
                st.markdown("🧠 **GPT Stock Sentiment:**")
                st.markdown(sentiment)

        st.markdown("---")




# Show skipped tickers (no news)
    tickers_with_articles = list(set([a['ticker'] for a in ticker_news]))
    tickers_without_news = list(set(tickers) - set(tickers_with_articles))
    if tickers_without_news:
        st.info(f"ℹ️ No news articles found for: {', '.join(tickers_without_news)}")        


def extract_tickers_from_scan(df):
    if df is not None and 'Ticker' in df.columns:
        return df['Ticker'].dropna().tolist()
    return []

def extract_tickers_from_profit_plan(profit_plan):
    if profit_plan is None:
        return []
    if isinstance(profit_plan, list):
        return [item['Ticker'] for item in profit_plan if 'Ticker' in item]
    elif hasattr(profit_plan, 'columns') and 'Ticker' in profit_plan.columns:
        return profit_plan['Ticker'].dropna().tolist()
    return []
