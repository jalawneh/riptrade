import pandas as pd
import yfinance as yf
import re
import requests
import numpy as np
from io import StringIO
import streamlit as st


def fetch_movers():
    def get_yahoo_table(url, slices=2):
        try:
            r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'})
            r.raise_for_status()
            tables = pd.read_html(StringIO(r.text))
            df = pd.concat(tables[:slices]) if slices <= len(tables) else tables[0]
            return df
        except:
            return pd.DataFrame()

    all_sources = [
        "https://finance.yahoo.com/gainers",
        "https://finance.yahoo.com/losers",
        "https://finance.yahoo.com/most-active",
        "https://finance.yahoo.com/screener/pre-market",
        "https://finance.yahoo.com/screener/new-highs"
    ]

    all_symbols = []
    for url in all_sources:
        table = get_yahoo_table(url, slices=3)
        if not table.empty and "Symbol" in table.columns:
            all_symbols.extend(table["Symbol"].tolist())

    tickers = list(set(s for s in all_symbols if isinstance(s, str) and s.isupper() and 1 <= len(s) <= 6))
    return tickers

from datetime import datetime
import re
import yfinance as yf

def analyze_stock(ticker, hist_intraday=None):
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        # ✅ Historical data
        hist = stock.history(period="30d", interval="1d", prepost=True)
        hist_intraday = stock.history(period="2d", interval="1h", prepost=True)

        if hist.empty or 'Close' not in hist:
            return None

        last_close = hist['Close'].iloc[-1]
        prev_close = hist['Close'].iloc[-2]
        open_price = hist['Open'].iloc[-1]
        volume = hist['Volume'].iloc[-1]
        avg_volume = hist['Volume'].rolling(10).mean().iloc[-1]
        change_pct = ((last_close - prev_close) / prev_close) * 100
        volatility = hist['Close'].pct_change().std() * 100

        gap_up_pct = ((open_price - prev_close) / prev_close) * 100
        volume_ratio = volume / avg_volume if avg_volume else 1.0

        # RSI Calculation
        delta = hist['Close'].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        rsi_value = rsi.iloc[-1] if not rsi.empty else 50

        # Risk Tier
        if volatility < 2.5:
            risk_tier = "Low"
        elif volatility < 5.0:
            risk_tier = "Medium"
        else:
            risk_tier = "High"

        # ✅ Premarket data
        premarket_price = info.get("preMarketPrice")
        regular_market_price = info.get("regularMarketPrice")
        previous_close_info = info.get("previousClose")
        market_state = info.get("marketState")
        premarket_time = info.get("preMarketTime")

        premarket_change_pct = ((premarket_price - previous_close_info) / previous_close_info * 100) if (premarket_price and previous_close_info) else None

        # ✅ Post-market data
        post_price = info.get("postMarketPrice")
        post_time = info.get("postMarketTime")

        # 🧪 DEBUG: Confirm if post-market data is available or not
        if post_price is None:
            print(f"❌ No post-market data for {ticker} — marketState: {market_state}")
        else:
            print(f"✅ Post-market data for {ticker}: ${post_price} — marketState: {market_state}")

        post_change_pct = ((post_price - previous_close_info) / previous_close_info * 100) if (post_price and previous_close_info) else None

        # ✅ Calculate premarket score
        premarket_score = 0 if premarket_price is None else calculate_premarket_score(premarket_change_pct, volume_ratio, gap_up_pct)

        # ✅ Calculate postmarket score
        post_gap_pct = ((post_price - last_close) / last_close * 100) if post_price and last_close else None
        postmarket_score = calculate_postmarket_score(post_change_pct, volume_ratio, post_gap_pct)

        # ✅ Interpret score into signals
        def interpret_score(score):
            if score is None:
                return "N/A"
            elif score >= 70:
                return "🟢 Strong"
            elif score >= 50:
                return "🟡 Moderate"
            elif score >= 30:
                return "⚠️ Weak"
            else:
                return "🔴 Flat"

        premarket_signal = interpret_score(premarket_score)
        postmarket_signal = interpret_score(postmarket_score)

        # ✅ Market Cap and Classification
        market_cap = info.get("marketCap", None)
        market_cap_b = round(market_cap / 1e9, 2) if market_cap else None
        market_cap_class = (
            "Large Cap" if market_cap and market_cap >= 10e9 else
            "Mid Cap" if market_cap and market_cap >= 2e9 else
            "Small/Micro Cap"
        )


        return {
            "Ticker": ticker,
            "Market Cap": market_cap,
            "Market Cap (B)": market_cap_b,
            "Market Cap Class": market_cap_class,
            "Company Name": re.sub(r'<.*?>', '', info.get('shortName', 'N/A')),
            "Sector": info.get("sector", "N/A"),
            "Previous Close ($)": round(prev_close, 2),
            "Last Close ($)": round(last_close, 2),
            "Open ($)": round(open_price, 2),
            "Change (%)": round(change_pct, 2),
            "Volume": int(volume),
            "Volatility (%)": round(volatility, 2),
            "Volume Ratio": round(volume_ratio, 2),
            "Gap-Up %": round(gap_up_pct, 2),
            "RSI": round(rsi_value, 2),
            "Risk Tier": risk_tier,
            "Premarket Price": round(premarket_price, 2) if premarket_price else None,
            "Premarket % Change": round(premarket_change_pct, 2) if premarket_change_pct else None,
            "Market State": market_state,
            "Premarket Time": datetime.fromtimestamp(premarket_time).strftime("%Y-%m-%d %H:%M:%S") if premarket_time else None,
            "Postmarket Price": round(post_price, 2) if post_price else None,
            "Postmarket % Change": round(post_change_pct, 2) if post_change_pct else None,
            "Postmarket Time": datetime.fromtimestamp(post_time).strftime("%Y-%m-%d %H:%M:%S") if post_time else None,
            "Premarket Score": round(premarket_score, 2) if premarket_score is not None else None,
            "Premarket Signal": premarket_signal,
            "Postmarket Score": round(postmarket_score, 2) if postmarket_score is not None else None,
            "Postmarket Signal": postmarket_signal,
        }

    except Exception as e:
        print(f"Error analyzing {ticker}: {e}")
        return None



def get_high_volume_movers():
    tickers = fetch_movers()
    st.sidebar.write(f"🔍 High Volume Movers: {len(tickers)} tickers")
    return tickers

def get_earnings_movers():
    try:
        url = "https://finance.yahoo.com/calendar/earnings"
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'})
        r.raise_for_status()
        tables = pd.read_html(StringIO(r.text))
        if tables and "Symbol" in tables[0].columns:
            tickers = list(tables[0]["Symbol"].dropna().unique())
            st.sidebar.write(f"📆 Earnings Movers: {len(tickers)} tickers")
            return tickers
    except:
        pass
    return []

def get_social_sentiment_tickers():
    tickers = ["TSLA", "NVDA", "AAPL", "AMD", "PLTR", "SOFI"]
    st.sidebar.write(f"💬 Social Sentiment Tickers: {len(tickers)} tickers")
    return tickers

def get_watchlist_tickers():
    try:
        df = pd.read_csv("watchlist.csv")
        tickers = list(df["Ticker"].dropna().unique()) if "Ticker" in df.columns else []
        st.sidebar.write(f"📋 Watchlist Tickers: {len(tickers)} tickers")
        return tickers
    except:
        return []

def gather_candidate_tickers(include_extra_sources=True):
    tickers = set()
    movers = fetch_movers()
    st.sidebar.write(f"📈 Base Movers (Yahoo): {len(movers)} tickers")
    tickers.update(movers)

    if include_extra_sources:
        tickers.update(get_high_volume_movers())
        tickers.update(get_earnings_movers())
        tickers.update(get_social_sentiment_tickers())
        tickers.update(get_watchlist_tickers())

    st.sidebar.write(f"🔢 Total Unique Tickers Gathered: {len(tickers)}")
    return list(tickers)

def bulk_fetch_price_data(tickers):
    try:
        df = yf.download(
            tickers=tickers,
            period="2d",
            interval="1m",  # 1-minute data for freshest premarket insight
            prepost=True,   # ✅ include premarket and postmarket
            group_by='ticker',
            threads=True
        )
        return df
    except Exception as e:
        st.warning(f"Error in bulk fetch: {e}")
        return None

def extract_premarket_metrics(bulk_df, tickers):
    from pandas.tseries.offsets import BDay
    premarket_data = {}

    for ticker in tickers:
        try:
            df = bulk_df[ticker].copy()
            df = df.reset_index()
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df = df[df["Datetime"].dt.tz_localize(None).dt.time < pd.to_datetime("09:30").time()]

            if df.empty:
                continue

            pre_price = df["Close"].iloc[-1]
            prev_close = df["Close"].iloc[0]  # Approx. prev premarket open
            change_pct = ((pre_price - prev_close) / prev_close) * 100 if prev_close else None

            premarket_data[ticker] = {
                "Extracted Premarket Price": round(pre_price, 2),
                "Extracted Premarket % Change": round(change_pct, 2) if change_pct else None
            }
        except Exception as e:
            premarket_data[ticker] = {
                "Extracted Premarket Price": None,
                "Extracted Premarket % Change": None
            }

    return premarket_data


def calculate_premarket_score(premarket_pct, volume_ratio, gap_pct):
    try:
        # Require ALL values to be present
        if any(pd.isna(val) or val is None for val in [premarket_pct, volume_ratio, gap_pct]):
            print(f"⚠️ Skipping Premarket Score — Missing data: "
                  f"premarket_pct={premarket_pct}, volume_ratio={volume_ratio}, gap_pct={gap_pct}")
            return None

        score = 0
        score += min((premarket_pct / 5) * 40, 40)
        score += min((volume_ratio / 3) * 30, 30)
        score += min((gap_pct / 5) * 30, 30)

        return round(min(score, 100), 2)
    except Exception as e:
        print(f"❌ Error in calculate_premarket_score: {e}")
        return None


def calculate_postmarket_score(post_pct, volume_ratio, gap_pct):
    try:
        # Require ALL values to be present
        if any(pd.isna(val) or val is None for val in [post_pct, volume_ratio, gap_pct]):
            print(f"⚠️ Skipping Postmarket Score — Missing data: "
                  f"post_pct={post_pct}, volume_ratio={volume_ratio}, gap_pct={gap_pct}")
            return None

        score = 0
        score += min((post_pct / 5) * 40, 40)
        score += min((volume_ratio / 2.5) * 30, 30)
        score += min((gap_pct / 5) * 30, 30)

        return round(min(score, 100), 2)
    except Exception as e:
        print(f"❌ Error in calculate_postmarket_score: {e}")
        return None


def merge_scan_results(df_market: pd.DataFrame, df_premarket: pd.DataFrame) -> pd.DataFrame:
    """
    Merge market and premarket scan results on 'Ticker', preferring non-null values from market scan,
    and falling back to premarket values. Adds a 'Source' column to indicate data origin.
    """

    if "Ticker" not in df_market.columns or "Ticker" not in df_premarket.columns:
        raise ValueError("Both DataFrames must contain a 'Ticker' column")

    # Merge on 'Ticker' with suffixes
    merged = pd.merge(df_market, df_premarket, on="Ticker", how="outer", suffixes=('_market', '_premarket'))
    result = pd.DataFrame()
    result["Ticker"] = merged["Ticker"]

    # Collect all unique fields across both scans
    field_roots = set(
        col.replace("_market", "").replace("_premarket", "")
        for col in merged.columns if col != "Ticker"
    )

    # Merge fields: prefer market values if present
    for field in field_roots:
        col_market = f"{field}_market"
        col_pre = f"{field}_premarket"

        if col_market in merged.columns and col_pre in merged.columns:
            result[field] = merged[col_market].combine_first(merged[col_pre])
        elif col_market in merged.columns:
            result[field] = merged[col_market]
        elif col_pre in merged.columns:
            result[field] = merged[col_pre]

    # Add 'Source' to indicate scan origin
    def determine_source(row):
        in_market = not pd.isna(row.get("Ticker_market"))
        in_pre = not pd.isna(row.get("Ticker_premarket"))
        if in_market and in_pre:
            return "Combined"
        elif in_market:
            return "Market"
        elif in_pre:
            return "Premarket"
        else:
            return "Unknown"

    result["Source"] = merged.apply(determine_source, axis=1)

    # Filter out rows without valid ticker
    result = result[result["Ticker"].notna()].reset_index(drop=True)

    return result
