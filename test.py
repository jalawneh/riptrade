import yfinance as yf
import pandas as pd

def get_premarket_change(ticker):
    try:
        df = yf.download(ticker, period="2d", interval="1d", progress=False)
        prev_close = df['Close'].iloc[-2].item() if len(df) >= 2 else None
        current = df['Close'].iloc[-1].item() if len(df) >= 1 else None
        print(f"[📉 yf.download] {ticker} → Prev Close: {prev_close}, Last Close: {current}")
    except Exception as e:
        print(f"[❌ ERROR] download() failed: {e}")
        prev_close, current = None, None

    # Fallback to info() if needed
    if prev_close is None or current is None or pd.isna(prev_close) or pd.isna(current):
        try:
            t = yf.Ticker(ticker)
            info = t.info
            prev_close = info.get("previousClose", prev_close)
            current = info.get("currentPrice", current)
            print(f"[ℹ️ Fallback info] {ticker} → Prev Close: {prev_close}, Current: {current}")
        except Exception as e:
            print(f"[❌ ERROR] info() fallback failed: {e}")

    # Safe computation
    if prev_close is not None and current is not None and not pd.isna(prev_close) and not pd.isna(current):
        pct_change = round(((current - prev_close) / prev_close) * 100, 2)
        print(f"[📊 Result] Premarket % Change for {ticker}: {pct_change}%")
    else:
        print(f"[⚠️ Incomplete data] Could not compute % change for {ticker}.")

if __name__ == "__main__":
    symbol = input("🔍 Enter a ticker symbol (e.g. AAPL): ").upper()
    get_premarket_change(symbol)
