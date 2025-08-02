import requests
from bs4 import BeautifulSoup
from utils.openai_helper import call_openai_chat  # Optional GPT relevance
import time


from datetime import datetime, timedelta

def fetch_company_news(ticker, days=3, limit=5):
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        raise ValueError("Missing FINNHUB_API_KEY in .env")

    end = datetime.utcnow().date()
    start = end - timedelta(days=days)

    url = (
        f"https://finnhub.io/api/v1/company-news?symbol={ticker}"
        f"&from={start}&to={end}&token={api_key}"
    )

    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)

    if response.status_code != 200:
        raise Exception(f"Finnhub company-news error: {response.status_code} - {response.text}")

    data = response.json()
    articles = []

    for item in data[:limit]:
        articles.append({
            'title': item.get('headline'),
            'link': item.get('url'),
            'source': item.get('source'),
            'summary': item.get('summary'),
            'datetime': item.get('datetime'),
            'ticker': ticker
        })

    return articles



def fetch_news_impact_for_tickers(tickers, news_days=3, articles_per_ticker=5, use_gpt_sentiment=False):
    combined = []

    for ticker in tickers:
        try:
            # Only using company news (free API)
            headlines = fetch_company_news(ticker, days=news_days, limit=articles_per_ticker)

            for article in headlines:
                article['ticker'] = ticker

                # If using GPT for sentiment
                if use_gpt_sentiment:
                    gpt_prompt = f"""
                    Analyze this company news for market impact.

                    Title: {article['title']}
                    Summary: {article['summary']}

                    1. Is the sentiment Bullish, Bearish, or Neutral?
                    2. Briefly explain how this might affect {ticker}'s stock price.
                    """

                    try:
                        sentiment_result = call_openai_chat(gpt_prompt)
                        article['gpt_sentiment'] = sentiment_result.strip()
                    except Exception as e:
                        article['gpt_sentiment'] = f"⚠️ GPT error: {e}"

                else:
                    article['gpt_sentiment'] = "N/A"

                combined.append(article)

        except Exception as e:
            print(f"Error for {ticker}: {e}")

    return combined



def extract_summary_from_url(url):
    """Fetches meta description or first paragraph from an article URL."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        res = requests.get(url, headers=headers, timeout=5)
        soup = BeautifulSoup(res.text, 'html.parser')

        # Try <meta name="description">
        meta = soup.find("meta", attrs={"name": "description"})
        if meta and meta.get("content"):
            return meta["content"].strip()

        # Else try first paragraph
        first_p = soup.find("p")
        if first_p:
            return first_p.get_text(strip=True)

    except Exception:
        return ""
    return ""

import os
from dotenv import load_dotenv

load_dotenv()

def fetch_finnhub_news(category='general', limit=10):
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        raise ValueError("Missing FINNHUB_API_KEY in .env")

    url = f"https://finnhub.io/api/v1/news?category={category}&token={api_key}"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)

    if response.status_code != 200:
        raise Exception(f"Finnhub API error: {response.status_code} - {response.text}")

    articles = []
    for item in response.json()[:limit]:
        articles.append({
            'title': item.get('headline'),
            'link': item.get('url'),
            'source': item.get('source', 'Finnhub'),
            'summary': item.get('summary'),
            'datetime': item.get('datetime'),
            'type': 'Finnhub'
        })

    return articles


# ----------------------------
# News Scrapers by Source
# ----------------------------

def fetch_yahoo_finance(limit=10):
    url = "https://finance.yahoo.com/topic/stock-market-news"
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers)
    soup = BeautifulSoup(r.text, 'html.parser')

    articles = []
    for tag in soup.find_all('a', href=True):
        title = tag.get_text(strip=True)
        href = tag['href']

        if not title or '/news/' not in href:
            continue

        link = f"https://finance.yahoo.com{href}" if href.startswith('/') else href
        summary = extract_summary_from_url(link)
        articles.append({
            'title': title,
            'link': link,
            'source': 'Yahoo Finance',
            'summary': summary
        })

        if len(articles) >= limit:
            break

    return articles


def fetch_cnbc(limit=10):
    url = "https://www.cnbc.com/finance/"
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers)
    soup = BeautifulSoup(r.text, 'html.parser')

    articles = []
    for tag in soup.find_all('a', href=True):
        title = tag.get_text(strip=True)
        href = tag['href']

        if not title or ('/video/' in href or 'live-tv' in href):
            continue

        if '/202' in href or '/news/' in href:
            link = href if href.startswith("http") else f"https://www.cnbc.com{href}"
            summary = extract_summary_from_url(link)
            articles.append({
                'title': title,
                'link': link,
                'source': 'CNBC',
                'summary': summary
            })

            if len(articles) >= limit:
                break

    return articles


def fetch_marketwatch(limit=10):
    url = "https://www.marketwatch.com/latest-news"
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers)
    soup = BeautifulSoup(r.text, 'html.parser')

    articles = []
    for tag in soup.find_all('a', href=True):
        title = tag.get_text(strip=True)
        href = tag['href']

        if title and '/story/' in href:
            link = href if href.startswith('http') else f"https://www.marketwatch.com{href}"
            summary = extract_summary_from_url(link)
            articles.append({
                'title': title,
                'link': link,
                'source': 'MarketWatch',
                'summary': summary
            })

            if len(articles) >= limit:
                break

    return articles


def fetch_investing(limit=10):
    url = "https://www.investing.com/news/stock-market-news"
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers)
    soup = BeautifulSoup(r.text, 'html.parser')

    articles = []
    for tag in soup.find_all('a', href=True):
        title = tag.get_text(strip=True)
        href = tag['href']

        if title and "/news/" in href:
            link = href if href.startswith("http") else f"https://www.investing.com{href}"
            summary = extract_summary_from_url(link)
            articles.append({
                'title': title,
                'link': link,
                'source': 'Investing.com',
                'summary': summary
            })

            if len(articles) >= limit:
                break

    return articles


def fetch_reuters(limit=10):
    url = "https://www.reuters.com/markets/us/"
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers)
    soup = BeautifulSoup(r.text, 'html.parser')

    articles = []
    for tag in soup.find_all('a', href=True):
        title = tag.get_text(strip=True)
        href = tag['href']

        if title and "/markets/" in href:
            link = href if href.startswith("http") else f"https://www.reuters.com{href}"
            summary = extract_summary_from_url(link)
            articles.append({
                'title': title,
                'link': link,
                'source': 'Reuters',
                'summary': summary
            })

            if len(articles) >= limit:
                break

    return articles




# ----------------------------
# Relevance + Filtering
# ----------------------------

def filter_by_keywords(articles, keywords):
    return [
        a for a in articles
        if any(k.lower() in a['title'].lower() for k in keywords)
    ]

def filter_by_gpt(articles):
    relevant = []
    for a in articles:
        prompt = f"""
        You are a financial analyst. Is this article relevant to today's stock market movements?

        Title: {a['title']}
        Summary: {a.get('summary', '')}

        Relevance means it affects investors, companies, earnings, the economy, interest rates, or global trade.

        Respond with only 'Yes' or 'No'.
        """

        try:
            response = call_openai_chat(prompt)
            if response and 'yes' in response.lower():
                relevant.append(a)
        except:
            continue
        time.sleep(0.5)  # Avoid rate limiting
    return relevant

def deduplicate_articles(articles):
    seen = set()
    unique = []
    for a in articles:
        key = a['title'].lower()
        if key not in seen:
            seen.add(key)
            unique.append(a)
    return unique

def label_news_type(article, tickers):
    title = article['title'].lower()
    if any(k.lower() in title for k in tickers):
        return "Company"
    elif any(term in title for term in ['fed', 'rate', 'inflation', 'treasury']):
        return "Macro"
    elif any(term in title for term in ['tech', 'semiconductor', 'energy', 'finance', 'ai']):
        return "Sector"
    return "Other"

# ----------------------------
# Final Aggregator Function
# ----------------------------

def fetch_all_news(tickers=None, use_gpt_filter=False, limit_per_source=10):
    tickers = tickers or []
    keywords = tickers + [
        'Fed', 'rate hike', 'earnings', 'inflation', 'market', 'S&P 500',
        'merger', 'acquisition', 'lawsuit', 'regulation', 'sec', 'GDP',
        'tariff', 'china', 'policy', 'deal', 'IPO', 'layoffs'
    ]

    # Collect all articles
    all_articles = []

    try:
        all_articles += fetch_finnhub_news(category='general', limit=limit_per_source)
    except Exception as e:
        print(f"Finnhub error: {e}")

    try:
        all_articles += fetch_yahoo_finance(limit_per_source)
        all_articles += fetch_cnbc(limit_per_source)
        all_articles += fetch_marketwatch(limit_per_source)
        all_articles += fetch_investing(limit_per_source)
        all_articles += fetch_reuters(limit_per_source)
    except Exception as e:
        print(f"Web scraping error: {e}")

    articles = deduplicate_articles(all_articles)

    # Apply relevance filtering
    if use_gpt_filter:
        filtered = filter_by_gpt(articles)
    else:
        filtered = filter_by_keywords(articles, keywords)

    # Label news type
    for a in filtered:
        a['type'] = label_news_type(a, tickers)

    return filtered


