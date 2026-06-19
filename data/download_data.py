"""
Bitcoin Historical Data Downloader
Source: Yahoo Finance via yfinance
Ticker: BTC-USD
"""
import yfinance as yf # type: ignore
import pandas as pd # type: ignore
import argparse
import os

def download_crypto(ticker="BTC-USD", start="2015-01-01", end=None, output="data/btc_usd_historical.csv"):
    print(f"[+] Downloading {ticker} from {start} to {end or 'today'}...")
    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    
    if df.empty:
        raise ValueError("No data downloaded. Check ticker / internet connection.")
    
    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df.rename(columns={
        "Date": "Date",
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Adj Close": "Adj_Close",
        "Volume": "Volume"
    }, inplace=True)

    os.makedirs(os.path.dirname(output), exist_ok=True)
    df.to_csv(output, index=False)
    print(f"[OK] Saved {len(df)} rows to {output}")
    print(df.tail())
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="BTC-USD")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--output", default="data/btc_usd_historical.csv")
    args = parser.parse_args()
    
    download_crypto(args.ticker, args.start, args.end, args.output)
