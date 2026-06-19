import pandas as pd
import numpy as np

def add_technical_indicators(df):
    df = df.copy()
    # Daily Return
    df["Daily_Return"] = df["Close"].pct_change() * 100
    
    # Moving Averages
    df["MA_7"] = df["Close"].rolling(7).mean()
    df["MA_30"] = df["Close"].rolling(30).mean()
    df["MA_90"] = df["Close"].rolling(90).mean()
    
    # Volatility
    df["Volatility_30"] = df["Daily_Return"].rolling(30).std()
    
    # RSI 14
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["RSI_14"] = 100 - (100 / (1 + rs))
    
    # MACD
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    
    # Lag features
    df["Close_Lag_1"] = df["Close"].shift(1)
    df["Close_Lag_7"] = df["Close"].shift(7)
    df["Volume_Lag_1"] = df["Volume"].shift(1)
    
    # Target: Next day close
    df["Target"] = df["Close"].shift(-1)
    
    df = df.dropna()
    return df

def get_feature_columns():
    return ["Open", "High", "Low", "Volume", "MA_7", "MA_30", "MA_90", 
            "Volatility_30", "RSI_14", "MACD", "Close_Lag_1", "Close_Lag_7", "Daily_Return"]

if __name__ == "__main__":
    from data_preprocessing import load_data, clean_data
    df = clean_data(load_data())
    df = add_technical_indicators(df)
    print(df.tail())
    df.to_csv("data/btc_features.csv", index=False)
