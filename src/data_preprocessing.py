import pandas as pd
import numpy as np

def load_data(path="data/btc_usd_historical.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date")
    return df

def clean_data(df):
    df = df.copy()
    # Handle missing values
    df = df.ffill().bfill()
    # Remove any duplicates
    df = df.drop_duplicates(subset=["Date"])
    return df

if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    print(df.info())
    print(df.describe())
