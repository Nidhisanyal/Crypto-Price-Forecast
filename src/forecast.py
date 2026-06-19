"""
30-Day Bitcoin Price Forecast using trained LSTM
"""
import pandas as pd
import numpy as np
import pickle
import argparse
import os
from tensorflow.keras.models import load_model

from data_preprocessing import load_data, clean_data

RESULTS_DIR = "results"

def forecast_lstm(days=30, seq_len=60):
    # Load model
    model = load_model(f"{RESULTS_DIR}/lstm_model.keras")
    scaler = pickle.load(open(f"{RESULTS_DIR}/lstm_scaler.pkl", "rb"))
    
    df = clean_data(load_data())
    close = df[["Close"]].values
    
    # Scale using fitted scaler
    close_scaled = scaler.transform(close)
    
    # Last seq_len days as seed
    last_seq = close_scaled[-seq_len:].reshape(1, seq_len, 1)
    
    forecasts = []
    current_seq = last_seq.copy()
    
    for _ in range(days):
        next_pred_scaled = model.predict(current_seq, verbose=0)
        forecasts.append(next_pred_scaled[0,0])
        # Roll sequence
        next_step = next_pred_scaled.reshape(1,1,1)
        current_seq = np.concatenate([current_seq[:,1:,:], next_step], axis=1)
    
    forecasts = np.array(forecasts).reshape(-1,1)
    forecasts_inv = scaler.inverse_transform(forecasts).flatten()
    
    last_date = pd.to_datetime(df["Date"].iloc[-1])
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days, freq='D')
    
    out = pd.DataFrame({
        "Date": future_dates,
        "Forecast_Close": forecasts_inv
    })
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out.to_csv(f"{RESULTS_DIR}/forecast_30day.csv", index=False)
    print(f"[OK] 30-Day forecast saved to {RESULTS_DIR}/forecast_30day.csv")
    print(out.head(10))
    return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()
    forecast_lstm(days=args.days)
