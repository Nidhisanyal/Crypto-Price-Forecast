"""
Cryptocurrency Price Forecasting Models
Models: Linear Regression, Random Forest, ARIMA, LSTM
Target: Bitcoin Close Price - 30 Day Forecast capable
"""
import pandas as pd
import numpy as np
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from statsmodels.tsa.arima.model import ARIMA

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

from data_preprocessing import load_data, clean_data
from features import add_technical_indicators, get_feature_columns
from evaluate import evaluate_regression, print_metrics

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def train_sklearn_models():
    df = add_technical_indicators(clean_data(load_data()))
    features = get_feature_columns()
    
    X = df[features]
    y = df["Target"]
    
    # Time series split - no shuffle
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    results = []
    
    # 1. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    pred_lr = lr.predict(X_test)
    m_lr = evaluate_regression(y_test, pred_lr)
    print_metrics("Linear Regression", m_lr)
    results.append({"Model": "Linear Regression", **m_lr})
    pickle.dump(lr, open(f"{RESULTS_DIR}/lr_model.pkl", "wb"))
    
    # 2. Random Forest
    rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    m_rf = evaluate_regression(y_test, pred_rf)
    print_metrics("Random Forest", m_rf)
    results.append({"Model": "Random Forest", **m_rf})
    pickle.dump(rf, open(f"{RESULTS_DIR}/rf_model.pkl", "wb"))
    
    # Save feature list
    with open(f"{RESULTS_DIR}/feature_columns.pkl", "wb") as f:
        pickle.dump(features, f)
    
    return results, X_test, y_test, {"LR": pred_lr, "RF": pred_rf}

def train_arima():
    df = clean_data(load_data())
    close = df["Close"]
    
    split_idx = int(len(close) * 0.8)
    train, test = close.iloc[:split_idx], close.iloc[split_idx:]
    
    print("\nTraining ARIMA(5,1,0)...")
    model = ARIMA(train, order=(5,1,0))
    fit = model.fit()
    
    # Forecast test period
    forecast = fit.forecast(steps=len(test))
    m = evaluate_regression(test.values, forecast.values)
    print_metrics("ARIMA", m)
    
    return {"Model": "ARIMA", **m}, test, forecast

def create_sequences(data, seq_len=60):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        y.append(data[i])
    return np.array(X), np.array(y)

def train_lstm(seq_len=60, epochs=25):
    df = clean_data(load_data())
    close = df[["Close"]].values
    
    scaler = MinMaxScaler()
    close_scaled = scaler.fit_transform(close)
    
    X, y = create_sequences(close_scaled, seq_len)
    
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    model = Sequential([
        LSTM(100, return_sequences=True, input_shape=(seq_len, 1)),
        Dropout(0.2),
        LSTM(100, return_sequences=False),
        Dropout(0.2),
        Dense(50, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    
    print("\nTraining LSTM...")
    model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_split=0.1, verbose=1)
    
    pred_scaled = model.predict(X_test)
    pred = scaler.inverse_transform(pred_scaled)
    y_true = scaler.inverse_transform(y_test.reshape(-1,1))
    
    m = evaluate_regression(y_true.flatten(), pred.flatten())
    print_metrics("LSTM", m)
    
    model.save(f"{RESULTS_DIR}/lstm_model.keras")
    pickle.dump(scaler, open(f"{RESULTS_DIR}/lstm_scaler.pkl", "wb"))
    
    return {"Model": "LSTM", **m}, y_true.flatten(), pred.flatten(), scaler

if __name__ == "__main__":
    # Train all
    results_sklearn, _, _, _ = train_sklearn_models()
    arima_res, _, _ = train_arima()
    lstm_res, _, _, _ = train_lstm(epochs=20)
    
    all_results = results_sklearn + [arima_res, lstm_res]
    df_results = pd.DataFrame(all_results)
    df_results.to_csv(f"{RESULTS_DIR}/metrics_comparison.csv", index=False)
    print("\n=== Final Comparison ===")
    print(df_results.to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}/metrics_comparison.csv")
