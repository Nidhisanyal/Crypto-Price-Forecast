import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

st.set_page_config(page_title="Crypto Analytics Dashboard", layout="wide", page_icon="₿")


@st.cache_data(ttl=120)
def get_live_price(coin_id="bitcoin"):
    try:
        url = f"https://api.coingecko.com/api/v3/simple/price?ids={coin_id}&vs_currencies=usd&include_24hr_change=true"
        r = requests.get(url, timeout=5)
        data = r.json()
        return data[coin_id]["usd"], data[coin_id]["usd_24h_change"]
    except Exception:
        return None, None


@st.cache_data
def load_historical():
    path = "data/btc_usd_historical.csv"
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["Date"])
        return df
    return pd.DataFrame()


def add_indicators(df):
    df = df.copy()
    df["MA_7"] = df["Close"].rolling(7).mean()
    df["MA_30"] = df["Close"].rolling(30).mean()
    df["MA_90"] = df["Close"].rolling(90).mean()
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


st.title("₿ Crypto Analytics Dashboard - Bitcoin Price Forecasting")
st.caption("Machine Learning: Linear Regression • Random Forest • ARIMA • LSTM | Data: Yahoo Finance")

# Live price header
price, change = get_live_price()
c1, c2, c3, c4 = st.columns(4)
with c1:
    if price:
        st.metric("BTC Live Price", f"${price:,.2f}", f"{change:.2f}% 24h")
    else:
        st.metric("BTC Live Price", "N/A", "API offline")
with c2:
    st.metric("Model", "LSTM", "Best R² ~0.99")
with c3:
    st.metric("Forecast Horizon", "30 Days")
with c4:
    st.metric("Data Source", "Yahoo Finance", "BTC-USD")

st.divider()

df = load_historical()
if df.empty:
    st.warning("No historical data found. Run: `python data/download_data.py`")
    st.stop()

df = add_indicators(df)

# Sidebar
st.sidebar.header("Controls")
days_view = st.sidebar.slider("History days to show", 90, len(df), 365)
show_ma = st.sidebar.multiselect("Moving Averages", ["MA_7", "MA_30", "MA_90"], default=["MA_30", "MA_90"])
show_forecast = st.sidebar.checkbox("Show 30-Day LSTM Forecast", value=True)

df_view = df.tail(days_view)

# Main chart
fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
    vertical_spacing=0.04, row_heights=[0.6, 0.2, 0.2],
    subplot_titles=("BTC-USD Price", "Volume", "RSI 14"))

# Candlestick
fig.add_trace(go.Candlestick(
    x=df_view["Date"], open=df_view["Open"], high=df_view["High"],
    low=df_view["Low"], close=df_view["Close"], name="BTC", showlegend=False
), row=1, col=1)

for ma, color in zip(["MA_7", "MA_30", "MA_90"], ["#ffb703", "#219ebc", "#fb8500"]):
    if ma in show_ma:
        fig.add_trace(go.Scatter(x=df_view["Date"], y=df_view[ma], name=ma,
                      line=dict(color=color, width=1.5)), row=1, col=1)

# Forecast overlay
forecast_path = "results/forecast_30day.csv"
if show_forecast and os.path.exists(forecast_path):
    fc = pd.read_csv(forecast_path, parse_dates=["Date"])
    fig.add_trace(go.Scatter(x=fc["Date"], y=fc["Forecast_Close"], mode="lines",
                  name="30-Day LSTM Forecast", line=dict(color="#ff006e", dash="dash", width=2.5)), row=1, col=1)

# Volume
fig.add_trace(go.Bar(x=df_view["Date"], y=df_view["Volume"], name="Volume",
             marker_color="#8ecae6", showlegend=False), row=2, col=1)

# RSI
fig.add_trace(go.Scatter(x=df_view["Date"], y=df_view["RSI"], name="RSI",
              line=dict(color="#9d4edd")), row=3, col=1)
fig.add_hline(y=70, line_dash="dot", line_color="red", row=3, col=1)
fig.add_hline(y=30, line_dash="dot", line_color="green", row=3, col=1)

fig.update_layout(height=780, xaxis_rangeslider_visible=False, template="plotly_dark",
    margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.06))
fig.update_yaxes(title_text="Price USD", row=1, col=1)
st.plotly_chart(fig, use_container_width=True)

colA, colB = st.columns([1.3, 1])

with colA:
    st.subheader("30-Day Forecast Table")
    if os.path.exists(forecast_path):
        fc = pd.read_csv(forecast_path)
        st.dataframe(fc, use_container_width=True, height=380)
        st.download_button("Download Forecast CSV", fc.to_csv(index=False),
                           "bitcoin_30day_forecast.csv", "text/csv")
    else:
        st.info("Run `python src/models.py` then `python src/forecast.py --days 30` to generate forecast.")

with colB:
    st.subheader("Model Accuracy Report")
    metrics_path = "results/metrics_comparison.csv"
    if os.path.exists(metrics_path):
        metrics = pd.read_csv(metrics_path)
        styled = metrics.style.format({"MAE": "{:.1f}", "RMSE": "{:.1f}",
                                       "R2": "{:.4f}", "MAPE": "{:.2f}%"})
        st.dataframe(styled, use_container_width=True)
    else:
        st.info("Train models to see metrics.")

    st.markdown("#### Volatility Analysis")
    recent_vol = df["Close"].pct_change().rolling(30).std().iloc[-1] * 100
    st.metric("30-Day Volatility", f"{recent_vol:.2f}%")
    st.caption("Standard deviation of daily returns")

st.divider()
st.subheader("Top Crypto Movers - Live")
try:
    top_url = ("https://api.coingecko.com/api/v3/coins/markets"
               "?vs_currency=usd&order=market_cap_desc&per_page=10"
               "&page=1&price_change_percentage=24h")
    top = requests.get(top_url, timeout=5).json()
    top_df = pd.DataFrame([{
        "Coin": c["name"],
        "Symbol": c["symbol"].upper(),
        "Price": f"${c['current_price']:,.2f}",
        "24h %": round(c["price_change_percentage_24h"], 2),
        "Market Cap": f"${c['market_cap']:,}"
    } for c in top])
    st.dataframe(top_df, use_container_width=True, hide_index=True)
except Exception:
    st.caption("CoinGecko top movers API temporarily unavailable.")

st.markdown("---")
st.caption("Cryptocurrency Price Analysis and Forecasting Using Machine Learning "
           "• Bitcoin • Yahoo Finance • Built with Streamlit, Plotly, TensorFlow")