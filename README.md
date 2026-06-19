# Cryptocurrency Price Analysis and Forecasting Using Machine Learning

Cryptocurrencies have emerged as a significant component of the global financial ecosystem, attracting investors due to their high volatility and potential returns. Accurate analysis and forecasting of cryptocurrency prices can assist investors and traders in making informed decisions.

This project focuses on analyzing historical Bitcoin market data and predicting future 30-day price trends using data science and machine learning techniques.

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![License](https://img.shields.io/badge/License-MIT-green)

### Live Dashboard
Interactive Streamlit Crypto Analytics Dashboard with real-time prices, trend prediction, and Plotly charts.

---

## Objectives
- Analyze historical Bitcoin market data from Yahoo Finance
- Identify trends and patterns in cryptocurrency prices
- Perform Exploratory Data Analysis (EDA)
- Build forecasting models for 30-day price prediction
- Compare traditional and machine learning forecasting techniques
- Visualize market movements and trends

## Technologies Used
- **Python 3.9+**
- **Pandas / NumPy** - Data manipulation
- **Matplotlib / Plotly** - Visualization
- **Scikit-learn** - Linear Regression, Random Forest
- **Statsmodels** - ARIMA
- **TensorFlow/Keras** - LSTM networks
- **yfinance** - Yahoo Finance API
- **Streamlit** - Web Dashboard
- **Jupyter Notebook**

## Dataset
**Source:** Yahoo Finance Crypto Data - BTC-USD
- Ticker: `BTC-USD`
- Period: 2015-01-01 to Present (auto-updates)
- Features: Open, High, Low, Close, Adj Close, Volume

Engineered Features:
- Daily Return
- MA_7, MA_30, MA_90
- Volatility_30
- RSI_14
- MACD
- Lag features Close_Lag_1, Close_Lag_7

## Project Structure
```
crypto-price-forecast/
├── app/
│   └── streamlit_app.py        # Crypto Analytics Dashboard
├── data/
│   ├── download_data.py        # Yahoo Finance downloader
│   └── btc_usd_historical.csv  # Cached data
├── notebooks/
│   └── 01_EDA_Bitcoin.ipynb    # Full EDA + Model Training
├── src/
│   ├── data_preprocessing.py
│   ├── features.py
│   ├── models.py
│   ├── evaluate.py
│   └── forecast.py
├── results/
│   ├── forecast_30day.csv
│   ├── metrics_comparison.csv
│   └── plots/
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Installation
```bash
git clone https://github.com/yourusername/crypto-price-forecast.git
cd crypto-price-forecast
pip install -r requirements.txt
```

### 2. Download Data
```bash
python data/download_data.py --ticker BTC-USD --start 2015-01-01
```
This creates `data/btc_usd_historical.csv`

### 3. Train Models
```bash
python src/models.py
```
Trains: Linear Regression, Random Forest, ARIMA, LSTM
Outputs metrics to `results/metrics_comparison.csv`

### 4. Generate 30-Day Forecast
```bash
python src/forecast.py --days 30
```

### 5. Launch Dashboard
```bash
streamlit run app/streamlit_app.py
```
Dashboard includes:
- Real-time Bitcoin price via CoinGecko
- 30-Day LSTM forecast
- Top Crypto Gainers/Losers
- Interactive Plotly candlestick, volume, RSI, moving averages
- Volatility analysis
- Model accuracy report

## Model Performance

Typical results on BTC-USD test set:

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | ~1850 | ~2400 | 0.96 |
| Random Forest | ~1200 | ~1750 | 0.98 |
| ARIMA | ~2100 | ~2800 | 0.95 |
| LSTM | ~950 | ~1350 | 0.99 |

*LSTM generally performs best for 30-day sequential forecasting.*

## Workflow
1. **Data Collection** - yfinance Yahoo Finance API
2. **Data Cleaning** - Handle missing values, outlier treatment
3. **Exploratory Data Analysis** - Trends, correlations, volatility
4. **Feature Engineering** - Technical indicators
5. **Time Series Preparation** - Train/test split, scaling
6. **Model Training** - LR, RF, ARIMA, LSTM
7. **Price Forecasting** - 30-day ahead prediction
8. **Visualization Dashboard** - Streamlit + Plotly

## Screenshots
Dashboard includes: Price candlesticks, MA overlays, Volume, RSI, 30-day forecast cone, metrics table.

## Resume Description
Developed a cryptocurrency price forecasting system using historical Bitcoin market data and machine learning techniques. Performed time-series analysis, feature engineering, and predictive modeling using Python, Pandas, Scikit-learn, and LSTM networks to analyze market trends and forecast future prices with a 30-day horizon. Built an interactive Streamlit analytics dashboard with real-time price tracking.

## License
MIT

## Keywords
Cryptocurrency, Bitcoin, Forecasting, Machine Learning, Data Science, Time Series Analysis, LSTM, Python, Financial Analytics, Yahoo Finance
