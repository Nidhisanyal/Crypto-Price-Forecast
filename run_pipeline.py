"""
Run full Crypto Price Forecast pipeline
"""
import subprocess, sys
print("1/3 Downloading BTC data from Yahoo Finance...")
subprocess.run([sys.executable, "data/download_data.py"], check=True)
print("\n2/3 Training models: LR, RF, ARIMA, LSTM...")
subprocess.run([sys.executable, "src/models.py"], check=True)
print("\n3/3 Generating 30-Day Forecast...")
subprocess.run([sys.executable, "src/forecast.py", "--days", "30"], check=True)
print("\n✓ Pipeline complete. Launch dashboard with: streamlit run app/streamlit_app.py")
