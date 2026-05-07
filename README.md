# ☕ CoffeePulse AI — Commodity Market Intelligence Platform

> **Production-grade AI-powered coffee market predictor** with institutional-level forecasting, real-time data pipelines, and a professional trading dashboard.

---

## 🚀 Overview

CoffeePulse AI is a full-stack market intelligence application that combines **real financial data**, **deep learning (LSTM)**, and **traditional econometric models** to forecast Arabica & Robusta coffee futures prices — giving you actionable BUY / SELL / HOLD signals backed by data.

It mirrors the methodology used by professional commodity platforms like **Vesper** and **TradingEconomics**, but runs entirely on your local machine.

---

## ✨ Key Features

| Feature | Details |
|---|---|
| 📈 **Live Price Data** | ICE Arabica (`KC=F`), Robusta (`RC=F`), USD Index, Crude Oil, Sugar via `yfinance` |
| 🧠 **4-Model Ensemble** | ARIMA · Fourier+Ridge · Gradient Boosting · **LSTM Neural Network** |
| 🌦️ **Weather Intelligence** | Crop stress index for 6 major growing regions (Brazil, Vietnam, Colombia, Ethiopia, Honduras, Indonesia) |
| 📰 **News Sentiment** | TextBlob NLP analysis on real-time coffee market headlines |
| 📊 **Technical Indicators** | RSI-14, MACD, Bollinger Bands, ATR, Moving Averages (7/14/30/50/200) |
| ⚖️ **Supply-Demand Fundamentals** | ICO/USDA proxy — production, consumption, stock-to-use ratio, market balance |
| 💱 **FX Multi-Currency** | USD/INR, USD/BRL, USD/VND, USD/EUR, USD/ETB pricing |
| 💾 **Time-Series Database** | SQLite with WAL mode + indexed queries — persistent, never loses data |
| 🎯 **Decision Engine** | Score-based `STRONG BUY → BUY → HOLD → SELL → STRONG SELL` signals |

---

## 🧠 AI Forecasting Engine (v3)

The engine runs a **weighted ensemble** of four models, re-trained on every request:

```
Ensemble = ARIMA(10%) + Fourier+Ridge(20%) + GBM(30%) + LSTM(40%)
```

### Model Details

| Model | Library | Role |
|---|---|---|
| **ARIMA(2,1,2)** | `statsmodels` | Short-term autocorrelation baseline |
| **Fourier + Ridge** | `sklearn` | Annual seasonality decomposition with changepoints |
| **Gradient Boosting** | `sklearn` | 50+ engineered features: lags, RSI, MACD, Bollinger, calendar |
| **LSTM (128→64 units)** | `TensorFlow/Keras` | 60-day lookback deep learning for temporal price memory |

All models are backtested via **walk-forward validation (80/20 split)** and report **MAPE** and **MAE**.

---

## 🗄️ Database Architecture

| Property | Value |
|---|---|
| Engine | **SQLite** (embedded, zero-config) |
| Mode | **WAL** (Write-Ahead Logging) — concurrent reads/writes |
| Index | `(ticker, date)` — O(log n) time-series range scans |
| Cache | 64 MB in-memory page cache |
| File | `backend/data/coffee_market.db` |

The database acts as a **persistent cache** — historical OHLCV data is stored locally so the app never loses data even if the live API is down.

---

## 📁 Project Structure

```
CoffeePulse-AI/
├── backend/
│   ├── app.py              # Flask REST API (endpoints)
│   ├── data_engine.py      # Data pipeline: prices, weather, FX, news, supply-demand
│   ├── ml_engine.py        # ML forecasting: ARIMA, GBM, LSTM, Ensemble
│   ├── data/
│   │   └── coffee_market.db  # SQLite time-series database (auto-created)
│   └── models/
│       ├── gbm_model.pkl     # Saved GBM model
│       └── lstm_model.keras  # Saved LSTM weights
├── frontend/
│   ├── index.html          # Main dashboard UI
│   ├── css/                # Stylesheets
│   └── js/                 # JavaScript chart & UI logic
├── requirements.txt        # Python dependencies
├── start.bat               # One-click launcher (Windows)
└── .env.example            # Environment variable template
```

---

## ⚡ Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/yaminikshetty/CoffeePulse.git
cd CoffeePulse
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
> ⚠️ `tensorflow==2.16.1` is included for the LSTM model (~400MB download on first install).

### 3. Configure environment (optional)
```bash
cp .env.example .env
# Edit .env to add your NewsAPI key for live headlines
```

### 4. Run the app

**Windows (easiest):**
```
double-click start.bat
```

**Manual:**
```bash
cd backend
python app.py
```

Then open your browser at **http://localhost:5000**

---

## 🔌 Data Sources

| Source | Data | Access |
|---|---|---|
| `yfinance` | Arabica `KC=F`, Robusta `RC=F`, USD Index, Crude, Sugar — OHLCV, live | Free |
| `open-meteo.com` | Historical weather for 6 growing regions | Free |
| `open.er-api.com` | Live FX rates (USD/INR, BRL, VND, EUR, ETB) | Free |
| `newsapi.org` | Coffee market headlines for NLP sentiment | Free API key |
| ICO/USDA Proxy | Supply-demand fundamentals (production, consumption, ending stocks) | Simulated |

---

## 📊 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/snapshot` | `GET` | Full market snapshot (price, technicals, FX, sentiment) |
| `/api/forecast` | `GET` | 30-day ensemble forecast with confidence intervals |
| `/api/weather` | `GET` | Crop stress data for all 6 growing regions |
| `/api/recommendation` | `GET` | BUY/SELL/HOLD signal with reasoning |

---

## 🛠️ Tech Stack

**Backend:** Python · Flask · SQLite · yfinance · TensorFlow/Keras · scikit-learn · statsmodels · TextBlob

**Frontend:** Vanilla HTML/CSS/JavaScript · Chart.js

---

## ⚠️ Disclaimer

> This application is for **educational and research purposes only**. It does not constitute financial advice. Always consult a qualified financial advisor before making investment decisions.

---

## 📄 License

MIT License — feel free to fork, modify, and build on top of this project.

---

<p align="center">Built with ☕ and 🤖 AI</p>
