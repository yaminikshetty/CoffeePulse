"""
Flask API Backend v2 – Coffee Market Intelligence System
─────────────────────────────────────────────────────────
New endpoints:
  GET /api/supply_demand    – ICO/USDA supply-demand fundamentals
  GET /api/related          – USD Index, Crude Oil, Sugar prices
  GET /api/robusta          – Robusta price history
  GET /api/model_metrics    – Backtest MAPE/MAE per model
  GET /api/regions          – Region metadata (varieties, market share)
"""
import os, json, logging, threading, time
from datetime import datetime, timedelta
from flask import Flask, jsonify, request
from flask_cors import CORS
from apscheduler.schedulers.background import BackgroundScheduler

from data_engine import (
    fetch_coffee_prices, fetch_robusta_prices, fetch_all_weather,
    fetch_exchange_rates, fetch_news_sentiment, fetch_trade_data,
    fetch_supply_demand, fetch_related_commodities,
    get_market_snapshot, REGIONS,
)
from ml_engine import ensemble_forecast, generate_recommendation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app, resources={r"/api/*": {"origins": "*"}})

NEWS_API_KEY = os.getenv("NEWS_API_KEY")

# ── In-memory Cache ────────────────────────────────────────────────────────────
_cache: dict = {
    "snapshot": None, "prices_df": None, "robusta_df": None,
    "forecast": None, "weather": None, "recommendation": None,
    "supply_demand": None, "related": None, "last_updated": None,
}
_cache_lock = threading.Lock()


def _build_cache():
    logger.info("Building data cache…")
    try:
        prices_df   = fetch_coffee_prices("2y")
        robusta_df  = fetch_robusta_prices("2y")
        snapshot    = get_market_snapshot(NEWS_API_KEY)
        forecast    = ensemble_forecast(prices_df, horizon=30)
        weather     = fetch_all_weather()
        rec         = generate_recommendation(snapshot, forecast)
        supply_dem  = fetch_supply_demand()
        related     = fetch_related_commodities()

        with _cache_lock:
            _cache.update({
                "snapshot": snapshot, "prices_df": prices_df,
                "robusta_df": robusta_df, "forecast": forecast,
                "weather": weather, "recommendation": rec,
                "supply_demand": supply_dem, "related": related,
                "last_updated": datetime.utcnow().isoformat(),
            })
        logger.info("Cache refreshed successfully.")
    except Exception as e:
        logger.error(f"Cache build failed: {e}", exc_info=True)


def _get_cache():
    with _cache_lock:
        return dict(_cache)


scheduler = BackgroundScheduler(daemon=True)
scheduler.add_job(_build_cache, "interval", minutes=15, id="cache_refresh")
scheduler.start()
threading.Thread(target=_build_cache, daemon=True).start()


def _wait_for_cache(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        c = _get_cache()
        if c.get("snapshot") is not None:
            return c
        time.sleep(0.5)
    return _get_cache()


def _prices_to_list(df, limit=365):
    if df is None or df.empty:
        return []
    return [
        {
            "date":   str(idx.date()),
            "open":   round(float(row.get("open",  row.get("close", 0))), 4),
            "high":   round(float(row.get("high",  row.get("close", 0))), 4),
            "low":    round(float(row.get("low",   row.get("close", 0))), 4),
            "close":  round(float(row.get("close", 0)), 4),
            "volume": int(row.get("volume", 0)),
            "price":  round(float(row.get("price_usd_per_lb", 0)), 4),
        }
        for idx, row in df.tail(limit).iterrows()
    ]


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/api/health")
def health():
    c = _get_cache()
    return jsonify({
        "status": "ok",
        "cache_populated": c.get("snapshot") is not None,
        "last_updated": c.get("last_updated"),
        "server_time": datetime.utcnow().isoformat(),
        "database": "SQLite (coffee_market.db)",
        "models": ["ARIMA(2,1,2)", "FourierRidge", "GradientBoosting"],
    })


@app.route("/api/snapshot")
def snapshot():
    c = _wait_for_cache()
    snap = c.get("snapshot")
    if snap is None:
        return jsonify({"error": "Data not yet loaded."}), 503
    return jsonify(snap)


@app.route("/api/prices")
def prices():
    c = _wait_for_cache()
    df = c.get("prices_df")
    if df is None:
        return jsonify({"error": "Price data not available."}), 503
    period   = request.args.get("period", "1y")
    days_map = {"1w":7,"1m":30,"3m":90,"6m":182,"1y":365,"2y":730}
    days     = days_map.get(period, 365)
    data     = _prices_to_list(df.tail(days))
    return jsonify({
        "period": period, "count": len(data), "data": data,
        "last_updated": c.get("last_updated"),
        "source": "yfinance KC=F (Arabica Futures) + SQLite cache",
    })


@app.route("/api/robusta")
def robusta():
    c = _wait_for_cache()
    df = c.get("robusta_df")
    if df is None or df.empty:
        return jsonify({"error": "Robusta data not available."}), 503
    period   = request.args.get("period", "1y")
    days_map = {"1m":30,"3m":90,"6m":182,"1y":365,"2y":730}
    days     = days_map.get(period, 365)
    data     = _prices_to_list(df.tail(days))
    return jsonify({
        "period": period, "count": len(data), "data": data,
        "ticker": "RC=F", "unit": "USD/lb (converted from USD/tonne)",
    })


@app.route("/api/forecast")
def forecast():
    c = _wait_for_cache()
    fc = c.get("forecast")
    if fc is None:
        return jsonify({"error": "Forecast not ready."}), 503
    return jsonify(fc)


@app.route("/api/model_metrics")
def model_metrics():
    c = _wait_for_cache()
    fc = c.get("forecast")
    if fc is None:
        return jsonify({"error": "Forecast not ready."}), 503
    return jsonify({
        "metrics": fc.get("model_metrics", {}),
        "comparison": {
            "vesper":           "AI/ML (proprietary, 4000+ series)",
            "tradingeconomics": "Global macro model + analyst consensus",
            "coffeepulse":      "Ensemble: ARIMA + FourierRidge + GradientBoosting",
        },
        "database": "SQLite with yfinance KC=F price cache",
        "last_updated": c.get("last_updated"),
    })


@app.route("/api/weather")
def weather():
    c = _wait_for_cache()
    w = c.get("weather")
    if w is None:
        return jsonify({"error": "Weather not available."}), 503
    return jsonify(w)


@app.route("/api/sentiment")
def sentiment():
    c = _wait_for_cache()
    snap = c.get("snapshot")
    if snap is None:
        return jsonify({"error": "Sentiment not available."}), 503
    return jsonify(snap.get("sentiment", {}))


@app.route("/api/recommendation")
def recommendation():
    c = _wait_for_cache()
    rec = c.get("recommendation")
    if rec is None:
        return jsonify({"error": "Recommendation not ready."}), 503
    return jsonify(rec)


@app.route("/api/supply_demand")
def supply_demand():
    c = _wait_for_cache()
    sd = c.get("supply_demand") or fetch_supply_demand()
    return jsonify(sd)


@app.route("/api/related")
def related_markets():
    c = _wait_for_cache()
    rel = c.get("related") or fetch_related_commodities()
    return jsonify(rel)


@app.route("/api/regions")
def regions():
    return jsonify({k: {**v} for k, v in REGIONS.items()})


@app.route("/api/indicators")
def indicators():
    c = _wait_for_cache()
    df = c.get("prices_df")
    if df is None:
        return jsonify([])

    p  = df["price_usd_per_lb"]
    ind = df[["price_usd_per_lb"]].copy()
    for w in [7, 14, 30, 50, 200]:
        ind[f"ma{w}"] = p.rolling(w).mean()
    ind["bb_mid"]   = p.rolling(20).mean()
    ind["bb_upper"] = ind["bb_mid"] + 2 * p.rolling(20).std()
    ind["bb_lower"] = ind["bb_mid"] - 2 * p.rolling(20).std()

    delta = p.diff()
    gain  = delta.where(delta > 0, 0).rolling(14).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
    ind["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, 1e-9)))

    ema12 = p.ewm(span=12, adjust=False).mean()
    ema26 = p.ewm(span=26, adjust=False).mean()
    ind["macd"]        = ema12 - ema26
    ind["macd_signal"] = ind["macd"].ewm(span=9, adjust=False).mean()
    ind["macd_hist"]   = ind["macd"] - ind["macd_signal"]

    ind = ind.tail(365).dropna()
    result = [
        {
            "date": str(idx.date()),
            "price": round(float(r.price_usd_per_lb), 4),
            "ma7":   round(float(r.ma7),   4),
            "ma14":  round(float(r.ma14),  4) if hasattr(r, "ma14") else None,
            "ma30":  round(float(r.ma30),  4),
            "ma50":  round(float(r.ma50),  4) if hasattr(r, "ma50") else None,
            "ma200": round(float(r.ma200), 4) if hasattr(r, "ma200") else None,
            "bb_upper": round(float(r.bb_upper), 4),
            "bb_lower": round(float(r.bb_lower), 4),
            "bb_mid":   round(float(r.bb_mid),   4),
            "rsi":      round(float(r.rsi), 2),
            "macd":     round(float(r.macd), 4),
            "macd_signal": round(float(r.macd_signal), 4),
            "macd_hist":   round(float(r.macd_hist),   4),
        }
        for idx, r in ind.iterrows()
    ]
    return jsonify(result)


@app.route("/api/refresh", methods=["POST"])
def refresh():
    threading.Thread(target=_build_cache, daemon=True).start()
    return jsonify({"status": "refresh_triggered", "timestamp": datetime.utcnow().isoformat()})


if __name__ == "__main__":
    port  = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    logger.info(f"CoffeePulse AI v2 – port {port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
