"""
Tech Challenge Fase 4 - FIAP Machine Learning Engineering
API RESTful para previsão de preços de ações com LSTM
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np
import pandas as pd
import requests
import tensorflow as tf
import joblib
import json
import time
import logging
import os
from datetime import datetime, timedelta
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from starlette.responses import Response

# ── Logger ──────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Métricas Prometheus ─────────────────────────────────────────────────────────
REQUEST_COUNT    = Counter("api_requests_total", "Total de requisições", ["endpoint", "method"])
REQUEST_LATENCY  = Histogram("api_request_duration_seconds", "Latência", ["endpoint"])
PREDICTION_COUNT = Counter("predictions_total", "Total de previsões")
MODEL_LOAD_STATUS = Gauge("model_loaded", "1 se modelo carregado")

# ── Constantes ──────────────────────────────────────────────────────────────────
MODEL_DIR  = os.getenv("MODEL_DIR", "model")
SEQ_LENGTH = 60

# ── Carregamento do Modelo ──────────────────────────────────────────────────────
model = scaler_close = scaler_volume = None
config = {}

def load_artifacts():
    global model, scaler_close, scaler_volume, config
    try:
        model         = tf.keras.models.load_model(f"{MODEL_DIR}/lstm_final.keras")
        scaler_close  = joblib.load(f"{MODEL_DIR}/scaler_close.pkl")
        scaler_volume = joblib.load(f"{MODEL_DIR}/scaler_volume.pkl")
        with open(f"{MODEL_DIR}/config.json") as f:
            config = json.load(f)
        MODEL_LOAD_STATUS.set(1)
        logger.info("✅ Modelo e scalers carregados com sucesso.")
    except Exception as e:
        MODEL_LOAD_STATUS.set(0)
        logger.warning(f"⚠️  Modelo não encontrado: {e}")

load_artifacts()

# ── Coleta de Dados (sem yfinance) ──────────────────────────────────────────────
def fetch_yahoo_direct(symbol: str, days: int = 120) -> pd.DataFrame:
    """
    Busca histórico diretamente na API v8 do Yahoo Finance via requests.
    Evita o bug de timezone do yfinance com tickers .SA brasileiros.
    """
    end_ts   = int(datetime.now().timestamp())
    start_ts = int((datetime.now() - timedelta(days=days)).timestamp())

    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={start_ts}&period2={end_ts}&interval=1d&includeAdjustedClose=true",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}?period1={start_ts}&period2={end_ts}&interval=1d&includeAdjustedClose=true",
    ]

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }

    for url in urls:
        for attempt in range(2):
            try:
                resp = requests.get(url, headers=headers, timeout=20)
                resp.raise_for_status()
                data   = resp.json()
                result = data["chart"]["result"][0]
                ts     = result["timestamp"]
                q      = result["indicators"]["quote"][0]
                adj    = result["indicators"]["adjclose"][0]["adjclose"]

                df = pd.DataFrame({
                    "Close":  adj,
                    "Volume": q["volume"],
                }, index=pd.to_datetime(ts, unit="s"))
                df = df.astype(float).dropna()
                if len(df) >= SEQ_LENGTH:
                    logger.info(f"✅ Dados obtidos para {symbol}: {len(df)} registros.")
                    return df
            except Exception as e:
                logger.warning(f"Tentativa {attempt+1} falhou ({url[:60]}...): {e}")
                time.sleep(2)

    return pd.DataFrame()

# ── FastAPI App ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="LSTM Stock Price Prediction API",
    description="Previsão de preços de fechamento de ações com LSTM — Tech Challenge Fase 4 FIAP MLET.",
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ── Schemas ─────────────────────────────────────────────────────────────────────
class PredictByTickerRequest(BaseModel):
    symbol: str = Field("PETR4.SA", description="Ticker da ação (ex: PETR4.SA, VALE3.SA)")
    days_ahead: int = Field(5, ge=1, le=30, description="Dias úteis a prever")

class PredictByDataRequest(BaseModel):
    close_prices: List[float] = Field(..., min_length=60, max_length=500,
        description="Ao menos 60 preços de fechamento em ordem cronológica")
    volumes: Optional[List[float]] = Field(None,
        description="Volumes correspondentes (opcional)")
    days_ahead: int = Field(5, ge=1, le=30)

class PredictionResult(BaseModel):
    symbol: Optional[str]
    predicted_prices: List[float]
    prediction_dates: List[str]
    days_ahead: int
    model_info: dict
    generated_at: str

# ── Helpers ─────────────────────────────────────────────────────────────────────
def _check_model():
    if model is None:
        raise HTTPException(status_code=503,
            detail="Modelo não carregado. Execute train_lstm.py primeiro.")

def _build_sequence(close_arr: np.ndarray, volume_arr: np.ndarray) -> np.ndarray:
    close_scaled  = scaler_close.transform(close_arr.reshape(-1, 1))
    volume_scaled = scaler_volume.transform(volume_arr.reshape(-1, 1))
    features = np.hstack([close_scaled, volume_scaled])
    return features[-SEQ_LENGTH:].reshape(1, SEQ_LENGTH, 2)

def _predict_multistep(seq: np.ndarray, days_ahead: int) -> List[float]:
    predictions  = []
    current_seq  = seq.copy()
    for _ in range(days_ahead):
        pred_scaled = model.predict(current_seq, verbose=0)[0, 0]
        pred_price  = float(scaler_close.inverse_transform([[pred_scaled]])[0, 0])
        predictions.append(round(pred_price, 4))
        new_step    = np.array([[[pred_scaled, current_seq[0, -1, 1]]]])
        current_seq = np.concatenate([current_seq[:, 1:, :], new_step], axis=1)
    return predictions

def _business_dates(days_ahead: int) -> List[str]:
    dates, current = [], datetime.today()
    while len(dates) < days_ahead:
        current += timedelta(days=1)
        if current.weekday() < 5:
            dates.append(current.strftime("%Y-%m-%d"))
    return dates

# ── Endpoints ───────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {"service": "LSTM Stock Price Prediction API", "version": "1.0.0",
            "status": "online", "model_loaded": model is not None, "docs": "/docs"}

@app.get("/health", tags=["Health"])
def health():
    REQUEST_COUNT.labels(endpoint="/health", method="GET").inc()
    return {"status": "healthy" if model else "degraded",
            "model_loaded": model is not None,
            "timestamp": datetime.utcnow().isoformat()}

@app.get("/metrics", tags=["Monitoring"])
def metrics():
    return Response(generate_latest(), media_type="text/plain; version=0.0.4")

@app.get("/model/info", tags=["Model"])
def model_info():
    _check_model()
    try:
        with open("results/metrics.json") as f:
            model_metrics = json.load(f)
    except FileNotFoundError:
        model_metrics = {}
    return {"config": config, "metrics": model_metrics,
            "params": model.count_params()}

@app.post("/predict/ticker", response_model=PredictionResult, tags=["Prediction"])
def predict_by_ticker(req: PredictByTickerRequest):
    """
    Busca os últimos 120 dias do ticker via API do Yahoo Finance
    e retorna previsões para os próximos N dias úteis.
    """
    _check_model()
    REQUEST_COUNT.labels(endpoint="/predict/ticker", method="POST").inc()
    t0 = time.time()

    df = fetch_yahoo_direct(req.symbol, days=120)

    if len(df) < SEQ_LENGTH:
        raise HTTPException(status_code=422,
            detail=(
                f"Dados insuficientes para {req.symbol}. "
                f"Obtidos {len(df)} registros, necessário {SEQ_LENGTH}. "
                "Verifique se o ticker está correto (ex: PETR4.SA, VALE3.SA, ITUB4.SA)."
            ))

    close_arr  = df["Close"].values.astype(float)
    volume_arr = df["Volume"].values.astype(float)
    seq        = _build_sequence(close_arr, volume_arr)
    preds      = _predict_multistep(seq, req.days_ahead)

    PREDICTION_COUNT.inc()
    logger.info(f"Previsão {req.symbol} {req.days_ahead}d | {time.time()-t0:.2f}s | {preds}")

    return PredictionResult(
        symbol=req.symbol,
        predicted_prices=preds,
        prediction_dates=_business_dates(req.days_ahead),
        days_ahead=req.days_ahead,
        model_info={"seq_length": SEQ_LENGTH, "last_close": round(float(close_arr[-1]), 4)},
        generated_at=datetime.utcnow().isoformat(),
    )

@app.post("/predict/data", response_model=PredictionResult, tags=["Prediction"])
def predict_by_data(req: PredictByDataRequest):
    """
    Recebe preços históricos diretamente e retorna previsões.
    """
    _check_model()
    REQUEST_COUNT.labels(endpoint="/predict/data", method="POST").inc()
    t0 = time.time()

    close_arr  = np.array(req.close_prices, dtype=float)
    volume_arr = (np.array(req.volumes, dtype=float) if req.volumes
                  else np.full(len(close_arr), close_arr.mean()))

    if len(req.volumes or []) > 0 and len(volume_arr) != len(close_arr):
        raise HTTPException(status_code=422,
            detail="close_prices e volumes devem ter o mesmo tamanho.")

    seq   = _build_sequence(close_arr, volume_arr)
    preds = _predict_multistep(seq, req.days_ahead)

    PREDICTION_COUNT.inc()
    logger.info(f"Previsão por dados brutos {req.days_ahead}d | {time.time()-t0:.2f}s")

    return PredictionResult(
        symbol=None,
        predicted_prices=preds,
        prediction_dates=_business_dates(req.days_ahead),
        days_ahead=req.days_ahead,
        model_info={"seq_length": SEQ_LENGTH, "last_close": round(float(close_arr[-1]), 4)},
        generated_at=datetime.utcnow().isoformat(),
    )

@app.post("/model/reload", tags=["Model"])
def reload_model():
    load_artifacts()
    return {"status": "reloaded", "model_loaded": model is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)