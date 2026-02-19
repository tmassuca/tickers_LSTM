"""
Tech Challenge Fase 4 - FIAP Machine Learning Engineering
LSTM para Predição de Preços de Ações (PETR4.SA - Petrobras)
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import requests
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import joblib
import json
import warnings
warnings.filterwarnings("ignore")

# ── Configurações ──────────────────────────────────────────────────────────────
SYMBOL       = "PETR4.SA"
START_DATE   = "2018-01-01"
END_DATE     = "2024-12-31"
SEQ_LENGTH   = 60
TRAIN_RATIO  = 0.80
BATCH_SIZE   = 32
EPOCHS       = 100
UNITS        = 128
DROPOUT      = 0.20
MODEL_DIR    = "model"
RESULTS_DIR  = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── 1. Coleta de Dados ─────────────────────────────────────────────────────────
print(f"[1/6] Coletando dados de {SYMBOL}...")

def fetch_yahoo_direct(symbol: str, start: str, end: str) -> pd.DataFrame:
    """
    Baixa dados históricos diretamente da API v8 do Yahoo Finance via requests.
    Mais robusto que o yfinance para tickers brasileiros (.SA).
    """
    start_ts = int(pd.Timestamp(start).timestamp())
    end_ts   = int(pd.Timestamp(end).timestamp())

    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={start_ts}&period2={end_ts}&interval=1d&includeAdjustedClose=true"
    )

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
        "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8",
    }

    for attempt in range(3):
        try:
            print(f"      Tentativa {attempt+1}/3 — URL: {url[:80]}...")
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            data = resp.json()

            result = data["chart"]["result"][0]
            timestamps = result["timestamp"]
            ohlcv      = result["indicators"]["quote"][0]
            adjclose   = result["indicators"]["adjclose"][0]["adjclose"]

            df = pd.DataFrame({
                "Open":   ohlcv["open"],
                "High":   ohlcv["high"],
                "Low":    ohlcv["low"],
                "Close":  adjclose,          # preço ajustado
                "Volume": ohlcv["volume"],
            }, index=pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("America/Sao_Paulo").normalize())

            df.index.name = "Date"
            df = df.astype(float)
            df.dropna(inplace=True)
            print(f"      ✅ Download OK: {len(df)} registros.")
            return df

        except Exception as e:
            print(f"      ⚠️  Tentativa {attempt+1} falhou: {e}")
            if attempt < 2:
                time.sleep(3)

    return pd.DataFrame()


def fetch_yahoo_v7(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Fallback usando endpoint v7 (às vezes funciona quando v8 falha)."""
    start_ts = int(pd.Timestamp(start).timestamp())
    end_ts   = int(pd.Timestamp(end).timestamp())
    url = (
        f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={start_ts}&period2={end_ts}&interval=1d"
    )
    headers = {"User-Agent": "curl/7.68.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        data   = resp.json()
        result = data["chart"]["result"][0]
        ts     = result["timestamp"]
        q      = result["indicators"]["quote"][0]
        adj    = result["indicators"]["adjclose"][0]["adjclose"]
        df = pd.DataFrame({
            "Open": q["open"], "High": q["high"],
            "Low":  q["low"],  "Close": adj,
            "Volume": q["volume"],
        }, index=pd.to_datetime(ts, unit="s"))
        df.index.name = "Date"
        df = df.astype(float).dropna()
        if len(df) > 100:
            print(f"      ✅ Fallback v7 OK: {len(df)} registros.")
            return df
    except Exception as e:
        print(f"      ⚠️  Fallback v7 falhou: {e}")
    return pd.DataFrame()


def fetch_yfinance(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Último recurso: yfinance com sessão customizada."""
    try:
        import yfinance as yf
        session = requests.Session()
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (compatible; yfinance/0.2)",
        })
        ticker = yf.Ticker(symbol, session=session)
        df = ticker.history(start=start, end=end, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.astype(float).dropna()
        if len(df) > 100:
            print(f"      ✅ yfinance com sessão customizada OK: {len(df)} registros.")
            return df
    except Exception as e:
        print(f"      ⚠️  yfinance falhou: {e}")
    return pd.DataFrame()


# Tenta as estratégias em sequência
df = fetch_yahoo_direct(SYMBOL, START_DATE, END_DATE)
if len(df) < 200:
    print("      Tentando endpoint v7...")
    df = fetch_yahoo_v7(SYMBOL, START_DATE, END_DATE)
if len(df) < 200:
    print("      Tentando yfinance com sessão customizada...")
    df = fetch_yfinance(SYMBOL, START_DATE, END_DATE)

if len(df) < 200:
    raise RuntimeError(
        f"\n❌ Não foi possível baixar dados suficientes para '{SYMBOL}'.\n"
        "   Verifique sua conexão com a internet.\n"
        "   Se o problema persistir, troque SYMBOL por: VALE3.SA, BBDC4.SA, ITUB4.SA"
    )

print(f"\n      Total de registros válidos: {len(df)}")
print(df[["Open", "High", "Low", "Close", "Volume"]].tail())
df.to_csv(f"{RESULTS_DIR}/raw_data.csv")

# ── 2. Pré-processamento ───────────────────────────────────────────────────────
print("\n[2/6] Pré-processando dados...")

feature_cols = ["Close", "Volume"]
data = df[feature_cols].copy().astype(float).dropna()
print(f"      Registros para modelagem: {len(data)}")

scaler_close  = MinMaxScaler(feature_range=(0, 1))
scaler_volume = MinMaxScaler(feature_range=(0, 1))

data["Close_scaled"]  = scaler_close.fit_transform(data[["Close"]])
data["Volume_scaled"] = scaler_volume.fit_transform(data[["Volume"]])

scaled_features = data[["Close_scaled", "Volume_scaled"]].values

joblib.dump(scaler_close,  f"{MODEL_DIR}/scaler_close.pkl")
joblib.dump(scaler_volume, f"{MODEL_DIR}/scaler_volume.pkl")
print("      Scalers salvos.")

def create_sequences(data_array, seq_len):
    X, y = [], []
    for i in range(seq_len, len(data_array)):
        X.append(data_array[i - seq_len:i])
        y.append(data_array[i, 0])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_features, SEQ_LENGTH)
print(f"      Sequences — X: {X.shape}, y: {y.shape}")

split_train = int(len(X) * TRAIN_RATIO)
split_val   = int(len(X) * (TRAIN_RATIO + 0.10))

X_train, y_train = X[:split_train],           y[:split_train]
X_val,   y_val   = X[split_train:split_val],  y[split_train:split_val]
X_test,  y_test  = X[split_val:],             y[split_val:]

print(f"      Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ── 3. Construção do Modelo LSTM ───────────────────────────────────────────────
print("\n[3/6] Construindo modelo LSTM...")

model = Sequential([
    Input(shape=(SEQ_LENGTH, X.shape[2])),
    LSTM(UNITS, return_sequences=True),
    Dropout(DROPOUT),
    LSTM(UNITS // 2, return_sequences=False),
    Dropout(DROPOUT),
    Dense(32, activation="relu"),
    Dense(1)
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss="mean_squared_error", metrics=["mae"])
model.summary()

# ── 4. Treinamento ─────────────────────────────────────────────────────────────
print("\n[4/6] Treinando modelo...")

callbacks = [
    EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6, verbose=1),
    ModelCheckpoint(f"{MODEL_DIR}/lstm_best.keras", monitor="val_loss",
                    save_best_only=True, verbose=0),
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)

plt.figure(figsize=(10, 4))
plt.plot(history.history["loss"],     label="Loss Treino")
plt.plot(history.history["val_loss"], label="Loss Validação")
plt.title("Evolução do Loss durante o Treinamento")
plt.xlabel("Época"); plt.ylabel("MSE"); plt.legend()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/training_history.png", dpi=150)
plt.close()
print("      Gráfico de histórico salvo.")

# ── 5. Avaliação ───────────────────────────────────────────────────────────────
print("\n[5/6] Avaliando modelo no conjunto de teste...")

y_pred_scaled = model.predict(X_test, verbose=0)
y_test_real   = scaler_close.inverse_transform(y_test.reshape(-1, 1)).flatten()
y_pred_real   = scaler_close.inverse_transform(y_pred_scaled).flatten()

mae  = mean_absolute_error(y_test_real, y_pred_real)
rmse = np.sqrt(mean_squared_error(y_test_real, y_pred_real))
mape = np.mean(np.abs((y_test_real - y_pred_real) / y_test_real)) * 100

metrics_out = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE": round(mape, 4)}
print(f"      MAE  = {mae:.4f}")
print(f"      RMSE = {rmse:.4f}")
print(f"      MAPE = {mape:.4f}%")

with open(f"{RESULTS_DIR}/metrics.json", "w") as f:
    json.dump(metrics_out, f, indent=2)

test_dates = data.index[SEQ_LENGTH + split_val:]
plt.figure(figsize=(14, 5))
plt.plot(test_dates, y_test_real, label="Real",     color="steelblue")
plt.plot(test_dates, y_pred_real, label="Previsto", color="tomato", linestyle="--")
plt.title(f"Previsão LSTM — {SYMBOL}  |  MAPE: {mape:.2f}%")
plt.xlabel("Data"); plt.ylabel("Preço de Fechamento (BRL)"); plt.legend()
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.gcf().autofmt_xdate()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/prediction_vs_real.png", dpi=150)
plt.close()
print("      Gráfico de previsão salvo.")

# ── 6. Exportar Modelo ─────────────────────────────────────────────────────────
print("\n[6/6] Salvando modelo final...")
model.save(f"{MODEL_DIR}/lstm_final.keras")

config = {
    "symbol": SYMBOL, "start_date": START_DATE, "end_date": END_DATE,
    "seq_length": SEQ_LENGTH, "units": UNITS, "dropout": DROPOUT,
    "feature_cols": feature_cols,
}
with open(f"{MODEL_DIR}/config.json", "w") as f:
    json.dump(config, f, indent=2)

print("\n✅ Pipeline concluída com sucesso!")
print(f"   Modelo   → {MODEL_DIR}/lstm_final.keras")
print(f"   Métricas → {RESULTS_DIR}/metrics.json")
print(f"   Gráficos → {RESULTS_DIR}/")