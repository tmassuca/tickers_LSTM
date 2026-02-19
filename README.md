# Tech Challenge Fase 4 – FIAP Machine Learning Engineering
## LSTM para Predição de Preços de Ações (PETR4.SA)

---

## 📋 Descrição

Projeto de previsão de preços de fechamento da **Petrobras (PETR4.SA)** utilizando redes neurais **LSTM** (Long Short-Term Memory), com deploy em API RESTful (FastAPI) e monitoramento via Prometheus + Grafana.

---

## 🗂️ Estrutura do Projeto

```
tc_fase4/
├── src/
│   └── train_lstm.py          # Pipeline completa: coleta → treino → avaliação → export
├── api/
│   └── api.py                 # API FastAPI com endpoints de previsão e monitoramento
├── model/                     # Artefatos gerados após treino (gitignore exceto config.json)
│   ├── lstm_final.keras
│   ├── lstm_best.keras
│   ├── scaler_close.pkl
│   ├── scaler_volume.pkl
│   └── config.json
├── results/                   # Métricas e gráficos gerados
│   ├── metrics.json
│   ├── training_history.png
│   └── prediction_vs_real.png
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── prometheus.yml
├── requirements.txt
└── README.md
```

---

## ⚙️ Instalação e Uso Local

### 1. Clonar o repositório
```bash
git clone https://github.com/<seu-usuario>/tc-fase4-lstm.git
cd tc-fase4-lstm
```

### 2. Criar ambiente virtual e instalar dependências
```bash
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 3. Treinar o modelo
```bash
python src/train_lstm.py
```
> Isso irá coletar dados do PETR4.SA via yfinance, treinar o LSTM e salvar os artefatos em `model/`.

### 4. Iniciar a API
```bash
uvicorn api.api:app --host 0.0.0.0 --port 8000 --reload
```
Acesse: http://localhost:8000/docs

---

## 🐳 Deploy com Docker

### Build e subida
```bash
cd docker
docker-compose up --build -d
```

Serviços disponíveis:
| Serviço    | URL                        |
|------------|----------------------------|
| API        | http://localhost:8000      |
| Swagger UI | http://localhost:8000/docs |
| Prometheus | http://localhost:9090      |
| Grafana    | http://localhost:3000      |

> Grafana: usuário `admin`, senha `admin123`

---

## 🔌 Endpoints da API

| Método | Rota             | Descrição                                          |
|--------|------------------|----------------------------------------------------|
| GET    | `/`              | Status geral da API                                |
| GET    | `/health`        | Health check                                       |
| GET    | `/metrics`       | Métricas Prometheus                                |
| GET    | `/model/info`    | Configuração e métricas do modelo treinado         |
| POST   | `/predict/ticker`| Previsão via ticker (busca dados automaticamente)  |
| POST   | `/predict/data`  | Previsão via dados históricos fornecidos pelo user |
| POST   | `/model/reload`  | Recarrega o modelo em runtime                      |

### Exemplo de requisição

```bash
curl -X POST http://localhost:8000/predict/ticker \
  -H "Content-Type: application/json" \
  -d '{"symbol": "PETR4.SA", "days_ahead": 5}'
```

```json
{
  "symbol": "PETR4.SA",
  "predicted_prices": [38.12, 38.45, 38.30, 38.67, 38.90],
  "prediction_dates": ["2025-01-20", "2025-01-21", "2025-01-22", "2025-01-23", "2025-01-24"],
  "days_ahead": 5,
  "model_info": {"seq_length": 60, "last_close": 37.95},
  "generated_at": "2025-01-19T14:32:00"
}
```

---

## 🧠 Arquitetura do Modelo

```
Input (60 timesteps × 2 features: Close + Volume)
    ↓
LSTM(128 units, return_sequences=True)
    ↓
Dropout(0.20)
    ↓
LSTM(64 units)
    ↓
Dropout(0.20)
    ↓
Dense(32, relu)
    ↓
Dense(1) → Preço de Fechamento previsto
```

**Hiperparâmetros:**
- Janela temporal: 60 dias úteis
- Épocas: até 100 (EarlyStopping com patience=15)
- Batch size: 32
- Otimizador: Adam (lr=1e-3, com ReduceLROnPlateau)
- Loss: MSE

---

## 📊 Métricas de Avaliação

As métricas são calculadas no conjunto de **teste (10% final dos dados)**:

| Métrica | Significado                      |
|---------|----------------------------------|
| MAE     | Mean Absolute Error              |
| RMSE    | Root Mean Squared Error          |
| MAPE    | Mean Absolute Percentage Error   |

Resultados salvos em `results/metrics.json` após o treino.

---

## 📈 Monitoramento

A API expõe as seguintes métricas para o Prometheus:

| Métrica                          | Tipo      | Descrição                        |
|----------------------------------|-----------|----------------------------------|
| `api_requests_total`             | Counter   | Total de requisições por endpoint|
| `api_request_duration_seconds`   | Histogram | Latência por endpoint            |
| `predictions_total`              | Counter   | Total de previsões realizadas    |
| `model_loaded`                   | Gauge     | Status do carregamento do modelo |

---

## 🔧 Variáveis de Ambiente

| Variável    | Padrão  | Descrição                    |
|-------------|---------|------------------------------|
| `MODEL_DIR` | `model` | Diretório dos artefatos LSTM |
| `PORT`      | `8000`  | Porta da API                 |

---

## 👨‍💻 Tecnologias

- **Python 3.11**
- **TensorFlow/Keras** – LSTM
- **yfinance** – coleta de dados
- **scikit-learn** – pré-processamento
- **FastAPI + Uvicorn** – API RESTful
- **Prometheus + Grafana** – monitoramento
- **Docker + Docker Compose** – containerização

---

## 📝 Licença

Projeto acadêmico desenvolvido para o Tech Challenge Fase 4 – FIAP Pós-Tech Machine Learning Engineering.
