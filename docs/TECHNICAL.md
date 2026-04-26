# Technical Documentation

## System Architecture

```
┌──────────────────────────────────────────────────────┐
│                   Client Layer                        │
│         Browser / curl / Python SDK                  │
└─────────────────────┬────────────────────────────────┘
                      │ HTTP
┌─────────────────────▼────────────────────────────────┐
│              FastAPI Backend (Port 8000)              │
│  /predict  /batch  /health  /metrics  /analytics     │
│  backend/api/main.py                                  │
└────────┬────────────────────────┬─────────────────────┘
         │                        │
┌────────▼────────┐    ┌──────────▼──────────┐
│ RealEstatePredictor│  │  SystemMetrics       │
│ backend/services/ │  │  backend/services/   │
│ predictor.py      │  │  metrics.py          │
└────────┬──────────┘  └─────────────────────┘
         │
┌────────▼──────────────────────────────────────────────┐
│            ML Pipeline                                 │
│  sklearn Pipeline:                                    │
│    HouseFeatureEngineer → ColumnTransformer → Model   │
│                                                       │
│  Models: XGBoost / GradientBoosting / RandomForest    │
│  Saved:  backend/models/production_model.pkl          │
└────────────────────────────────────────────────────────┘
```

## Data Flow

```
Raw Input (area, bedrooms, age, location)
    ↓ HouseFeatureEngineer
Enriched Features (+ price_per_sqft_proxy, is_new, age_bucket)
    ↓ ColumnTransformer
Scaled + Encoded Numpy Array
    ↓ ML Model (XGBoost / GradientBoosting / RandomForest)
Predicted Price (₹ INR)
    ↓ Post-processing
Response with confidence interval + metadata
```

## API Authentication

Currently open (no auth) — suitable for internal/demo use. To add JWT:

```python
from fastapi.security import HTTPBearer
security = HTTPBearer()

@app.post("/api/v1/predict")
def predict(req: PropertyInput, token: str = Depends(security)):
    # validate token
    ...
```

## Model Retraining

1. Add new data to `data/house_prices.csv`
2. Run `python scripts/run_training.py`
3. New model saved to `backend/models/production_model.pkl`
4. Restart API (or hot-reload: the predictor re-loads on next request if you clear `RealEstatePredictor._instance`)

## Monitoring Metrics

| Metric | Endpoint | Description |
|---|---|---|
| total_requests | /api/v1/metrics | Total API calls since startup |
| error_rate_pct | /api/v1/metrics | % of requests that errored |
| avg_latency_ms | /api/v1/metrics | Average prediction latency |
| p95_latency_ms | /api/v1/metrics | 95th percentile latency |
| avg_predicted_price | /api/v1/metrics | Mean price across all predictions |
| location_distribution | /api/v1/metrics | Breakdown by location |

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| MODEL_PATH | backend/models/production_model.pkl | Path to trained model |
| LOG_LEVEL | INFO | Logging verbosity |
| API_HOST | 0.0.0.0 | API bind address |
| API_PORT | 8000 | API port |
| WORKERS | 2 | Uvicorn worker count |

## Troubleshooting

**"Model not loaded" error:**
```bash
python scripts/run_training.py
```

**Import errors:**
```bash
# Make sure you run from project root
cd realestate-capstone
python -m uvicorn backend.api.main:app --reload
```

**Port already in use:**
```bash
lsof -ti:8000 | xargs kill -9
```

**Docker build fails:**
```bash
docker system prune -f
docker-compose up --build --force-recreate
```
