"""
backend/api/main.py
Production-ready FastAPI application.

Run: uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000
"""
import time
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from loguru import logger

from backend.services.predictor import RealEstatePredictor, LOCATION_CHOICES
from backend.services.metrics import metrics


# ──────────────────────────────────────────────
# Lifespan — load model once at startup
# ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Real Estate Prediction API …")
    try:
        RealEstatePredictor.get()   # warm-up / cache
        logger.success("Model ready ✅")
    except Exception as e:
        logger.error(f"Model load failed: {e}")
    yield
    logger.info("Shutting down.")


# ──────────────────────────────────────────────
# App
# ──────────────────────────────────────────────
app = FastAPI(
    title="Real Estate Price Prediction API",
    description="Predict Mumbai property prices using XGBoost ML pipeline",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────
class PropertyInput(BaseModel):
    area:     float = Field(..., gt=0, le=50_000, description="Area in sq ft")
    bedrooms: int   = Field(..., ge=1, le=10)
    age:      int   = Field(..., ge=0, le=100, description="Property age in years")
    location: str   = Field(..., description="Mumbai locality")

    @field_validator("location")
    @classmethod
    def valid_location(cls, v):
        if v not in LOCATION_CHOICES:
            raise ValueError(f"location must be one of: {LOCATION_CHOICES}")
        return v


class BatchInput(BaseModel):
    items: list[PropertyInput] = Field(..., min_length=1, max_length=50)


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────
@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Real Estate Price Prediction API 🏠",
        "docs":    "/docs",
        "health":  "/api/v1/health",
    }


@app.get("/api/v1/health", tags=["System"])
def health():
    predictor = RealEstatePredictor.get()
    return {
        "status":      "ok" if predictor.is_ready() else "model_not_loaded",
        "model_ready": predictor.is_ready(),
        "version":     "1.0.0",
    }


@app.get("/api/v1/metrics", tags=["System"])
def get_metrics():
    return metrics.snapshot()


@app.get("/api/v1/locations", tags=["Reference"])
def list_locations():
    return {"locations": LOCATION_CHOICES}


@app.post("/api/v1/predict", tags=["Inference"])
def predict(req: PropertyInput):
    predictor = RealEstatePredictor.get()
    if not predictor.is_ready():
        raise HTTPException(503, "Model not loaded. Run: python ml-pipeline/training/train.py")

    t0 = time.perf_counter()
    try:
        result = predictor.predict(
            area=req.area, bedrooms=req.bedrooms,
            age=req.age,   location=req.location,
        )
        latency = (time.perf_counter() - t0) * 1000
        metrics.record(latency, price=result["predicted_price_inr"], location=req.location)
        result["latency_ms"] = round(latency, 2)
        return result
    except Exception as e:
        metrics.record(0, error=True)
        logger.error(f"Prediction error: {e}")
        raise HTTPException(500, str(e))


@app.post("/api/v1/batch", tags=["Inference"])
def batch_predict(req: BatchInput):
    predictor = RealEstatePredictor.get()
    if not predictor.is_ready():
        raise HTTPException(503, "Model not loaded.")

    t0 = time.perf_counter()
    try:
        items = [i.model_dump() for i in req.items]
        results = predictor.batch_predict(items)
        latency = (time.perf_counter() - t0) * 1000
        for r in results:
            metrics.record(latency / len(results), price=r["predicted_price_inr"])
        return {
            "count":            len(results),
            "results":          results,
            "total_latency_ms": round(latency, 2),
        }
    except Exception as e:
        metrics.record(0, error=True)
        raise HTTPException(500, str(e))


@app.get("/api/v1/analytics/summary", tags=["Analytics"])
def analytics_summary():
    """Returns aggregated analytics for the BI dashboard."""
    snap = metrics.snapshot()
    return {
        "total_predictions":    snap["successful_predictions"],
        "avg_price_inr":        snap["avg_predicted_price"],
        "avg_latency_ms":       snap["avg_latency_ms"],
        "error_rate_pct":       snap["error_rate_pct"],
        "uptime_hours":         round(snap["uptime_seconds"] / 3600, 2),
        "location_distribution": snap["location_distribution"],
    }
