"""
backend/services/predictor.py
Loads the trained pipeline and exposes prediction methods.
"""
import os
import uuid
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from loguru import logger

from ml_pipeline.data.preprocessing import HouseFeatureEngineer

MODEL_PATH = os.environ.get("MODEL_PATH", "backend/models/production_model.pkl")
MODEL_VERSION = "1.0.0"

LOCATION_CHOICES = [
    "South Mumbai", "Bandra West", "Powai",
    "Andheri East", "Thane", "Navi Mumbai", "Vasai",
]


class RealEstatePredictor:
    _instance = None

    def __init__(self):
        self.model = None
        self.engineer = HouseFeatureEngineer()
        self._load()

    def _load(self):
        if not os.path.exists(MODEL_PATH):
            logger.warning(f"Model not found at {MODEL_PATH}. Train first.")
            return
        self.model = joblib.load(MODEL_PATH)
        logger.success(f"Model loaded from {MODEL_PATH}")

    @classmethod
    def get(cls) -> "RealEstatePredictor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def is_ready(self) -> bool:
        return self.model is not None

    def predict(
        self,
        area: float,
        bedrooms: int,
        age: int,
        location: str,
    ) -> dict:
        if not self.is_ready():
            raise RuntimeError("Model not loaded. Run training pipeline first.")

        row = pd.DataFrame([{
            "area":     area,
            "bedrooms": bedrooms,
            "age":      age,
            "location": location,
        }])
        row = self.engineer.transform(row)

        price = float(self.model.predict(row)[0])
        price = max(500_000, price)
        margin = price * 0.10

        return {
            "prediction_id":       str(uuid.uuid4()),
            "timestamp":           datetime.utcnow().isoformat() + "Z",
            "predicted_price_inr": round(price),
            "confidence_interval": {
                "lower": round(price - margin),
                "upper": round(price + margin),
            },
            "price_per_sqft": round(price / area),
            "model_version":  MODEL_VERSION,
            "inputs": {
                "area":     area,
                "bedrooms": bedrooms,
                "age":      age,
                "location": location,
            },
        }

    def batch_predict(self, items: list[dict]) -> list[dict]:
        return [self.predict(**item) for item in items]
