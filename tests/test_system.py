"""
tests/test_system.py
Comprehensive tests: preprocessing, predictor service, API, metrics.
Run: pytest tests/ -v --cov=backend --cov=ml_pipeline
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import pytest

# ──────────────────────────────────────────────
# Data / preprocessing tests
# ──────────────────────────────────────────────
from ml_pipeline.data.preprocessing import HouseFeatureEngineer, build_preprocessor

SAMPLE_DF = pd.DataFrame({
    "area":     [800.0, 1200.0, 500.0],
    "bedrooms": [2, 3, 1],
    "age":      [5, 20, 1],
    "location": ["Powai", "Thane", "South Mumbai"],
})


class TestFeatureEngineering:
    def test_adds_price_per_sqft_proxy(self):
        eng = HouseFeatureEngineer()
        out = eng.transform(SAMPLE_DF.copy())
        assert "price_per_sqft_proxy" in out.columns

    def test_adds_is_new(self):
        eng = HouseFeatureEngineer()
        out = eng.transform(SAMPLE_DF.copy())
        assert "is_new" in out.columns
        assert out.loc[out["age"] <= 3, "is_new"].all()
        assert not out.loc[out["age"] > 3, "is_new"].any()

    def test_adds_age_bucket(self):
        eng = HouseFeatureEngineer()
        out = eng.transform(SAMPLE_DF.copy())
        assert "age_bucket" in out.columns

    def test_no_rows_dropped(self):
        eng = HouseFeatureEngineer()
        out = eng.transform(SAMPLE_DF.copy())
        assert len(out) == len(SAMPLE_DF)

    def test_fit_returns_self(self):
        eng = HouseFeatureEngineer()
        result = eng.fit(SAMPLE_DF)
        assert result is eng


class TestPreprocessor:
    def _get_engineered(self):
        eng = HouseFeatureEngineer()
        return eng.transform(SAMPLE_DF.copy())

    def test_preprocessor_transforms_without_error(self):
        df  = self._get_engineered()
        pre = build_preprocessor()
        out = pre.fit_transform(df)
        assert out is not None

    def test_output_is_numeric(self):
        df  = self._get_engineered()
        pre = build_preprocessor()
        out = pre.fit_transform(df)
        assert np.issubdtype(out.dtype, np.floating)

    def test_no_nan_in_output(self):
        df  = self._get_engineered()
        pre = build_preprocessor()
        out = pre.fit_transform(df)
        assert not np.isnan(out).any()


# ──────────────────────────────────────────────
# Metrics tracker tests
# ──────────────────────────────────────────────
from backend.services.metrics import SystemMetrics


class TestSystemMetrics:
    def test_initial_state(self):
        m = SystemMetrics()
        snap = m.snapshot()
        assert snap["total_requests"] == 0
        assert snap["error_count"] == 0

    def test_records_requests(self):
        m = SystemMetrics()
        m.record(100.0, price=5_000_000, location="Powai")
        snap = m.snapshot()
        assert snap["total_requests"] == 1
        assert snap["successful_predictions"] == 1

    def test_records_errors(self):
        m = SystemMetrics()
        m.record(0, error=True)
        snap = m.snapshot()
        assert snap["error_count"] == 1
        assert snap["error_rate_pct"] == 100.0

    def test_avg_latency(self):
        m = SystemMetrics()
        m.record(100.0); m.record(200.0)
        assert m.snapshot()["avg_latency_ms"] == 150.0

    def test_location_distribution(self):
        m = SystemMetrics()
        m.record(50.0, price=1e6, location="Powai")
        m.record(50.0, price=2e6, location="Powai")
        m.record(50.0, price=3e6, location="Thane")
        dist = m.snapshot()["location_distribution"]
        assert dist["Powai"] == 2
        assert dist["Thane"] == 1

    def test_avg_predicted_price(self):
        m = SystemMetrics()
        m.record(50.0, price=1_000_000)
        m.record(50.0, price=3_000_000)
        assert m.snapshot()["avg_predicted_price"] == 2_000_000


# ──────────────────────────────────────────────
# Data generator tests
# ──────────────────────────────────────────────
class TestDataGenerator:
    def test_house_prices_schema(self, tmp_path):
        path = str(tmp_path / "hp.csv")
        sys.path.insert(0, ".")
        from scripts.generate_data import generate_house_prices
        df = generate_house_prices(n=50, path=path)
        assert set(df.columns) == {"area", "bedrooms", "age", "location", "price"}
        assert len(df) == 50

    def test_house_prices_no_negatives(self, tmp_path):
        from scripts.generate_data import generate_house_prices
        df = generate_house_prices(n=50, path=str(tmp_path / "hp2.csv"))
        assert (df["price"] > 0).all()
        assert (df["area"]  > 0).all()

    def test_supermarket_schema(self, tmp_path):
        from scripts.generate_data import generate_supermarket_sales
        df = generate_supermarket_sales(n=100, path=str(tmp_path / "ss.csv"))
        assert set(df.columns) == {
            "product_category", "quantity", "unit_price", "branch", "total_sales"
        }
        assert (df["total_sales"] > 0).all()


# ──────────────────────────────────────────────
# API tests (without model — test routing/validation)
# ──────────────────────────────────────────────
from fastapi.testclient import TestClient
from backend.api.main import app

client = TestClient(app, raise_server_exceptions=False)


class TestAPI:
    def test_root_returns_200(self):
        r = client.get("/")
        assert r.status_code == 200

    def test_health_endpoint(self):
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        data = r.json()
        assert "status" in data

    def test_metrics_endpoint(self):
        r = client.get("/api/v1/metrics")
        assert r.status_code == 200

    def test_locations_endpoint(self):
        r = client.get("/api/v1/locations")
        assert r.status_code == 200
        assert "locations" in r.json()

    def test_predict_invalid_location(self):
        r = client.post("/api/v1/predict", json={
            "area": 900, "bedrooms": 2, "age": 5,
            "location": "InvalidCity"
        })
        assert r.status_code == 422   # validation error

    def test_predict_negative_area(self):
        r = client.post("/api/v1/predict", json={
            "area": -100, "bedrooms": 2, "age": 5,
            "location": "Powai"
        })
        assert r.status_code == 422

    def test_batch_empty_list(self):
        r = client.post("/api/v1/batch", json={"items": []})
        assert r.status_code == 422
