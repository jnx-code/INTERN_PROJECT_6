"""
ml-pipeline/evaluation/evaluator.py
Standalone evaluation utilities: load model, run on holdout set, generate report.
Run: python ml-pipeline/evaluation/evaluator.py
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import json
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from loguru import logger

from ml_pipeline.data.preprocessing import load_house_data

MODEL_PATH = "backend/models/production_model.pkl"
REPORT_DIR = "docs"


def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}. Run training first.")
    return joblib.load(path)


def full_evaluation_report():
    logger.info("Running full evaluation report …")
    _, _, (X_test, y_test) = load_house_data()
    model = load_model()

    y_pred = model.predict(X_test)
    mae    = mean_absolute_error(y_test, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
    r2     = r2_score(y_test, y_pred)
    mape   = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    report = {
        "n_test_samples": len(y_test),
        "MAE_INR":        round(mae),
        "RMSE_INR":       round(rmse),
        "R2_score":       round(r2, 4),
        "MAPE_pct":       round(mape, 2),
    }

    print("\n" + "="*50)
    print("  EVALUATION REPORT")
    print("="*50)
    for k, v in report.items():
        print(f"  {k:<20}: {v}")
    print("="*50)

    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "evaluation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # Price bucket accuracy
    buckets  = [0, 5e6, 10e6, 20e6, 50e6, 1e9]
    labels   = ["<5M", "5-10M", "10-20M", "20-50M", "50M+"]
    bucket_r2 = []
    for lo, hi, lbl in zip(buckets[:-1], buckets[1:], labels):
        mask = (y_test >= lo) & (y_test < hi)
        if mask.sum() > 3:
            bucket_r2.append((lbl, mask.sum(), r2_score(y_test[mask], y_pred[mask])))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([b[0] for b in bucket_r2], [b[2] for b in bucket_r2], color="#3498db")
    ax.set_title("R² by Price Bucket")
    ax.set_xlabel("Price Range (₹)"); ax.set_ylabel("R²")
    ax.set_ylim(0, 1); ax.axhline(0.8, color="red", linestyle="--", label="0.8 threshold")
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "r2_by_price_bucket.png"), dpi=120)
    plt.close()

    logger.success("Evaluation complete ✅")
    return report


if __name__ == "__main__":
    full_evaluation_report()
