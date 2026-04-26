"""
ml-pipeline/training/train.py
Trains XGBoost and Random Forest models, compares them, saves the best.
Run: python ml-pipeline/training/train.py
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import json
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from loguru import logger

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    logger.warning("xgboost not installed — skipping XGBoost model")

from ml_pipeline.data.preprocessing import build_preprocessor, load_house_data

MODEL_DIR  = "backend/models"
REPORT_DIR = "docs"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# Metrics helper
# ──────────────────────────────────────────────
def evaluate(name: str, y_true, y_pred) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1))) * 100
    logger.info(f"{name:30s} → MAE: ₹{mae:>12,.0f} | RMSE: ₹{rmse:>12,.0f} | R²: {r2:.4f} | MAPE: {mape:.2f}%")
    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


# ──────────────────────────────────────────────
# Plot helpers
# ──────────────────────────────────────────────
def plot_predictions(y_test, y_pred, model_name: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(y_test / 1e6, y_pred / 1e6, alpha=0.4, s=20, color="#2ecc71")
    lim = max(y_test.max(), y_pred.max()) / 1e6
    axes[0].plot([0, lim], [0, lim], "r--", lw=1.5, label="Perfect fit")
    axes[0].set_xlabel("Actual Price (₹M)"); axes[0].set_ylabel("Predicted Price (₹M)")
    axes[0].set_title(f"{model_name} — Actual vs Predicted"); axes[0].legend()

    residuals = (y_pred - y_test) / 1e6
    axes[1].hist(residuals, bins=30, color="#3498db", alpha=0.7, edgecolor="white")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Residual (₹M)"); axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    path = os.path.join(REPORT_DIR, f"{model_name.lower().replace(' ', '_')}_predictions.png")
    plt.savefig(path, dpi=120); plt.close()
    logger.info(f"Plot saved → {path}")


def plot_feature_importance(pipeline, feature_names: list, model_name: str):
    try:
        model = pipeline.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
            idx = np.argsort(imp)[::-1]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(
                [feature_names[i] for i in idx[:10]][::-1],
                imp[idx[:10]][::-1],
                color="#9b59b6"
            )
            ax.set_title(f"Feature Importance — {model_name}")
            ax.set_xlabel("Importance")
            plt.tight_layout()
            path = os.path.join(REPORT_DIR, "feature_importance.png")
            plt.savefig(path, dpi=120); plt.close()
            logger.info(f"Feature importance plot saved → {path}")
    except Exception as e:
        logger.warning(f"Could not plot feature importance: {e}")


def plot_model_comparison(results: dict):
    names  = list(results.keys())
    maes   = [results[n]["test"]["mae"] / 1e6 for n in names]
    r2s    = [results[n]["test"]["r2"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(names, maes, color=["#e74c3c", "#3498db", "#2ecc71"][:len(names)])
    axes[0].set_title("MAE Comparison (₹M, lower is better)")
    axes[0].set_ylabel("MAE (₹M)")

    axes[1].bar(names, r2s, color=["#e74c3c", "#3498db", "#2ecc71"][:len(names)])
    axes[1].set_title("R² Score Comparison (higher is better)")
    axes[1].set_ylabel("R²"); axes[1].set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(REPORT_DIR, "model_comparison.png")
    plt.savefig(path, dpi=120); plt.close()
    logger.info(f"Model comparison plot saved → {path}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    logger.info("=== Real Estate Price Prediction — Training Pipeline ===")

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_house_data()

    preprocessor = build_preprocessor()
    feature_names = [
        "area", "bedrooms", "age", "price_per_sqft_proxy", "is_new",
        "location_enc", "age_bucket_enc"
    ]

    # ── Define candidate models ──
    candidates = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.08, max_depth=5,
            subsample=0.8, random_state=42
        ),
    }
    if HAS_XGB:
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=300, learning_rate=0.08, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0
        )

    results   = {}
    pipelines = {}

    for name, model in candidates.items():
        logger.info(f"\n--- Training: {name} ---")
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ])
        pipe.fit(X_train, y_train)

        val_pred  = pipe.predict(X_val)
        test_pred = pipe.predict(X_test)

        results[name] = {
            "val":  evaluate(f"{name} (val)",  y_val,  val_pred),
            "test": evaluate(f"{name} (test)", y_test, test_pred),
        }
        pipelines[name] = (pipe, test_pred)

    # ── Pick best model by test R² ──
    best_name = max(results, key=lambda n: results[n]["test"]["r2"])
    best_pipe, best_pred = pipelines[best_name]
    logger.success(f"\n🏆 Best model: {best_name} (R²={results[best_name]['test']['r2']:.4f})")

    # ── Save best model ──
    model_path = os.path.join(MODEL_DIR, "production_model.pkl")
    joblib.dump(best_pipe, model_path)
    logger.info(f"Model saved → {model_path}")

    # ── Plots ──
    plot_predictions(y_test, best_pred, best_name)
    plot_feature_importance(best_pipe, feature_names, best_name)
    plot_model_comparison(results)

    # ── Save metrics JSON ──
    summary = {
        "best_model":    best_name,
        "test_mae":      round(results[best_name]["test"]["mae"]),
        "test_rmse":     round(results[best_name]["test"]["rmse"]),
        "test_r2":       round(results[best_name]["test"]["r2"], 4),
        "test_mape_pct": round(results[best_name]["test"]["mape"], 2),
        "all_models":    {
            n: {
                "val_r2":  round(results[n]["val"]["r2"], 4),
                "test_r2": round(results[n]["test"]["r2"], 4),
                "test_mae": round(results[n]["test"]["mae"]),
            }
            for n in results
        },
    }
    metrics_path = os.path.join(REPORT_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.success(f"Metrics saved → {metrics_path}")
    logger.success("Training complete ✅")
    return summary


if __name__ == "__main__":
    main()
