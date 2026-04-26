"""
ml-pipeline/data/preprocessing.py
Feature engineering and preprocessing pipeline for real estate data.
"""
import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from loguru import logger


# ──────────────────────────────────────────────
# Feature engineering transformer
# ──────────────────────────────────────────────
class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds derived features before encoding."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["price_per_sqft_proxy"] = X["area"] / (X["bedrooms"] + 1)
        X["is_new"]               = (X["age"] <= 3).astype(int)
        X["age_bucket"]           = pd.cut(
            X["age"], bins=[-1, 3, 10, 20, 100],
            labels=["new", "recent", "old", "very_old"]
        ).astype(str)
        return X


# ──────────────────────────────────────────────
# Build sklearn preprocessing pipeline
# ──────────────────────────────────────────────
NUMERIC_FEATURES  = ["area", "bedrooms", "age", "price_per_sqft_proxy", "is_new"]
CATEGORY_FEATURES = ["location", "age_bucket"]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CATEGORY_FEATURES),
    ], remainder="drop")


# ──────────────────────────────────────────────
# Load & split dataset
# ──────────────────────────────────────────────
def load_house_data(csv_path: str = "data/house_prices.csv"):
    if not os.path.exists(csv_path):
        logger.info("Dataset not found — generating …")
        import sys; sys.path.insert(0, ".")
        from scripts.generate_data import generate_house_prices
        generate_house_prices()

    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} rows from {csv_path}")

    # Feature engineering
    eng = HouseFeatureEngineer()
    df  = eng.transform(df)

    X = df.drop(columns=["price"])
    y = df["price"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42
    )

    logger.info(f"Split — train:{len(X_train)} | val:{len(X_val)} | test:{len(X_test)}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def load_supermarket_data(csv_path: str = "data/supermarket_sales.csv") -> pd.DataFrame:
    if not os.path.exists(csv_path):
        import sys; sys.path.insert(0, ".")
        from scripts.generate_data import generate_supermarket_sales
        generate_supermarket_sales()
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded supermarket data: {len(df)} rows")
    return df
