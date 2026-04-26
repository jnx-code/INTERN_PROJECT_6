"""
frontend/dashboard.py
Streamlit BI dashboard + prediction UI.
Run: streamlit run frontend/dashboard.py
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st_available = True
try:
    import streamlit as st
except ImportError:
    st_available = False

from backend.services.predictor import RealEstatePredictor, LOCATION_CHOICES
from ml_pipeline.data.preprocessing import load_supermarket_data


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def fmt_inr(n: float) -> str:
    if n >= 1e7:
        return f"₹{n/1e7:.2f} Cr"
    return f"₹{n/1e5:.2f} L"


def load_metrics() -> dict:
    path = "docs/metrics.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# ──────────────────────────────────────────────
# Dashboard
# ──────────────────────────────────────────────
def run_dashboard():
    st.set_page_config(
        page_title="Real Estate Price Predictor",
        page_icon="🏠",
        layout="wide",
    )

    st.title("🏠 Real Estate Price Prediction System")
    st.caption("Production ML Dashboard — Mumbai Property Market")

    tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Analytics", "🧠 Model Info"])

    # ── Tab 1: Prediction UI ──────────────────
    with tab1:
        st.subheader("Property Price Estimator")
        col1, col2 = st.columns(2)

        with col1:
            area     = st.number_input("Area (sq ft)", min_value=200.0, max_value=10000.0, value=900.0, step=50.0)
            bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5], index=1)

        with col2:
            age      = st.slider("Property Age (years)", 0, 40, 5)
            location = st.selectbox("Location", LOCATION_CHOICES)

        if st.button("🔍 Estimate Price", type="primary", use_container_width=True):
            predictor = RealEstatePredictor.get()
            if not predictor.is_ready():
                st.error("⚠️ Model not loaded. Run training pipeline first.")
            else:
                result = predictor.predict(area=area, bedrooms=bedrooms, age=age, location=location)
                price  = result["predicted_price_inr"]
                lo     = result["confidence_interval"]["lower"]
                hi     = result["confidence_interval"]["upper"]
                ppsf   = result["price_per_sqft"]

                st.success(f"### Estimated Price: {fmt_inr(price)}")
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Lower Bound", fmt_inr(lo))
                mc2.metric("Predicted",   fmt_inr(price))
                mc3.metric("Upper Bound", fmt_inr(hi))
                st.info(f"Price per sq ft: ₹{ppsf:,}")

    # ── Tab 2: Analytics ─────────────────────
    with tab2:
        st.subheader("Business Intelligence Dashboard")
        m = load_metrics()

        if m:
            kc1, kc2, kc3, kc4 = st.columns(4)
            kc1.metric("Best Model", m.get("best_model", "N/A"))
            kc2.metric("Test R²",    m.get("test_r2", "N/A"))
            kc3.metric("Test MAE",   fmt_inr(m.get("test_mae", 0)))
            kc4.metric("MAPE",       f"{m.get('test_mape_pct', 0):.1f}%")

        # Supermarket analytics
        try:
            df = load_supermarket_data()
            st.markdown("---")
            st.subheader("Supermarket Sales Analytics")

            sc1, sc2 = st.columns(2)

            with sc1:
                cat_rev = df.groupby("product_category")["total_sales"].sum().sort_values()
                fig, ax = plt.subplots(figsize=(6, 4))
                cat_rev.plot(kind="barh", ax=ax, color="#3498db")
                ax.set_title("Revenue by Category"); ax.set_xlabel("Total Sales (₹)")
                plt.tight_layout()
                st.pyplot(fig); plt.close()

            with sc2:
                branch_rev = df.groupby("branch")["total_sales"].sum()
                fig, ax = plt.subplots(figsize=(5, 4))
                branch_rev.plot(kind="pie", ax=ax, autopct="%1.1f%%",
                                colors=["#2ecc71", "#e74c3c", "#f39c12"])
                ax.set_title("Revenue by Branch"); ax.set_ylabel("")
                plt.tight_layout()
                st.pyplot(fig); plt.close()

            st.dataframe(
                df.groupby("product_category").agg(
                    total_revenue=("total_sales", "sum"),
                    avg_order=("total_sales", "mean"),
                    total_orders=("total_sales", "count"),
                ).round(2).sort_values("total_revenue", ascending=False),
                use_container_width=True,
            )
        except Exception as e:
            st.warning(f"Supermarket data not available: {e}")

        # Training plots
        for img_name, caption in [
            ("model_comparison.png",  "Model Comparison"),
            ("feature_importance.png", "Feature Importance"),
        ]:
            path = os.path.join("docs", img_name)
            if os.path.exists(path):
                st.image(path, caption=caption, use_column_width=True)

    # ── Tab 3: Model Info ─────────────────────
    with tab3:
        st.subheader("Model Architecture & Pipeline")
        st.markdown("""
**Preprocessing Pipeline:**
1. Feature Engineering (derived features: price_per_sqft_proxy, is_new, age_bucket)
2. StandardScaler on numeric features
3. OrdinalEncoder on categorical features

**Models Trained & Compared:**
- Random Forest (200 estimators, max_depth=12)
- Gradient Boosting (200 estimators, lr=0.08)
- XGBoost (300 estimators, lr=0.08) *(if installed)*

**Best model selected automatically** by highest test R² score.

**Target variable:** Property price (₹ INR)

**Key Features:**
| Feature | Type | Description |
|---|---|---|
| area | Numeric | Property area in sq ft |
| bedrooms | Numeric | Number of bedrooms |
| age | Numeric | Property age in years |
| location | Categorical | Mumbai locality |
| price_per_sqft_proxy | Derived | area / (bedrooms + 1) |
| is_new | Derived | age ≤ 3 years |
| age_bucket | Derived | Binned age groups |
        """)

        m = load_metrics()
        if m and "all_models" in m:
            st.subheader("Model Leaderboard")
            rows = [
                {"Model": k, "Val R²": v["val_r2"], "Test R²": v["test_r2"],
                 "Test MAE (₹)": f"{v['test_mae']:,}"}
                for k, v in m["all_models"].items()
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)


if __name__ == "__main__":
    if not st_available:
        print("Streamlit not installed. Run: pip install streamlit")
        print("Then: streamlit run frontend/dashboard.py")
    else:
        run_dashboard()
