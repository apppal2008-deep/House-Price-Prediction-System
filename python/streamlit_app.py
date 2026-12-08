"""
ValuMetrics — Streamlit Executive House Price Prediction & Diagnostics App
Run locally: streamlit run streamlit_app.py
"""

import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ValuMetrics | House Price Analytics", layout="wide")

MODEL_PATH = Path("artifacts/house_price_model.joblib")
METRICS_PATH = Path("artifacts/model_metrics.json")
TIER_MAP = {"Emerging": 1, "Suburban": 2, "Established": 3, "Prime": 4}


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    return model, metrics


st.title("ValuMetrics — House Price Valuation Dashboard")
st.caption("Linear Regression Valuation Model · Scikit-learn + Streamlit")

model, metrics = load_model()
if model is None:
    st.warning("No saved model found at artifacts/house_price_model.joblib. Run train_model.py first.")
    st.stop()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Test R²", f"{metrics.get('r2', 0):.3f}")
col2.metric("Adjusted R²", f"{metrics.get('adjusted_r2', 0):.3f}")
col3.metric("RMSE", f"${metrics.get('rmse', 0):,.0f}")
col4.metric("MAE", f"${metrics.get('mae', 0):,.0f}")
col5.metric("5-Fold CV R²", f"{metrics.get('cv_r2_mean', 0):.3f}")

st.divider()
left, right = st.columns([1.1, 1])

with left:
    st.subheader("Property Feature Inputs")
    area_sqft = st.slider("Living Area (sqft)", 700, 6000, 2250, step=50)
    neighborhood_tier = st.selectbox("Neighborhood Tier", ["Prime", "Established", "Suburban", "Emerging"], index=1)
    c1, c2, c3 = st.columns(3)
    bedrooms = c1.number_input("Bedrooms", 1, 7, 3)
    bathrooms = c2.number_input("Bathrooms", 1.0, 6.0, 2.5, step=0.5)
    stories = c3.number_input("Stories", 1, 3, 2)

    c4, c5, c6 = st.columns(3)
    lot_size_sqft = c4.number_input("Lot Size (sqft)", 2000, 35000, 6800, step=250)
    year_built = c5.number_input("Year Built", 1935, 2025, 2008)
    garage_spaces = c6.number_input("Garage Spaces", 0, 4, 2)

    c7, c8, c9 = st.columns(3)
    condition_score = c7.slider("Condition (1-5)", 1, 5, 4)
    distance_to_center_mi = c8.slider("Distance to CBD (mi)", 0.5, 25.0, 5.5, step=0.5)
    has_pool = 1 if c9.checkbox("Swimming Pool", value=False) else 0

    features = pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "lot_size_sqft": lot_size_sqft,
        "property_age": max(0, 2026 - year_built),
        "garage_spaces": garage_spaces,
        "condition_score": condition_score,
        "neighborhood_score": TIER_MAP[neighborhood_tier],
        "has_pool": has_pool,
        "distance_to_center_mi": distance_to_center_mi,
    }])[metrics.get("features", [])]

with right:
    prediction = float(model.predict(features)[0])
    rmse = float(metrics.get("rmse", 30000))
    st.subheader("Estimated Fair Market Valuation")
    st.metric("Predicted Sale Price", f"${prediction:,.0f}", f"${prediction / area_sqft:,.0f} / sqft")
    st.write(f"95% Prediction Interval: **${max(25000, prediction - 1.96 * rmse):,.0f} – ${prediction + 1.96 * rmse:,.0f}**")

    regressor = model.named_steps["regressor"]
    importance_df = pd.DataFrame({
        "Feature": metrics.get("features", []),
        "Standardized Impact ($)": regressor.coef_,
    }).sort_values("Standardized Impact ($)", key=abs, ascending=True)
    st.bar_chart(importance_df.set_index("Feature"))
