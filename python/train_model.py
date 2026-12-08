"""
ValuMetrics — End-to-End House Price Linear Regression Pipeline
Tools: Python, Pandas, NumPy, Scikit-learn, Joblib
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REFERENCE_YEAR = 2026
TIER_MAP = {"Emerging": 1, "Suburban": 2, "Established": 3, "Prime": 4}

SELECTED_FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "stories",
    "lot_size_sqft",
    "property_age",
    "garage_spaces",
    "condition_score",
    "neighborhood_score",
    "has_pool",
    "distance_to_center_mi",
]


def load_and_clean_housing_data(csv_path: str, outlier_strategy: str = "iqr_cap") -> tuple[pd.DataFrame, dict]:
    df_raw = pd.read_csv(csv_path)
    raw_rows = len(df_raw)

    df = df_raw.drop_duplicates().copy()
    duplicates_removed = raw_rows - len(df)

    df = df[df["price"].notna() & (df["price"] > 0)].copy()

    numeric_cols = ["area_sqft", "bedrooms", "bathrooms", "lot_size_sqft", "garage_spaces"]
    imputed_counts = {}
    for col in numeric_cols:
        if col in df.columns:
            missing = int(df[col].isna().sum())
            if missing > 0:
                df[col] = df[col].fillna(df[col].median())
                imputed_counts[col] = missing

    if "neighborhood_tier" in df.columns:
        missing_tier = int(df["neighborhood_tier"].isna().sum())
        if missing_tier > 0:
            df["neighborhood_tier"] = df["neighborhood_tier"].fillna(df["neighborhood_tier"].mode()[0])
            imputed_counts["neighborhood_tier"] = missing_tier

    df["neighborhood_score"] = df["neighborhood_tier"].map(TIER_MAP).fillna(2)
    df["property_age"] = (REFERENCE_YEAR - df["year_built"]).clip(lower=0)

    q1, q3 = df["price"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = max(0, q1 - 1.5 * iqr), q3 + 1.5 * iqr
    if outlier_strategy == "iqr_remove":
        df = df[(df["price"] >= lower) & (df["price"] <= upper)].copy()
    elif outlier_strategy == "iqr_cap":
        df["price"] = df["price"].clip(lower=lower, upper=upper)

    audit = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicates_removed,
        "imputed_counts": imputed_counts,
        "cleaned_rows": len(df),
    }
    return df, audit


def train_and_evaluate(df: pd.DataFrame, output_dir: str = "artifacts") -> dict:
    X = df[SELECTED_FEATURES]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    n, p = X_test.shape
    adj_r2 = 1 - (1 - r2) * (n - 1) / max(1, (n - p - 1))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    mape = float(mean_absolute_percentage_error(y_test, y_pred) * 100)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="r2")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out / "house_price_model.joblib")

    metrics = {
        "r2": round(float(r2), 4),
        "adjusted_r2": round(float(adj_r2), 4),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mape_pct": round(mape, 2),
        "cv_r2_mean": round(float(cv_scores.mean()), 4),
        "cv_r2_std": round(float(cv_scores.std()), 4),
        "features": SELECTED_FEATURES,
    }
    (out / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Training complete. Metrics:", json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    cleaned_df, clean_audit = load_and_clean_housing_data("housing_data.csv")
    print("Cleaning audit:", clean_audit)
    train_and_evaluate(cleaned_df)
