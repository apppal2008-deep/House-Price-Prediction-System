import type { TrainedModelArtifact } from './types';

export interface DeploymentKitFile {
  filename: string;
  language: 'python' | 'json' | 'text' | 'markdown';
  title: string;
  description: string;
  content: string;
}

export function generateTrainModelPy(model?: TrainedModelArtifact): string {
  const split = model ? model.config.testSplitRatio : 0.2;
  const alpha = model ? model.config.ridgeAlpha : 0;
  const featuresList = (model?.config.selectedFeatures ?? [
    'area_sqft',
    'bedrooms',
    'bathrooms',
    'stories',
    'lot_size_sqft',
    'property_age',
    'garage_spaces',
    'condition_score',
    'neighborhood_score',
    'has_pool',
    'distance_to_center_mi',
  ])
    .map((f) => `    "${f}",`)
    .join('\n');

  const modelClass = alpha > 0 ? `Ridge(alpha=${alpha})` : 'LinearRegression()';
  const modelImport =
    alpha > 0
      ? 'from sklearn.linear_model import Ridge'
      : 'from sklearn.linear_model import LinearRegression';

  return `"""
ValuMetrics — End-to-End House Price Linear Regression Pipeline
Tools: Python, Pandas, NumPy, Scikit-learn, Joblib
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
${modelImport}

REFERENCE_YEAR = 2026
TIER_MAP = {"Emerging": 1, "Suburban": 2, "Established": 3, "Prime": 4}

SELECTED_FEATURES = [
${featuresList}
]


def load_and_clean_housing_data(csv_path: str, outlier_strategy: str = "iqr_cap") -> tuple[pd.DataFrame, dict]:
    """Load raw housing CSV, remove duplicates, impute missing values, and handle outliers."""
    df_raw = pd.read_csv(csv_path)
    raw_rows = len(df_raw)

    # 1. Remove duplicate listings
    df = df_raw.drop_duplicates().copy()
    duplicates_removed = raw_rows - len(df)

    # 2. Drop records missing target price
    df = df[df["price"].notna() & (df["price"] > 0)].copy()

    # 3. Impute missing feature values (median for numeric, mode for categorical)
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

    # 4. Feature engineering
    df["neighborhood_score"] = df["neighborhood_tier"].map(TIER_MAP).fillna(2)
    df["property_age"] = (REFERENCE_YEAR - df["year_built"]).clip(lower=0)

    # 5. Outlier handling via 1.5 * IQR rule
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
    """Train Linear Regression pipeline, evaluate test & CV metrics, and save model artifacts."""
    X = df[SELECTED_FEATURES]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=${split}, random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", ${modelClass}),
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
`;
}

export function generateStreamlitAppPy(): string {
  return `"""
ValuMetrics — Streamlit Executive House Price Prediction & Diagnostics App
Run locally: streamlit run streamlit_app.py
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ValuMetrics | House Price Analytics",
    layout="wide",
)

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

# Performance KPI Strip
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Test R²", f"{metrics.get('r2', 0):.3f}")
col2.metric("Adjusted R²", f"{metrics.get('adjusted_r2', 0):.3f}")
col3.metric("RMSE", f"\${metrics.get('rmse', 0):,.0f}")
col4.metric("MAE", f"\${metrics.get('mae', 0):,.0f}")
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
    st.metric("Predicted Sale Price", f"\${prediction:,.0f}", f"\${prediction / area_sqft:,.0f} / sqft")
    st.write(f"95% Prediction Interval: **\${max(25000, prediction - 1.96 * rmse):,.0f} – \${prediction + 1.96 * rmse:,.0f}**")

    # Feature importance chart from standardized regressor coefficients
    regressor = model.named_steps["regressor"]
    importance_df = pd.DataFrame({
        "Feature": metrics.get("features", []),
        "Standardized Impact ($)": regressor.coef_,
    }).sort_values("Standardized Impact ($)", key=abs, ascending=True)
    st.bar_chart(importance_df.set_index("Feature"))
`;
}

export function generateColabNotebookIpynb(): string {
  const notebook = {
    nbformat: 4,
    nbformat_minor: 0,
    metadata: {
      colab: { provenance: [], name: 'ValuMetrics_House_Price_Regression.ipynb' },
      kernelspec: { name: 'python3', display_name: 'Python 3' },
      language_info: { name: 'python' },
    },
    cells: [
      {
        cell_type: 'markdown',
        metadata: {},
        source: [
          '# House Price Prediction — End-to-End Linear Regression\n',
          'Complete ML pipeline: Data Cleaning, Exploratory Analysis, Feature Importance, OLS Training, Residual Diagnostics, and Model Serialization.',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          'import numpy as np\n',
          'import pandas as pd\n',
          'import matplotlib.pyplot as plt\n',
          'import seaborn as sns\n',
          'import joblib\n',
          'from sklearn.model_selection import train_test_split, cross_val_score\n',
          'from sklearn.preprocessing import StandardScaler\n',
          'from sklearn.pipeline import Pipeline\n',
          'from sklearn.linear_model import LinearRegression\n',
          'from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          '# Upload housing_data.csv or run train_model.py helper\n',
          'from train_model import load_and_clean_housing_data, SELECTED_FEATURES\n',
          'df, audit = load_and_clean_housing_data("housing_data.csv", outlier_strategy="iqr_cap")\n',
          'print("Cleaning Audit:", audit)\n',
          'df.describe().T',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          '# Correlation Heatmap\n',
          'plt.figure(figsize=(10, 8))\n',
          'sns.heatmap(df[SELECTED_FEATURES + ["price"]].corr(), annot=True, fmt=".2f", cmap="Blues")\n',
          'plt.title("Property Feature Correlation Matrix")\n',
          'plt.show()',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          '# Train & Evaluate Linear Regression\n',
          'X = df[SELECTED_FEATURES]\n',
          'y = df["price"]\n',
          'X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n',
          'pipe = Pipeline([("scaler", StandardScaler()), ("ols", LinearRegression())])\n',
          'pipe.fit(X_train, y_train)\n',
          'preds = pipe.predict(X_test)\n',
          'print(f"R2: {r2_score(y_test, preds):.4f} | RMSE: ${np.sqrt(mean_squared_error(y_test, preds)):,.0f} | MAE: ${mean_absolute_error(y_test, preds):,.0f}")\n',
          'joblib.dump(pipe, "house_price_model.joblib")',
        ],
      },
    ],
  };

  return JSON.stringify(notebook, null, 2);
}

export function generateRequirementsTxt(): string {
  return `pandas>=2.2.0
numpy>=1.26.0
scikit-learn>=1.5.0
streamlit>=1.38.0
joblib>=1.4.0
matplotlib>=3.9.0
seaborn>=0.13.0
`;
}

export function generateReadmeMd(): string {
  return `# ValuMetrics — End-to-End House Price Prediction

Production-ready Machine Learning pipeline for residential property price estimation using Multiple Linear Regression & Ridge Regularization.

## Project Workflow
1. **Data Cleaning & Imputation**: Removes exact duplicate listings, drops invalid targets, imputes missing numeric fields via median and categorical tiers via mode, and applies 1.5×IQR outlier handling.
2. **Exploratory Data Analysis (EDA)**: Descriptive distribution analysis, neighborhood pricing tiers, and Pearson correlation matrix.
3. **Feature Importance & Multicollinearity**: Standardized $\\beta$ coefficients, two-tailed $t$-statistics, $p$-values, and Variance Inflation Factor (VIF) screening.
4. **Model Training & Validation**: Train/test split evaluation ($R^2$, Adjusted $R^2$, RMSE, MAE, MAPE) paired with 5-Fold Cross-Validation.
5. **Model Serialization & UI**: Saves versioned model artifacts (\`.joblib\` / \`.json\`) for instant inference in the dashboard and Streamlit app.

## Quickstart (Python / Streamlit)
\`\`\`bash
pip install -r requirements.txt
python train_model.py
streamlit run streamlit_app.py
\`\`\`
`;
}

export function buildDeploymentKitFiles(model?: TrainedModelArtifact): DeploymentKitFile[] {
  return [
    {
      filename: 'train_model.py',
      language: 'python',
      title: 'Scikit-learn Training & Cleaning Pipeline',
      description: 'Cleans housing CSV data, trains OLS/Ridge pipeline, computes 5-fold CV, and saves joblib model.',
      content: generateTrainModelPy(model),
    },
    {
      filename: 'streamlit_app.py',
      language: 'python',
      title: 'Streamlit Interactive Prediction UI',
      description: 'Loads saved model artifacts and serves interactive sliders, prediction intervals, and feature impact charts.',
      content: generateStreamlitAppPy(),
    },
    {
      filename: 'ValuMetrics_Colab.ipynb',
      language: 'json',
      title: 'Google Colab Notebook',
      description: 'Ready-to-upload Jupyter/Colab notebook with EDA visualizations, training, and joblib export.',
      content: generateColabNotebookIpynb(),
    },
    {
      filename: 'requirements.txt',
      language: 'text',
      title: 'Python Dependencies',
      description: 'Pinned package versions for local Python, Colab, and Streamlit Community Cloud deployment.',
      content: generateRequirementsTxt(),
    },
    {
      filename: 'README.md',
      language: 'markdown',
      title: 'GitHub Repository Documentation',
      description: 'Clean architecture overview and quickstart instructions for GitHub and Streamlit Cloud.',
      content: generateReadmeMd(),
    },
  ];
}
