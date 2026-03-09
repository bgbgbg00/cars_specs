import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import hashlib
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# -----------------------------
# Global config
# -----------------------------
RANDOM_STATE = 42
DATA_PATH = "cars_clean.csv"
TARGET_COL = "price_usd"
MODEL_CACHE_DIR = Path("artifacts")
MODEL_CACHE_FILE = MODEL_CACHE_DIR / "analysis_bundle.joblib"
THEME_ORANGE = "#fe4102"
THEME_WHITE = "#f5f5f5"
THEME_BLACK = "#070707"

FUEL_ORDER = ["Petrol", "Diesel", "Electric", "Hybrid"]
FUEL_COLOR_MAP = {
    "Petrol": "#fe4102",
    "Diesel": "#ffa680",
    "Electric": "#7ec8ff",
    "Hybrid": "#ffd166",
}

HAS_XGBOOST = True
XGBOOST_BACKEND_NOTE = "xgboost"
try:
    from xgboost import XGBRegressor
except Exception:
    HAS_XGBOOST = False
    XGBOOST_BACKEND_NOTE = "fallback: GradientBoostingRegressor"


def file_md5(path: str) -> str:
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


# -----------------------------
# Styling
# -----------------------------
def apply_theme() -> None:
    st.set_page_config(
        page_title="POWER, PERFORMANCE, AND PRICE - A 2025 CAR MARKET STUDY",
        layout="wide",
    )

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: radial-gradient(circle at 15% 15%, #111111 0%, {THEME_BLACK} 45%, #020202 100%);
            color: {THEME_WHITE};
        }}
        [data-testid="stHeader"] {{
            background: rgba(0, 0, 0, 0);
        }}
        [data-testid="stSidebar"] {{
            background: #0d0d0d;
            border-right: 1px solid {THEME_ORANGE};
        }}
        h1, h2, h3, h4, h5, p, div, span, label, li {{
            color: {THEME_WHITE} !important;
        }}
        .hero-wrap {{
            position: relative;
            border: 1px solid {THEME_ORANGE};
            border-radius: 14px;
            padding: 16px 18px 16px 18px;
            margin-bottom: 14px;
            background: linear-gradient(120deg, #101010 0%, #151515 55%, #2a120a 100%);
            overflow: hidden;
        }}
        .hero-wrap::after {{
            content: "";
            position: absolute;
            right: 0;
            top: 0;
            width: 240px;
            height: 100%;
            background-image:
                linear-gradient(45deg, rgba(255,255,255,0.12) 25%, transparent 25%),
                linear-gradient(-45deg, rgba(255,255,255,0.12) 25%, transparent 25%),
                linear-gradient(45deg, transparent 75%, rgba(254,65,2,0.35) 75%),
                linear-gradient(-45deg, transparent 75%, rgba(254,65,2,0.35) 75%);
            background-size: 22px 22px;
            background-position: 0 0, 0 11px, 11px -11px, -11px 0;
            opacity: 0.6;
        }}
        .hero-grid {{
            display: grid;
            grid-template-columns: 1fr 190px;
            gap: 16px;
            align-items: center;
            position: relative;
            z-index: 2;
        }}
        .carbon-box {{
            height: 88px;
            border-radius: 10px;
            border: 1px solid #363636;
            background-image:
                linear-gradient(27deg, #151515 5px, transparent 5px),
                linear-gradient(207deg, #151515 5px, transparent 5px),
                linear-gradient(27deg, #1e1e1e 5px, transparent 5px),
                linear-gradient(207deg, #1e1e1e 5px, transparent 5px),
                linear-gradient(90deg, #121212 10px, transparent 10px),
                linear-gradient(#111111 25%, #0b0b0b 25%, #0b0b0b 50%, transparent 50%, transparent 75%, #0d0d0d 75%, #0d0d0d);
            background-size: 10px 10px;
            background-position: 0 0, 0 0, 5px 5px, 5px 5px, 0 0;
            box-shadow: inset 0 0 20px rgba(0,0,0,0.6);
        }}
        .hero-title {{
            font-size: 34px;
            font-weight: 900;
            letter-spacing: 0.4px;
            color: white !important;
            -webkit-text-stroke: 0.5px {THEME_ORANGE};
            text-transform: uppercase;
            margin: 0;
            line-height: 1.1;
        }}
        .hero-sub {{
            margin-top: 6px;
            font-size: 15px;
            color: #ffd7c8 !important;
        }}
        .orange-break {{
            height: 3px;
            border: 0;
            background: linear-gradient(90deg, transparent 0%, {THEME_ORANGE} 25%, {THEME_ORANGE} 75%, transparent 100%);
            margin: 12px 0 16px 0;
        }}
        .f1-card {{
            border-left: 4px solid {THEME_ORANGE};
            border: 1px solid #303030;
            border-left-width: 4px;
            border-radius: 10px;
            padding: 12px 14px;
            background: #121212;
            margin-bottom: 10px;
        }}
        .plot-caption {{
            border: 1px solid #2e2e2e;
            border-radius: 10px;
            background: #101010;
            padding: 10px 12px;
            margin-top: 6px;
            margin-bottom: 14px;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid #252525;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: #111111;
            border: 1px solid #282828;
            border-radius: 8px 8px 0 0;
            padding: 10px 15px;
        }}
        .stTabs [aria-selected="true"] {{
            border-bottom: 2px solid {THEME_ORANGE} !important;
            background: #1a1a1a !important;
        }}
        /* Force black text in selection dropdowns (used in Interactive Prediction) */
        div[data-baseweb="select"] span {{
            color: #111111 !important;
            font-weight: 600 !important;
        }}
        div[data-baseweb="select"] input {{
            color: #111111 !important;
            -webkit-text-fill-color: #111111 !important;
        }}
        div[role="listbox"] *,
        div[role="option"] * {{
            color: #111111 !important;
        }}
        div[data-testid="stMetric"] {{
            background: #101010;
            border: 1px solid #2d2d2d;
            border-radius: 9px;
            padding: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#111111",
        font=dict(color=THEME_WHITE, size=12),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#2e2e2e", borderwidth=1),
        margin=dict(l=40, r=20, t=55, b=40),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#2a2a2a", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#2a2a2a", zeroline=False)
    return fig


# -----------------------------
# Data preparation
# -----------------------------
def standardize_fuel_type(value: str) -> str:
    text = str(value).strip().lower()

    if "hybrid" in text:
        return "Hybrid"
    if "electric" in text or " ev" in f" {text}" or "bev" in text or "battery" in text:
        return "Electric"
    if "hydrogen" in text:
        return "Electric"
    if "diesel" in text and "petrol" not in text and "gas" not in text:
        return "Diesel"
    if "petrol" in text or "gas" in text:
        return "Petrol"
    if "diesel" in text:
        return "Diesel"
    return "Petrol"


def build_brand_tier(brand_price_median: pd.Series) -> Dict[str, str]:
    q1 = brand_price_median.quantile(1 / 3)
    q2 = brand_price_median.quantile(2 / 3)

    tier_map: Dict[str, str] = {}
    for brand, med_price in brand_price_median.items():
        if med_price <= q1:
            tier_map[brand] = "Budget"
        elif med_price <= q2:
            tier_map[brand] = "Mid-range"
        else:
            tier_map[brand] = "Premium"
    return tier_map


@st.cache_data(show_spinner=False)
def load_dataset() -> Tuple[pd.DataFrame, Dict[str, str]]:
    df = pd.read_csv(DATA_PATH).copy()

    rename_map = {
        "Company Names": "brand",
        "Cars Names": "car_model",
        "Engines": "engine_type",
        "CC/Battery Capacity": "cc_or_battery_raw",
        "HorsePower": "horsepower",
        "Total Speed": "top_speed_raw",
        "Performance(0 - 100 )KM/H": "accel_raw",
        "Cars Prices": "price_raw",
        "Fuel Types": "fuel_type_raw",
        "Seats": "seats",
        "Torque": "torque_raw",
        "Engine_CC": "engine_cc",
        "Max_Speed_kmh": "top_speed_kmh",
        "Zero_100_Sec": "accel_0_100_sec",
        "Price_USD": "price_usd",
        "Torque_Nm": "torque_nm",
        "BatteryCapacity": "battery_capacity",
    }
    df = df.rename(columns=rename_map)

    numeric_cols = [
        "horsepower",
        "engine_cc",
        "top_speed_kmh",
        "accel_0_100_sec",
        "price_usd",
        "seats",
        "torque_nm",
        "battery_capacity",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["brand"] = df["brand"].fillna("Unknown").astype(str).str.strip()
    df["fuel_type_raw"] = df["fuel_type_raw"].fillna("Unknown").astype(str)
    df["fuel_type_std"] = df["fuel_type_raw"].apply(standardize_fuel_type)

    df = df[df["price_usd"].notna()].copy()

    brand_price_median = df.groupby("brand")["price_usd"].median().sort_values()
    brand_tier_map = build_brand_tier(brand_price_median)
    df["brand_tier"] = df["brand"].map(brand_tier_map).fillna("Mid-range")

    df["brand_tier"] = pd.Categorical(
        df["brand_tier"],
        categories=["Budget", "Mid-range", "Premium"],
        ordered=True,
    )

    df["log_price"] = np.log1p(df["price_usd"])

    return df, brand_tier_map


# -----------------------------
# Feature diagnostics
# -----------------------------
def compute_vif_table(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    clean = df[features].copy()
    clean = clean.fillna(clean.median(numeric_only=True))

    vif_rows = []
    for col in features:
        y = clean[col].values
        x_cols = [c for c in features if c != col]
        if not x_cols:
            vif_rows.append({"feature": col, "VIF": 1.0})
            continue

        X = clean[x_cols].values
        model = LinearRegression()
        model.fit(X, y)
        r2 = model.score(X, y)

        if r2 >= 0.9999:
            vif = np.inf
        else:
            vif = 1.0 / (1.0 - r2)

        vif_rows.append({"feature": col, "VIF": float(vif)})

    return pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def reduce_features_by_vif(
    df: pd.DataFrame,
    features: List[str],
    threshold: float = 10.0,
    min_features: int = 4,
) -> Tuple[List[str], List[Tuple[str, float]], pd.DataFrame]:
    remaining = features.copy()
    removed: List[Tuple[str, float]] = []

    while len(remaining) > min_features:
        vif_df = compute_vif_table(df, remaining)
        max_row = vif_df.iloc[0]
        max_vif = max_row["VIF"]
        max_feature = max_row["feature"]

        if np.isfinite(max_vif) and max_vif <= threshold:
            break

        remaining.remove(max_feature)
        removed.append((max_feature, float(max_vif)))

    final_vif = compute_vif_table(df, remaining)
    return remaining, removed, final_vif


# -----------------------------
# Modeling utilities
# -----------------------------
def build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_features),
            ("cat", cat_pipe, categorical_features),
        ]
    )
    return preprocessor


def get_model_specs() -> List[Dict]:
    model_specs = [
        {
            "name": "Linear Regression",
            "estimator": LinearRegression(),
            "param_grid": None,
        },
        {
            "name": "Random Forest",
            "estimator": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            "param_grid": {
                "model__n_estimators": [150],
                "model__max_depth": [None, 10],
                "model__min_samples_leaf": [1, 3],
            },
        },
    ]

    if HAS_XGBOOST:
        model_specs.append(
            {
                "name": "XGBoost",
                "estimator": XGBRegressor(
                    objective="reg:squarederror",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_alpha=0.0,
                    reg_lambda=1.0,
                ),
                "param_grid": {
                    "model__n_estimators": [150],
                    "model__max_depth": [3, 5],
                    "model__learning_rate": [0.05, 0.10],
                },
            }
        )
    else:
        model_specs.append(
            {
                "name": "XGBoost (Fallback)",
                "estimator": GradientBoostingRegressor(random_state=RANDOM_STATE),
                "param_grid": {
                    "model__n_estimators": [150],
                    "model__max_depth": [3, 5],
                    "model__learning_rate": [0.05, 0.10],
                },
            }
        )

    return model_specs


def winsorize_train_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: List[str],
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, Dict[str, Tuple[float, float]]]:
    X_train_w = X_train.copy()
    X_test_w = X_test.copy()
    y_train_w = y_train.copy()
    clip_ranges: Dict[str, Tuple[float, float]] = {}

    for col in numeric_features:
        low = X_train_w[col].quantile(lower_q)
        high = X_train_w[col].quantile(upper_q)
        X_train_w[col] = X_train_w[col].clip(low, high)
        X_test_w[col] = X_test_w[col].clip(low, high)
        clip_ranges[col] = (float(low), float(high))

    y_low = y_train_w.quantile(lower_q)
    y_high = y_train_w.quantile(upper_q)
    y_train_w = y_train_w.clip(y_low, y_high)
    clip_ranges[TARGET_COL] = (float(y_low), float(y_high))

    return X_train_w, X_test_w, y_train_w, clip_ranges


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def fit_segment_models(
    segment_name: str,
    segment_df: pd.DataFrame,
    numeric_features: List[str],
    categorical_features: List[str],
) -> Tuple[List[Dict], Dict[Tuple[str, str, str], Dict]]:
    model_features = numeric_features + categorical_features
    X = segment_df[model_features].copy()
    y = segment_df[TARGET_COL].copy()

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_specs = get_model_specs()

    rows: List[Dict] = []
    artifacts: Dict[Tuple[str, str, str], Dict] = {}

    for version in ["Full", "Winsorized"]:
        X_train = X_train_raw.copy()
        X_test = X_test_raw.copy()
        y_train = y_train_raw.copy()
        clip_meta: Dict[str, Tuple[float, float]] = {}

        if version == "Winsorized":
            X_train, X_test, y_train, clip_meta = winsorize_train_test(
                X_train, X_test, y_train, numeric_features
            )

        for spec in model_specs:
            estimator = clone(spec["estimator"])
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                    ("model", estimator),
                ]
            )

            if spec["param_grid"]:
                search = GridSearchCV(
                    estimator=pipeline,
                    param_grid=spec["param_grid"],
                    scoring="neg_root_mean_squared_error",
                    cv=cv,
                    n_jobs=1,
                    verbose=0,
                )
                search.fit(X_train, y_train)
                fitted = search.best_estimator_
                best_params = search.best_params_
                cv_rmse = -float(search.best_score_)
            else:
                fitted = pipeline.fit(X_train, y_train)
                best_params = {"note": "Baseline model"}
                cv_rmse = np.nan

            y_pred = fitted.predict(X_test)
            metrics = evaluate_regression(y_test_raw.values, y_pred)

            row = {
                "segment": segment_name,
                "data_version": version,
                "model": spec["name"],
                "RMSE": metrics["RMSE"],
                "MAE": metrics["MAE"],
                "R2": metrics["R2"],
                "CV_RMSE": cv_rmse,
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                "best_params": best_params,
            }
            rows.append(row)

            key = (segment_name, version, spec["name"])
            artifacts[key] = {
                "fitted_model": fitted,
                "segment": segment_name,
                "version": version,
                "model_name": spec["name"],
                "X_train_model": X_train,
                "X_test_model": X_test,
                "y_test_true": y_test_raw,
                "y_pred": y_pred,
                "features": model_features,
                "numeric_features": numeric_features,
                "categorical_features": categorical_features,
                "best_params": best_params,
                "clip_meta": clip_meta,
            }

    return rows, artifacts


def to_dense(arr):
    if hasattr(arr, "toarray"):
        return arr.toarray()
    return np.asarray(arr)


def build_shap_bundle(model_artifact: Dict, sample_size: int = 220) -> Dict:
    fitted = model_artifact["fitted_model"]
    pre = fitted.named_steps["preprocessor"]
    est = fitted.named_steps["model"]

    X_test = model_artifact["X_test_model"]
    X_train = model_artifact["X_train_model"]

    X_test_trans = to_dense(pre.transform(X_test))
    X_train_trans = to_dense(pre.transform(X_train))
    feature_names = pre.get_feature_names_out()

    n = X_test_trans.shape[0]
    sample_n = min(sample_size, n)
    idx = np.random.RandomState(RANDOM_STATE).choice(np.arange(n), size=sample_n, replace=False)
    X_sample = X_test_trans[idx]

    model_name_lower = model_artifact["model_name"].lower()

    if "linear regression" in model_name_lower:
        background = X_train_trans[: min(120, X_train_trans.shape[0])]
        explainer = shap.LinearExplainer(est, background)
        shap_values = explainer.shap_values(X_sample)
        expected_value = explainer.expected_value
    else:
        explainer = shap.TreeExplainer(est)
        shap_values = explainer.shap_values(X_sample)
        expected_value = explainer.expected_value

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    if isinstance(expected_value, (list, np.ndarray)):
        expected_value = float(np.array(expected_value).reshape(-1)[0])

    return {
        "explainer": explainer,
        "shap_values": np.asarray(shap_values),
        "expected_value": float(expected_value),
        "X_sample": X_sample,
        "feature_names": feature_names,
        "source_model": model_artifact,
    }


def build_single_input_shap(model_artifact: Dict, one_row_df: pd.DataFrame) -> Dict:
    fitted = model_artifact["fitted_model"]
    pre = fitted.named_steps["preprocessor"]
    est = fitted.named_steps["model"]

    X_input_trans = to_dense(pre.transform(one_row_df))
    X_train_trans = to_dense(pre.transform(model_artifact["X_train_model"]))
    feature_names = pre.get_feature_names_out()

    model_name_lower = model_artifact["model_name"].lower()
    if "linear regression" in model_name_lower:
        background = X_train_trans[: min(120, len(X_train_trans))]
        explainer = shap.LinearExplainer(est, background)
        shap_values = explainer.shap_values(X_input_trans)
        expected_value = explainer.expected_value
    else:
        explainer = shap.TreeExplainer(est)
        shap_values = explainer.shap_values(X_input_trans)
        expected_value = explainer.expected_value

    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    if isinstance(expected_value, (list, np.ndarray)):
        expected_value = float(np.array(expected_value).reshape(-1)[0])

    return {
        "values": np.asarray(shap_values)[0],
        "expected_value": float(expected_value),
        "data": X_input_trans[0],
        "feature_names": feature_names,
    }


@st.cache_resource(show_spinner="Training EV and Petrol model sets (Model A: Full, Model B: Winsorized)...")
def build_analysis_bundle(force_retrain: bool = False) -> Dict:
    data_hash = file_md5(DATA_PATH)

    if not force_retrain and MODEL_CACHE_FILE.exists():
        try:
            cached_payload = joblib.load(MODEL_CACHE_FILE)
            cached_meta = cached_payload.get("_meta", {})
            if cached_meta.get("data_hash") == data_hash:
                cached_bundle = cached_payload["bundle"]
                cached_bundle["model_cache_status"] = "loaded_from_disk"
                cached_bundle["model_cache_path"] = str(MODEL_CACHE_FILE)
                cached_bundle["model_cache_saved_at"] = cached_meta.get("saved_at")
                return cached_bundle
        except Exception:
            pass

    df, brand_tier_map = load_dataset()

    numeric_candidates = [
        "horsepower",
        "top_speed_kmh",
        "accel_0_100_sec",
        "engine_cc",
        "battery_capacity",
        "torque_nm",
        "seats",
    ]
    vif_before = compute_vif_table(df, numeric_candidates)
    selected_numeric, removed_vif_features, vif_after = reduce_features_by_vif(
        df, numeric_candidates, threshold=10.0, min_features=4
    )

    categorical_features = ["brand", "brand_tier"]

    electric_df = df[df["fuel_type_std"] == "Electric"].copy()
    petrol_df = df[df["fuel_type_std"] == "Petrol"].copy()

    rows_all: List[Dict] = []
    artifacts_all: Dict[Tuple[str, str, str], Dict] = {}

    for seg_name, seg_df in [("Electric", electric_df), ("Petrol", petrol_df)]:
        if seg_df.shape[0] < 30:
            continue
        seg_rows, seg_artifacts = fit_segment_models(
            seg_name,
            seg_df,
            selected_numeric,
            categorical_features,
        )
        rows_all.extend(seg_rows)
        artifacts_all.update(seg_artifacts)

    results_df = pd.DataFrame(rows_all).sort_values("RMSE", ascending=True).reset_index(drop=True)

    if results_df.empty:
        bundle = {
            "df": df,
            "brand_tier_map": brand_tier_map,
            "selected_numeric": selected_numeric,
            "removed_vif_features": removed_vif_features,
            "vif_before": vif_before,
            "vif_after": vif_after,
            "results_df": results_df,
            "artifacts": artifacts_all,
            "best_key": None,
            "best_shap": None,
        }
        bundle["model_cache_status"] = "trained_no_models"
        bundle["model_cache_path"] = str(MODEL_CACHE_FILE)
        return bundle

    best_row = results_df.iloc[0]
    best_key = (best_row["segment"], best_row["data_version"], best_row["model"])
    best_shap = build_shap_bundle(artifacts_all[best_key])

    bundle = {
        "df": df,
        "brand_tier_map": brand_tier_map,
        "selected_numeric": selected_numeric,
        "removed_vif_features": removed_vif_features,
        "vif_before": vif_before,
        "vif_after": vif_after,
        "results_df": results_df,
        "artifacts": artifacts_all,
        "best_key": best_key,
        "best_shap": best_shap,
    }

    try:
        MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "_meta": {
                    "data_hash": data_hash,
                    "saved_at": datetime.now().isoformat(timespec="seconds"),
                    "xgboost_backend": XGBOOST_BACKEND_NOTE,
                },
                "bundle": bundle,
            },
            MODEL_CACHE_FILE,
            compress=3,
        )
        bundle["model_cache_status"] = "trained_and_saved"
        bundle["model_cache_path"] = str(MODEL_CACHE_FILE)
    except Exception:
        bundle["model_cache_status"] = "trained_not_saved"
        bundle["model_cache_path"] = str(MODEL_CACHE_FILE)

    return bundle


# -----------------------------
# Plot helpers
# -----------------------------
def add_caption(text: str) -> None:
    st.markdown(f"<div class='plot-caption'>{text}</div>", unsafe_allow_html=True)


def fuel_performance_boxplots(df: pd.DataFrame) -> Tuple[go.Figure, go.Figure]:
    box_hp = px.box(
        df,
        x="fuel_type_std",
        y="horsepower",
        color="fuel_type_std",
        category_orders={"fuel_type_std": FUEL_ORDER},
        color_discrete_map=FUEL_COLOR_MAP,
        title="Horsepower Distribution by Standardized Fuel Type",
        points="outliers",
    )
    box_hp = style_plotly(box_hp)
    box_hp.update_layout(showlegend=False)

    box_acc = px.box(
        df,
        x="fuel_type_std",
        y="accel_0_100_sec",
        color="fuel_type_std",
        category_orders={"fuel_type_std": FUEL_ORDER},
        color_discrete_map=FUEL_COLOR_MAP,
        title="0-100 km/h Acceleration by Standardized Fuel Type",
        points="outliers",
    )
    box_acc = style_plotly(box_acc)
    box_acc.update_layout(showlegend=False)

    return box_hp, box_acc


def brand_tier_plots(df: pd.DataFrame) -> Tuple[go.Figure, go.Figure]:
    price_plot = px.box(
        df,
        x="brand_tier",
        y="price_usd",
        color="brand_tier",
        category_orders={"brand_tier": ["Budget", "Mid-range", "Premium"]},
        color_discrete_sequence=["#9da3a4", "#f7a278", THEME_ORANGE],
        log_y=True,
        title="Price Distribution by Brand Tier (log scale)",
        points="outliers",
    )
    price_plot = style_plotly(price_plot)
    price_plot.update_layout(showlegend=False)

    hp_plot = px.box(
        df,
        x="brand_tier",
        y="horsepower",
        color="brand_tier",
        category_orders={"brand_tier": ["Budget", "Mid-range", "Premium"]},
        color_discrete_sequence=["#9da3a4", "#f7a278", THEME_ORANGE],
        title="Horsepower Distribution by Brand Tier",
        points="outliers",
    )
    hp_plot = style_plotly(hp_plot)
    hp_plot.update_layout(showlegend=False)

    return price_plot, hp_plot


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    corr_cols = [
        "price_usd",
        "horsepower",
        "top_speed_kmh",
        "accel_0_100_sec",
        "battery_capacity",
        "engine_cc",
        "torque_nm",
        "seats",
    ]
    corr = df[corr_cols].corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap (Numeric Variables)",
        aspect="auto",
    )
    fig = style_plotly(fig)
    return fig


def vif_bar_plot(vif_df: pd.DataFrame, title: str) -> go.Figure:
    p = vif_df.sort_values("VIF", ascending=True)
    fig = px.bar(
        p,
        x="VIF",
        y="feature",
        orientation="h",
        color="VIF",
        color_continuous_scale=[[0.0, "#2f2f2f"], [0.7, "#f49d74"], [1.0, THEME_ORANGE]],
        title=title,
    )
    fig = style_plotly(fig)
    fig.update_layout(coloraxis_showscale=False)
    return fig


def feature_price_scatter(df: pd.DataFrame, feature: str, label: str) -> go.Figure:
    fig = px.scatter(
        df,
        x=feature,
        y="price_usd",
        color="fuel_type_std",
        color_discrete_map=FUEL_COLOR_MAP,
        log_y=True,
        opacity=0.65,
        title=f"Price vs {label} (log scale)",
        hover_data=["brand", "car_model", "brand_tier", "fuel_type_std"],
    )

    clean = df[[feature, "price_usd"]].dropna()
    if clean.shape[0] >= 10:
        x = clean[feature].values
        y_log = np.log1p(clean["price_usd"].values)
        coef = np.polyfit(x, y_log, 1)
        x_line = np.linspace(np.nanmin(x), np.nanmax(x), 100)
        y_line = np.expm1(coef[0] * x_line + coef[1])

        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="log-price regression line",
                line=dict(color=THEME_ORANGE, width=3),
            )
        )

    fig = style_plotly(fig)
    return fig


def model_rmse_chart(results_df: pd.DataFrame) -> go.Figure:
    plot_df = results_df.copy()
    plot_df["label"] = plot_df["model"] + " | " + plot_df["data_version"]

    fig = px.bar(
        plot_df,
        x="label",
        y="RMSE",
        color="segment",
        barmode="group",
        title="RMSE Comparison by Segment and Data Version",
        color_discrete_map={"Electric": "#6db7ff", "Petrol": THEME_ORANGE},
    )
    fig = style_plotly(fig)
    fig.update_xaxes(tickangle=25)
    return fig


def predicted_vs_actual_plot(artifact: Dict, title: str) -> go.Figure:
    y_true = artifact["y_test_true"].values
    y_pred = artifact["y_pred"]

    min_val = float(min(np.min(y_true), np.min(y_pred)))
    max_val = float(max(np.max(y_true), np.max(y_pred)))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            marker=dict(color=THEME_ORANGE, size=8, opacity=0.65),
            name="Predictions",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            line=dict(color=THEME_WHITE, width=2),
            name="Ideal line",
        )
    )
    fig.update_layout(title=title, xaxis_title="Actual Price", yaxis_title="Predicted Price")
    fig = style_plotly(fig)
    return fig


def shap_summary_plot(shap_bundle: Dict, plot_type: str = "dot"):
    plt.figure(figsize=(10, 5.4), facecolor="#000000")
    shap.summary_plot(
        shap_bundle["shap_values"],
        shap_bundle["X_sample"],
        feature_names=shap_bundle["feature_names"],
        plot_type="bar" if plot_type == "bar" else "dot",
        show=False,
    )

    fig = plt.gcf()
    fig.patch.set_facecolor("#000000")
    for ax in fig.axes:
        ax.set_facecolor("#000000")
        ax.tick_params(colors=THEME_WHITE)
        ax.xaxis.label.set_color(THEME_WHITE)
        ax.yaxis.label.set_color(THEME_WHITE)
        ax.title.set_color(THEME_WHITE)
    plt.tight_layout()
    return fig


def shap_waterfall_plot(values: np.ndarray, base_value: float, data_row: np.ndarray, feature_names: np.ndarray):
    explanation = shap.Explanation(
        values=values,
        base_values=base_value,
        data=data_row,
        feature_names=feature_names,
    )

    plt.figure(figsize=(10, 5.4), facecolor="#000000")
    shap.plots.waterfall(explanation, max_display=12, show=False)

    fig = plt.gcf()
    fig.patch.set_facecolor("#000000")
    for ax in fig.axes:
        ax.set_facecolor("#000000")
        ax.tick_params(colors=THEME_WHITE)
        ax.xaxis.label.set_color(THEME_WHITE)
        ax.yaxis.label.set_color(THEME_WHITE)
        ax.title.set_color(THEME_WHITE)
    plt.tight_layout()
    return fig


# -----------------------------
# UI sections
# -----------------------------
def executive_summary_tab(bundle: Dict) -> None:
    df = bundle["df"]
    results_df = bundle["results_df"]

    st.markdown("### Dataset and Prediction Goal")
    st.markdown(
        "This study uses `cars_clean.csv` with brand, model, engine/battery capacity, horsepower, top speed, acceleration, torque, seating, fuel type, and price fields. "
        "The prediction target is **Price (USD)**. To make comparisons valid, fuel types are standardized into four groups (Petrol, Diesel, Electric, Hybrid), and each brand is assigned a **brand_tier** (Budget, Mid-range, Premium) based on median price terciles."
    )

    st.markdown("### Why This Analysis Matters")
    st.markdown(
        "The 2025 car market spans economy vehicles to ultra-luxury outliers, so naive charts can hide useful patterns. "
        "This dashboard combines robust visuals (log scales) and robust modeling (winsorization) to preserve extreme vehicles while still learning practical pricing relationships for mainstream cars."
    )

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Brands", df["brand"].nunique())
    col3.metric("Models", df["car_model"].nunique())
    col4.metric("Electric Rows", f"{(df['fuel_type_std']=='Electric').sum():,}")
    col5.metric("Petrol Rows", f"{(df['fuel_type_std']=='Petrol').sum():,}")

    st.markdown("<hr class='orange-break'>", unsafe_allow_html=True)

    if results_df.empty:
        st.warning("Not enough records to train EV/Petrol model sets.")
        return

    best_row = results_df.iloc[0]
    st.markdown(
        f"""
        <div class='f1-card'>
        <b>Top Model:</b> {best_row['model']} ({best_row['segment']} | {best_row['data_version']})<br>
        <b>RMSE:</b> {best_row['RMSE']:,.0f} &nbsp;&nbsp; <b>MAE:</b> {best_row['MAE']:,.0f} &nbsp;&nbsp; <b>R2:</b> {best_row['R2']:.3f}<br>
        <b>XGBoost backend:</b> {XGBOOST_BACKEND_NOTE}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Key Insights")
    st.markdown(
        "Fuel type and brand tier materially shift both performance and price distributions. "
        "Horsepower, top speed, and torque have strong directional relationships with price, while acceleration time has an inverse relationship. "
        "High multicollinearity among performance variables is handled with VIF-based feature filtering before model fitting."
    )


def descriptive_analytics_tab(bundle: Dict) -> None:
    df = bundle["df"]

    st.markdown("### Fuel Type Performance Comparison")
    hp_box, acc_box = fuel_performance_boxplots(df)

    c1, c2 = st.columns(2)
    c1.plotly_chart(hp_box, use_container_width=True)
    c1_markdown = (
        "Horsepower varies significantly by standardized fuel type, with electric and hybrid groups showing broad high-performance ranges. "
        "The boxplot keeps all valid records, including premium outliers, so spread differences are structural rather than data errors. "
        "This confirms fuel architecture is linked to performance positioning in the market."
    )
    c1.markdown(f"<div class='plot-caption'>{c1_markdown}</div>", unsafe_allow_html=True)

    c2.plotly_chart(acc_box, use_container_width=True)
    c2_markdown = (
        "Acceleration distributions show clear separation: lower 0-100 times are concentrated in higher-performance fuel groups. "
        "Outliers are retained intentionally because they are real hyper-performance vehicles. "
        "This makes the acceleration profile directly useful for pricing and segment benchmarking."
    )
    c2.markdown(f"<div class='plot-caption'>{c2_markdown}</div>", unsafe_allow_html=True)

    st.markdown("<hr class='orange-break'>", unsafe_allow_html=True)

    st.markdown("### Brand Tier Structural Analysis")
    tier_price_fig, tier_hp_fig = brand_tier_plots(df)

    c3, c4 = st.columns(2)
    c3.plotly_chart(tier_price_fig, use_container_width=True)
    c3.markdown(
        "<div class='plot-caption'>Price is displayed in log scale to avoid flattening non-luxury segments while preserving ultra-luxury points. "
        "Premium brands have higher medians and wider upper tails, indicating both structural premium effects and extreme halo products. "
        "This tiering feature captures brand position more robustly than one-hot brand alone.</div>",
        unsafe_allow_html=True,
    )

    c4.plotly_chart(tier_hp_fig, use_container_width=True)
    c4.markdown(
        "<div class='plot-caption'>Horsepower shifts upward from Budget to Premium tiers, showing strong mechanical differentiation across market positioning. "
        "The tier perspective also reduces noise from individual brand-level anomalies. "
        "Together, these distributions justify including `brand_tier` in the predictive feature set.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<hr class='orange-break'>", unsafe_allow_html=True)

    st.markdown("### Correlation and Multicollinearity")
    heat = correlation_heatmap(df)
    st.plotly_chart(heat, use_container_width=True)
    add_caption(
        "The heatmap highlights expected links such as horsepower-top_speed and horsepower-torque. "
        "Because these relationships can inflate coefficient variance, VIF diagnostics are applied before model training. "
        "This avoids unstable linear estimates and improves model reliability."
    )

    v1, v2 = st.columns(2)
    v1.plotly_chart(vif_bar_plot(bundle["vif_before"], "VIF Before Feature Filtering"), use_container_width=True)
    v2.plotly_chart(vif_bar_plot(bundle["vif_after"], "VIF After Feature Filtering"), use_container_width=True)

    removed_items = bundle["removed_vif_features"]
    if removed_items:
        removed_text = ", ".join([f"{f} (VIF={v:.1f})" for f, v in removed_items])
    else:
        removed_text = "No features removed (all VIF values already acceptable)."

    add_caption(
        f"Features with excessive multicollinearity are removed prior to modeling. Removed set: {removed_text}. "
        f"Retained numeric features: {', '.join(bundle['selected_numeric'])}. "
        "This step is applied before both full-data and winsorized model versions."
    )

    st.markdown("<hr class='orange-break'>", unsafe_allow_html=True)

    st.markdown("### Feature Impact on Price (Fuel-Colored, Log-Price Axis)")
    feature_specs = [
        ("horsepower", "Horsepower"),
        ("top_speed_kmh", "Top Speed (km/h)"),
        ("accel_0_100_sec", "0-100 km/h Time (sec)"),
        ("battery_capacity", "Battery Capacity"),
        ("torque_nm", "Torque (Nm)"),
        ("seats", "Seats"),
    ]

    for i in range(0, len(feature_specs), 2):
        cols = st.columns(2)
        for j in range(2):
            if i + j < len(feature_specs):
                f, lbl = feature_specs[i + j]
                fig = feature_price_scatter(df, f, lbl)
                cols[j].plotly_chart(fig, use_container_width=True)

    add_caption(
        "All scatterplots use log-price scaling and an overlaid regression line fitted on log(price), which preserves meaningful structure despite extreme luxury outliers. "
        "This approach avoids deleting valid vehicles while preventing them from dominating the visual narrative. "
        "Fuel coloring reveals where performance-price relationships vary by powertrain strategy."
    )


def model_performance_tab(bundle: Dict) -> None:
    results_df = bundle["results_df"]
    artifacts = bundle["artifacts"]

    if results_df.empty:
        st.warning("No model results available.")
        return

    st.markdown("### EV and Petrol Model Results (5-Fold CV, random_state=42)")

    ev_df = results_df[results_df["segment"] == "Electric"].copy()
    petrol_df = results_df[results_df["segment"] == "Petrol"].copy()

    def format_table(df_in: pd.DataFrame) -> pd.DataFrame:
        t = df_in[["data_version", "model", "RMSE", "MAE", "R2", "CV_RMSE", "n_train", "n_test"]].copy()
        t["RMSE"] = t["RMSE"].map(lambda x: f"{x:,.0f}")
        t["MAE"] = t["MAE"].map(lambda x: f"{x:,.0f}")
        t["R2"] = t["R2"].map(lambda x: f"{x:.3f}")
        t["CV_RMSE"] = t["CV_RMSE"].map(lambda x: "-" if pd.isna(x) else f"{x:,.0f}")
        return t

    c1, c2 = st.columns(2)
    c1.markdown("#### Electric Vehicles")
    c1.dataframe(format_table(ev_df), use_container_width=True)

    c2.markdown("#### Petrol Vehicles")
    c2.dataframe(format_table(petrol_df), use_container_width=True)

    st.plotly_chart(model_rmse_chart(results_df), use_container_width=True)

    add_caption(
        "Model A uses full data, while Model B uses winsorized training targets/features (1st/99th percentiles) to reduce instability from extreme values without dropping rows. "
        "Comparing both versions clarifies whether robust capping improves generalization on each fuel segment. "
        "Metrics shown are RMSE, MAE, and R2 on the held-out 30% test split."
    )

    st.markdown("### Predicted vs Actual (Best per Segment)")
    best_ev = ev_df.sort_values("RMSE").iloc[0] if not ev_df.empty else None
    best_pet = petrol_df.sort_values("RMSE").iloc[0] if not petrol_df.empty else None

    cols = st.columns(2)
    if best_ev is not None:
        key_ev = (best_ev["segment"], best_ev["data_version"], best_ev["model"])
        fig_ev = predicted_vs_actual_plot(
            artifacts[key_ev],
            f"EV Best: {best_ev['model']} ({best_ev['data_version']})",
        )
        cols[0].plotly_chart(fig_ev, use_container_width=True)

    if best_pet is not None:
        key_pet = (best_pet["segment"], best_pet["data_version"], best_pet["model"])
        fig_pet = predicted_vs_actual_plot(
            artifacts[key_pet],
            f"Petrol Best: {best_pet['model']} ({best_pet['data_version']})",
        )
        cols[1].plotly_chart(fig_pet, use_container_width=True)

    st.markdown("#### Best Hyperparameters")
    hp_rows = []
    for _, r in results_df.iterrows():
        hp_rows.append(
            {
                "Segment": r["segment"],
                "Version": r["data_version"],
                "Model": r["model"],
                "Best Params": " | ".join([f"{k}: {v}" for k, v in r["best_params"].items()]),
            }
        )
    st.dataframe(pd.DataFrame(hp_rows), use_container_width=True)


def explainability_prediction_tab(bundle: Dict) -> None:
    results_df = bundle["results_df"]
    artifacts = bundle["artifacts"]
    df = bundle["df"]

    if results_df.empty or bundle["best_shap"] is None:
        st.warning("No SHAP artifacts available.")
        return

    best_row = results_df.iloc[0]
    best_shap = bundle["best_shap"]

    st.markdown(
        f"### SHAP on Best Model: {best_row['model']} ({best_row['segment']} | {best_row['data_version']})"
    )

    fig_sum = shap_summary_plot(best_shap, plot_type="dot")
    st.pyplot(fig_sum, use_container_width=True)
    plt.close(fig_sum)

    fig_bar = shap_summary_plot(best_shap, plot_type="bar")
    st.pyplot(fig_bar, use_container_width=True)
    plt.close(fig_bar)

    add_caption(
        "The SHAP summary (beeswarm) shows both feature importance and direction of impact across observations. "
        "The SHAP bar chart ranks global importance using mean absolute contribution magnitude. "
        "Features near the top are the primary pricing drivers in the best-performing segment model."
    )

    st.markdown("#### SHAP Waterfall for One Prediction")
    max_idx = best_shap["shap_values"].shape[0] - 1
    sample_idx = st.slider("Select test sample index", min_value=0, max_value=max_idx, value=0)

    wf = shap_waterfall_plot(
        values=best_shap["shap_values"][sample_idx],
        base_value=best_shap["expected_value"],
        data_row=best_shap["X_sample"][sample_idx],
        feature_names=best_shap["feature_names"],
    )
    st.pyplot(wf, use_container_width=True)
    plt.close(wf)
    st.markdown("<hr class='orange-break'>", unsafe_allow_html=True)
    st.markdown("### Interactive Prediction")

    seg_options = sorted(results_df["segment"].unique().tolist())
    selected_segment = st.selectbox("Fuel Type Segment", seg_options)

    ver_options = sorted(results_df[results_df["segment"] == selected_segment]["data_version"].unique().tolist())
    selected_version = st.selectbox("Model Version", ver_options)

    model_options = sorted(
        results_df[
            (results_df["segment"] == selected_segment)
            & (results_df["data_version"] == selected_version)
        ]["model"].unique().tolist()
    )
    selected_model_name = st.selectbox("Model", model_options)

    model_key = (selected_segment, selected_version, selected_model_name)
    selected_artifact = artifacts[model_key]

    subset = df[df["fuel_type_std"] == selected_segment].copy()

    numeric_features = selected_artifact["numeric_features"]
    categorical_features = selected_artifact["categorical_features"]
    model_features = selected_artifact["features"]

    st.markdown("#### Input Features")
    in_col1, in_col2, in_col3 = st.columns(3)

    brand_options = sorted(subset["brand"].dropna().unique().tolist())
    selected_brand = in_col1.selectbox("Brand", brand_options)
    inferred_tier = df.loc[df["brand"] == selected_brand, "brand_tier"].mode()
    default_tier = inferred_tier.iloc[0] if not inferred_tier.empty else "Mid-range"
    selected_tier = in_col1.selectbox("Brand Tier", ["Budget", "Mid-range", "Premium"], index=["Budget", "Mid-range", "Premium"].index(default_tier))

    input_values = {}
    for idx, feature in enumerate(numeric_features):
        col = [in_col1, in_col2, in_col3][idx % 3]
        series = subset[feature].dropna()
        min_v = float(series.min()) if not series.empty else 0.0
        max_v = float(series.max()) if not series.empty else 1.0
        med_v = float(series.median()) if not series.empty else (min_v + max_v) / 2

        if feature == "accel_0_100_sec":
            val = col.slider(feature, min_value=min_v, max_value=max_v, value=med_v, step=0.1)
        elif feature == "seats":
            val = col.slider(feature, min_value=int(min_v), max_value=int(max_v), value=int(round(med_v)))
        else:
            val = col.slider(feature, min_value=min_v, max_value=max_v, value=med_v)
        input_values[feature] = val

    input_row = {**input_values, "brand": selected_brand, "brand_tier": selected_tier}
    input_df = pd.DataFrame([input_row])[model_features]

    pred_price = float(selected_artifact["fitted_model"].predict(input_df)[0])

    st.markdown(
        f"""
        <div class='f1-card'>
            <b>Predicted Price (USD):</b><br>
            <span style='font-size:30px; color:{THEME_ORANGE}; font-weight:800;'>${pred_price:,.0f}</span><br>
            Model: {selected_model_name} | Segment: {selected_segment} | Version: {selected_version}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Generate SHAP Waterfall for This Custom Input"):
        try:
            one_shap = build_single_input_shap(selected_artifact, input_df)
            custom_wf = shap_waterfall_plot(
                values=one_shap["values"],
                base_value=one_shap["expected_value"],
                data_row=one_shap["data"],
                feature_names=one_shap["feature_names"],
            )
            st.pyplot(custom_wf, use_container_width=True)
            plt.close(custom_wf)
        except Exception as exc:
            st.error(f"Unable to compute custom SHAP waterfall for selected model: {exc}")


# -----------------------------
# Main app
# -----------------------------
def main() -> None:
    apply_theme()

    with st.sidebar:
        st.markdown("### Model Cache")
        st.caption(f"Cache file: `{MODEL_CACHE_FILE}`")
        force_retrain = st.button("Retrain Models Now")
        if force_retrain:
            build_analysis_bundle.clear()

    bundle = build_analysis_bundle(force_retrain=force_retrain)

    with st.sidebar:
        cache_status = bundle.get("model_cache_status", "")
        if cache_status == "loaded_from_disk":
            st.success("Loaded trained models from disk.")
            saved_at = bundle.get("model_cache_saved_at")
            if saved_at:
                st.caption(f"Saved at: {saved_at}")
        elif cache_status == "trained_and_saved":
            st.info("Models retrained and saved to disk.")
        elif cache_status == "trained_not_saved":
            st.warning("Models retrained, but save to disk failed.")
        elif cache_status == "trained_no_models":
            st.warning("No model bundle saved (insufficient data).")

    st.markdown(
        """
        <div class='hero-wrap'>
            <div class='hero-grid'>
                <div>
                    <h1 class='hero-title'>POWER, PERFORMANCE, AND PRICE - A 2025 CAR MARKET STUDY</h1>
                    <div class='hero-sub'>Formula-1 themed dashboard for robust descriptive analytics, segmented price modeling, and SHAP explainability.</div>
                </div>
                <div class='carbon-box'></div>
            </div>
        </div>
        <hr class='orange-break'>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Tab 1 - Executive Summary",
            "Tab 2 - Descriptive Analytics",
            "Tab 3 - Model Performance",
            "Tab 4 - Explainability & Interactive Prediction",
        ]
    )

    with tab1:
        executive_summary_tab(bundle)

    with tab2:
        descriptive_analytics_tab(bundle)

    with tab3:
        model_performance_tab(bundle)

    with tab4:
        explainability_prediction_tab(bundle)


if __name__ == "__main__":
    main()
