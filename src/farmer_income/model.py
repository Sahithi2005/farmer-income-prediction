"""Preprocessing + gradient-boosted regression (XGBoost, with scikit-learn fallback) evaluated by MAPE."""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from farmer_income import data

ROOT = Path(__file__).resolve().parents[2]


def make_regressor(seed=42):
    try:
        from xgboost import XGBRegressor
        return "xgboost", XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                                       colsample_bytree=0.8, random_state=seed, n_jobs=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        warnings.warn("xgboost not installed - falling back to sklearn HistGradientBoostingRegressor")
        return "sklearn-hist-gb", HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=seed)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["irrigated_acres"] = df["land_holding_acres"] * df["irrigated_share"]
    df["debt_per_acre"] = df["loan_outstanding"] / df["land_holding_acres"].clip(lower=0.1)
    df["income_potential"] = df["land_holding_acres"] * df["soil_quality_index"]
    return df


ENGINEERED = ["irrigated_acres", "debt_per_acre", "income_potential"]


def build_pipeline(seed=42):
    name, reg = make_regressor(seed)
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), data.NUMERIC + ENGINEERED),
        ("cat", OneHotEncoder(handle_unknown="ignore"), data.CATEGORICAL)])
    return name, Pipeline([("prep", pre), ("reg", reg)])


def run(df, out_dir=ROOT / "outputs", seed=42):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = df.dropna(subset=[data.TARGET])
    df = df[df[data.TARGET] > 0]          # MAPE is undefined at 0 income
    df = engineer(df)
    X, y = df[data.NUMERIC + ENGINEERED + data.CATEGORICAL], df[data.TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)

    backend, pipe = build_pipeline(seed)
    cv_mape = -cross_val_score(pipe, X_tr, y_tr, cv=KFold(5, shuffle=True, random_state=seed),
                               scoring="neg_mean_absolute_percentage_error").mean()
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    report = {"backend": backend, "rows": int(len(df)),
              "cv_mape_pct_train": round(100 * float(cv_mape), 2),
              "test_mape_pct": round(100 * mean_absolute_percentage_error(y_te, pred), 2),
              "test_mae": round(float(mean_absolute_error(y_te, pred)), 0),
              "test_r2": round(float(r2_score(y_te, pred)), 4)}
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    joblib.dump(pipe, out_dir / "model.joblib")
    return report, pipe
