# Farmer Income Prediction (L&T Finance Pearl Anniversary Challenge)

XGBoost regression pipeline that estimates farmer income from agricultural, environmental and socio-economic
features, evaluated with MAPE.

> **Data note:** the challenge dataset is not public, so it is **not included**. This repo contains the full,
> tested pipeline and a synthetic-data generator so it can be run end to end. Metrics from the synthetic data are
> *not* challenge results. The competition result (Top 15, 25.3% MAPE) came from the real data during the
> EazilyDone internship and is not reproducible from this repo.

## Pipeline
median imputation for missing numerics -> one-hot encoding for categoricals -> engineered features (irrigated acres,
debt per acre, income potential) -> `XGBRegressor` -> 5-fold CV MAPE + held-out MAPE/MAE/R^2.
If `xgboost` is not installed the code falls back to scikit-learn's `HistGradientBoostingRegressor` with a warning.

## Run
```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m farmer_income.cli --demo                       # synthetic data
python -m farmer_income.cli --csv data/farmers.csv       # your data; needs the columns in farmer_income/data.py (SCHEMA)
python -m unittest discover -s tests -v
```

## Dataset
Source, size and download steps: [`data/README.md`](data/README.md).
