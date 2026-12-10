"""Data for the farmer-income regression task.

The L&T Finance challenge data is proprietary and NOT included. Put your own CSV in data/ with a numeric
`annual_income` target (see SCHEMA for the columns the pipeline expects), or use `make_synthetic()`
to try the full pipeline end to end.
"""
import numpy as np
import pandas as pd

TARGET = "annual_income"
NUMERIC = ["land_holding_acres", "annual_rainfall_mm", "irrigated_share", "household_size",
           "education_years", "loan_outstanding", "market_distance_km", "soil_quality_index"]
CATEGORICAL = ["state", "primary_crop", "has_livestock"]
SCHEMA = NUMERIC + CATEGORICAL + [TARGET]


def make_synthetic(n=6000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    state = rng.choice(["MH", "UP", "KA", "TN", "RJ", "MP"], n)
    crop = rng.choice(["paddy", "wheat", "cotton", "sugarcane", "pulses"], n)
    land = np.round(rng.lognormal(0.7, 0.8, n), 2)
    rain = rng.normal(900, 250, n).clip(250, 2000)
    irr = rng.beta(2, 3, n)
    soil = rng.normal(5, 1.5, n).clip(1, 10)
    live = rng.choice(["yes", "no"], n, p=[0.45, 0.55])
    crop_mult = pd.Series(crop).map({"paddy": 1.0, "wheat": 1.05, "cotton": 1.2, "sugarcane": 1.5, "pulses": 0.8}).values
    income = (30000 + 42000 * land * crop_mult * (0.5 + irr) * (soil / 5) * (rain / 900) ** 0.5
              + 25000 * (live == "yes")) * rng.lognormal(0, 0.18, n)
    df = pd.DataFrame({
        "land_holding_acres": land, "annual_rainfall_mm": rain.round(0), "irrigated_share": irr.round(3),
        "household_size": rng.integers(2, 10, n), "education_years": rng.integers(0, 16, n),
        "loan_outstanding": (rng.exponential(40000, n) * (rng.random(n) < 0.6)).round(0),
        "market_distance_km": rng.gamma(2, 6, n).round(1), "soil_quality_index": soil.round(2),
        "state": state, "primary_crop": crop, "has_livestock": live, TARGET: income.round(0)})
    for col in ("annual_rainfall_mm", "soil_quality_index", "market_distance_km"):   # realistic missingness
        df.loc[rng.random(n) < 0.07, col] = np.nan
    return df
