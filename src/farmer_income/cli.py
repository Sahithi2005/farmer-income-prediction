"""python -m farmer_income.cli --csv data/farmers.csv     |     python -m farmer_income.cli --demo"""
import argparse, json
import pandas as pd
from farmer_income import data, model

ap = argparse.ArgumentParser()
ap.add_argument("--csv"); ap.add_argument("--demo", action="store_true")
a = ap.parse_args()
if not (a.csv or a.demo):
    ap.error("provide --csv <file> or --demo")
df = data.make_synthetic() if a.demo else pd.read_csv(a.csv)
missing = set(data.SCHEMA) - set(df.columns)
if missing:
    ap.error(f"CSV is missing columns: {sorted(missing)}")
print(json.dumps(model.run(df)[0], indent=2))
