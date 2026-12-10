import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from farmer_income import data, model  # noqa: E402


class FarmerTest(unittest.TestCase):
    def test_synthetic_has_schema_and_missing_values(self):
        df = data.make_synthetic(500)
        self.assertEqual(set(df.columns), set(data.SCHEMA))
        self.assertGreater(df.isna().sum().sum(), 0)

    def test_engineered_features(self):
        df = model.engineer(data.make_synthetic(50).fillna(1))
        self.assertTrue((df["irrigated_acres"] <= df["land_holding_acres"] + 1e-9).all())

    def test_pipeline_learns_signal(self):
        with tempfile.TemporaryDirectory() as t:
            rep, pipe = model.run(data.make_synthetic(3000), out_dir=t)
            self.assertLess(rep["test_mape_pct"], 35)
            self.assertGreater(rep["test_r2"], 0.5)
            self.assertTrue((Path(t) / "model.joblib").exists())

    def test_zero_income_rows_dropped(self):
        df = data.make_synthetic(300); df.loc[:9, data.TARGET] = 0
        with tempfile.TemporaryDirectory() as t:
            rep, _ = model.run(df, out_dir=t)
            self.assertEqual(rep["rows"], 290)


if __name__ == "__main__":
    unittest.main()
