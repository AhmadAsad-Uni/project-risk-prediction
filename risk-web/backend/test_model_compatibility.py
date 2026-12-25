"""Regression check on the known test split, not independent validation."""
import unittest
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]

class ModelCompatibilityTest(unittest.TestCase):
    def test_known_split_metrics(self):
        raw = pd.read_csv(ROOT / "data" / "project_risk_raw_dataset.csv")
        clean = pd.read_csv(ROOT / "data" / "df_clean1.csv")
        X = clean.drop(columns=["Risk_Level"])
        y = clean["Risk_Level"]
        self.assertTrue(y.equals(raw["Risk_Level"].isin(["High", "Critical"]).astype(int)))
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=raw["Risk_Level"])
        model = joblib.load(ROOT / "models" / "models-new" / "xgboost.joblib")
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        self.assertEqual(len(y_test), 1200)
        self.assertAlmostEqual(accuracy_score(y_test, pred), 0.8941666667, places=6)
        self.assertAlmostEqual(precision_score(y_test, pred, average="macro"), 0.893218395, places=6)
        self.assertAlmostEqual(recall_score(y_test, pred, average="macro"), 0.892804516, places=6)
        self.assertAlmostEqual(f1_score(y_test, pred, average="macro"), 0.893005704, places=6)
        self.assertAlmostEqual(roc_auc_score(y_test, prob), 0.966237314, places=6)