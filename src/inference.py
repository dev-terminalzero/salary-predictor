"""Inference module — loaded once at API startup."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"


class SalaryPredictor:
    def __init__(self):
        self.model = xgb.Booster()
        self.model.load_model(str(MODEL_DIR / "model.ubj"))
        self.preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
        with open(MODEL_DIR / "feature_names.json") as f:
            self.feature_names = json.load(f)
        self.explainer = shap.TreeExplainer(self.model)

    def _transform(self, features: dict) -> np.ndarray:
        df = pd.DataFrame([features])
        X_t = self.preprocessor.transform(df)
        ord_idx = self.feature_names.index("ord__Education Level")
        exp_idx = self.feature_names.index("num__Years of Experience")
        interaction = (X_t[:, ord_idx] * X_t[:, exp_idx]).reshape(-1, 1)
        return np.hstack([X_t, interaction])

    def predict(self, features: dict) -> dict:
        X_t = self._transform(features)
        dm = xgb.DMatrix(X_t, feature_names=self.feature_names)
        prediction = float(self.model.predict(dm)[0])
        sv = self.explainer.shap_values(X_t)[0]
        top_indices = np.argsort(np.abs(sv))[-3:][::-1]
        explanations = [
            {"feature": self.feature_names[i], "impact": round(float(sv[i]), 2)}
            for i in top_indices
        ]
        return {
            "predicted_salary": round(prediction, 2),
            "top_factors": explanations,
        }