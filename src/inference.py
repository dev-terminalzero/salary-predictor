"""Inference module — loaded once at API startup."""
import html
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"


def load_metrics() -> Dict[str, Any]:
    with open(MODEL_DIR / "metrics.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "mae": round(float(data["xgboost"]["mae"]), 2),
        "rmse": round(float(data["xgboost"]["rmse"]), 2),
        "r2_score": float(data["xgboost"]["r2"]),
        "baseline_mae": round(float(data["baseline"]["mae"]), 2),
    }


class SalaryPredictor:
    def __init__(self):
        self.algorithm = "XGBoost Regressor"
        self.metrics = load_metrics()
        self.model = xgb.Booster()
        self.model.load_model(str(MODEL_DIR / "model.ubj"))
        self.preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
        with open(MODEL_DIR / "feature_names.json", "r", encoding="utf-8") as f:
            self.feature_names = json.load(f)
        self.explainer = shap.TreeExplainer(self.model)

    def _transform(self, features: dict) -> np.ndarray:
        df = pd.DataFrame([features])
        X_t = self.preprocessor.transform(df)
        ord_idx = self.feature_names.index("ord__Education Level")
        exp_idx = self.feature_names.index("num__Years of Experience")
        interaction = (X_t[:, ord_idx] * X_t[:, exp_idx]).reshape(-1, 1)
        return np.hstack([X_t, interaction])

    def predict(self, features: dict) -> Dict[str, Any]:
        X_t = self._transform(features)
        dm = xgb.DMatrix(X_t, feature_names=self.feature_names)
        prediction = float(self.model.predict(dm)[0])
        sv = self.explainer.shap_values(X_t)[0]
        top_indices = np.argsort(np.abs(sv))[-3:][::-1]
        explanations: List[Dict[str, Any]] = [
            {"feature": self.feature_names[i], "impact": round(float(sv[i]), 2)}
            for i in top_indices
        ]
        return {
            "predicted_salary": round(prediction, 2),
            "top_factors": explanations,
        }

    def explain(self, features: dict) -> Dict[str, Any]:
        result = self.predict(features)
        base_value = float(np.atleast_1d(self.explainer.expected_value)[0])
        return {
            "base_value": round(base_value, 2),
            "predicted_salary": result["predicted_salary"],
            "feature_attributions": {
                item["feature"]: item["impact"] for item in result["top_factors"]
            },
            "top_factors": result["top_factors"],
        }

    def explain_html(self, features: dict) -> str:
        shap_data = self.explain(features)
        base = shap_data["base_value"]
        pred = shap_data["predicted_salary"]
        items_html = "\n".join(
            f'<li style="margin: 8px 0; padding: 10px; background: #f0fdf4; border-left: 4px solid #10b981; border-radius: 4px;">'
            f'<strong>{html.escape(str(item["feature"]))}</strong>: {item["impact"]:+,.2f}</li>'
            for item in shap_data["top_factors"]
        )
        return f"""
        <div style="font-family: system-ui, sans-serif; max-width: 600px; padding: 20px; border: 1px solid #e2e8f0; border-radius: 8px; background-color: #ffffff;">
            <h3 style="margin-top:0; color: #0f172a;">SHAP Waterfall Feature Attribution</h3>
            <p style="color: #64748b; font-size: 14px;">Base Model Value: <strong>${base:,.2f}</strong></p>
            <ul style="list-style: none; padding-left: 0;">
                {items_html}
            </ul>
            <p style="font-size: 16px; color: #059669; margin-bottom: 0;"><strong>Final Predicted Salary: ${pred:,.2f}</strong></p>
        </div>
        """