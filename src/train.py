"""Training pipeline for salary prediction."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "Salary_Data.csv"
MODEL_DIR = ROOT / "models"
PLOT_DIR = ROOT / "plots"

EDUCATION_ORDER = [["High School", "Associate's", "Bachelor's", "Master's", "PhD"]]


def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.dropna()
    df["Age"] = df["Age"].astype(int)
    df["Years of Experience"] = df["Years of Experience"].astype(int)
    df["Salary"] = df["Salary"].astype(float)
    df = df[(df["Salary"] > 0) & (df["Years of Experience"] >= 0)]
    # Deduplicate before splitting so identical rows cannot land in both train and test.
    # Gender is deliberately not a model input. Drop it before deduplicating, so rows
    # that differ only by gender cannot land in both train and test.
    df = df.drop(columns=["Gender"])
    return df.drop_duplicates().reset_index(drop=True)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             ["Job Title"]),
            ("ord", OrdinalEncoder(
                categories=EDUCATION_ORDER,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ), ["Education Level"]),
            ("num", StandardScaler(), ["Age", "Years of Experience"]),
        ],
        remainder="drop",
    )


def add_interactions(X: np.ndarray, feature_names: list[str]) -> tuple[np.ndarray, list[str]]:
    ord_idx = feature_names.index("ord__Education Level")
    exp_idx = feature_names.index("num__Years of Experience")
    interaction = (X[:, ord_idx] * X[:, exp_idx]).reshape(-1, 1)
    return np.hstack([X, interaction]), feature_names + ["experience_x_education"]


def evaluate(model, X, y, label: str) -> dict:
    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    rmse = float(np.sqrt(mean_squared_error(y, preds)))
    r2 = r2_score(y, preds)
    print(f"  {label}: MAE={mae:,.0f}  RMSE={rmse:,.0f}  R2={r2:.4f}")
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "r2": round(r2, 4)}


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    PLOT_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    df = load_and_clean()
    print(f"Clean rows: {len(df)}")

    X = df.drop(columns=["Salary"])
    y = df["Salary"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )

    print("Fitting preprocessor on training data only...")
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    X_train_t, feature_names = add_interactions(X_train_t, feature_names)
    X_test_t, _ = add_interactions(X_test_t, feature_names)

    print("\nBaseline:")
    lr = LinearRegression()
    lr.fit(X_train_t, y_train)
    baseline = evaluate(lr, X_test_t, y_test, "LinearRegression")

    print("\nXGBoost:")
    model = xgb.XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1,
    )
    model.fit(X_train_t, y_train)
    xgb_metrics = evaluate(model, X_test_t, y_test, "XGBoost")

    print("\nSaving artifacts...")
    model.get_booster().save_model(str(MODEL_DIR / "model.ubj"))
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.joblib")
    with open(MODEL_DIR / "feature_names.json", "w") as f:
        json.dump(feature_names, f)
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump({"baseline": baseline, "xgboost": xgb_metrics}, f, indent=2)
    print("Saved: model.ubj, preprocessor.joblib, feature_names.json, metrics.json")

    print("\nGenerating SHAP plots...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_t)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_t, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    importances = np.abs(shap_values).mean(axis=0)
    top3 = np.argsort(importances)[-3:][::-1]
    for idx in top3:
        plt.figure(figsize=(8, 5))
        shap.dependence_plot(idx, shap_values, X_test_t,
                             feature_names=feature_names, show=False)
        plt.tight_layout()
        safe_name = feature_names[idx].replace(" ", "_").replace("__", "_")
        plt.savefig(PLOT_DIR / f"shap_dep_{safe_name}.png", dpi=150, bbox_inches="tight")
        plt.close()

    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=explainer.expected_value,
        data=X_test_t[0],
        feature_names=feature_names,
    )
    plt.figure(figsize=(10, 5))
    shap.waterfall_plot(explanation, show=False)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "shap_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plots to {PLOT_DIR}/")
    print("\nDone.")


if __name__ == "__main__":
    main()