# salary-predictor

ML salary prediction with SHAP explainability and a FastAPI serving endpoint.

## Problem

Salary negotiation is asymmetric. Employers have market data; candidates have anecdotes. Public salary surveys are broad and lagging. A model that predicts salary from observable features (experience, education, role) and explains why a specific prediction was made gives candidates a data point they did not have before.

This project builds that pipeline end-to-end: data cleaning, feature engineering, XGBoost training, SHAP explainability, and a production-style FastAPI endpoint.

## Architecture

**Stack:** Python 3.14, scikit-learn 1.9, XGBoost 2.1, SHAP 0.54, FastAPI 0.143, Pydantic v2, pytest 8.4.

**Training pipeline** (`src/train.py`):
1. Load and clean 6,704-row Kaggle dataset (6 rows dropped for missing values).
2. Fit a `ColumnTransformer` on the training split only — one-hot encoding for Gender and Job Title, ordinal encoding for Education Level, standard scaling for Age and Experience. No data leakage.
3. Add an interaction feature (Experience x Education) to capture the compounding effect of credentials over time.
4. Train a Linear Regression baseline and an XGBoost regressor. Compare on MAE, RMSE, R-squared.
5. Save the model as XGBoost native `.ubj` (no pickle deserialization risk) and the preprocessor as joblib.
6. Generate SHAP summary, dependence, and waterfall plots.

**Serving layer** (`src/api.py` + `src/inference.py`):
- Model and preprocessor loaded once at startup via FastAPI lifespan hook. No per-request deserialization.
- Route handlers are thin (under 15 lines). All encoding and inference logic lives in `inference.py`.
- Input validation via Pydantic v2 with bounded ranges (age 18-80, experience 0-60, enumerated education levels).
- Each prediction returns the salary estimate plus the top 3 SHAP factors explaining the result.

**Results:**

| Model | MAE | RMSE | R-squared |
|---|---|---|---|
| Linear Regression | 14,102 | 19,406 | 0.8679 |
| XGBoost | 5,465 | 8,198 | 0.9764 |

## Trade-offs and Limitations

- **Small dataset.** 6,704 rows is enough to demonstrate the pipeline but not enough for production reliability. The model will not generalize to industries, geographies, or roles absent from the training data.
- **No temporal dimension.** The dataset has no date column. Salary trends, inflation, and market shifts are invisible to the model.
- **Job Title is high-cardinality.** One-hot encoding ~50 job titles creates a wide sparse matrix. New titles at inference time fall into the `handle_unknown="ignore"` bucket and contribute zero signal.
- **Point estimate only.** The model returns a single salary number. A quantile regression (P10/P50/P90) would be more honest about uncertainty. Deferred to a future version.
- **No hyperparameter search.** XGBoost parameters were set manually based on dataset size. A proper Optuna or GridSearchCV sweep would likely improve metrics marginally.
- **SHAP explanations are local.** The top-3 factors explain a single prediction, not the model's global behavior. The summary plot in `plots/shap_summary.png` covers the global view.

## Quick Start

    git clone https://github.com/earljohn-spec/salary-predictor.git
    cd salary-predictor
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python src/train.py
    uvicorn src.api:app --reload

The API will be available at http://127.0.0.1:8000. Interactive docs at http://127.0.0.1:8000/docs.

Example prediction:

    curl -X POST http://127.0.0.1:8000/predict \
      -H "Content-Type: application/json" \
      -d '{"Age": 30, "Gender": "Male", "Education Level": "PhD", "Job Title": "Software Engineer", "Years of Experience": 5}'

Response:

    {"predicted_salary": 113287.55, "top_factors": [
      {"feature": "num__Years of Experience", "impact": -18668.25},
      {"feature": "ord__Education Level", "impact": 15884.12},
      {"feature": "cat__Job Title_Software Engineer", "impact": 15041.86}
    ]}

## Layout

    data/raw/
      Salary_Data.csv        # Kaggle dataset (mohithsairamreddy/salary-data, CC0)
    models/
      model.ubj              # XGBoost native format (no pickle)
      preprocessor.joblib    # Fitted ColumnTransformer
      feature_names.json     # Feature name list for SHAP
      metrics.json           # Baseline vs XGBoost evaluation
    src/
      train.py               # Training pipeline
      inference.py           # Prediction and SHAP module
      api.py                 # FastAPI application
    tests/
      test_salary.py         # 15 tests (unit + integration)
    plots/
      shap_summary.png       # Global feature importance
      shap_dep_*.png         # Top 3 dependence plots
      shap_waterfall.png     # Individual prediction breakdown
    requirements.txt         # Pinned dependencies

## Development

    pytest -v                  # Run full test suite (15 tests)
    uvicorn src.api:app        # Start API server
    python src/train.py        # Retrain model and regenerate plots

## Testing

15 pytest tests covering:

- Data pipeline: loading, cleaning, type coercion, preprocessor shape (4 tests)
- Inference module: model loading, prediction output, SHAP factors, monotonicity (4 tests)
- API integration: health check, predict endpoint, validation rejections (7 tests)

## Dataset

Source: https://www.kaggle.com/datasets/mohithsairamreddy/salary-data
Rows: 6,704 (6,698 after cleaning)
Columns: Age, Gender, Education Level, Job Title, Years of Experience, Salary
License: CC0 (public domain)