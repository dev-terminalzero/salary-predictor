# salary-predictor

ML salary prediction engine with SHAP explainability and a FastAPI serving endpoint.

## Problem Statement

Salary negotiation is inherently asymmetric. Employers hold structured internal market data, whereas job candidates rely on anecdotal or aggregate figures. Public salary surveys are broad, lagging, and fail to account for individual combinations of credentials, experience, and role.

A predictive model that estimates compensation from observable features (*experience, education, job title, age*) while explicitly surfacing **why** a specific prediction was made gives candidates a data-driven baseline during compensation reviews.

This project delivers an end-to-end Machine Learning and API pipeline:
1. Automated data cleaning and feature engineering.
2. Leakage-free preprocessing and cross-evaluated model training.
3. Native Universal Binary JSON (`.ubj`) model serialization (eliminating Python `pickle` deserialization vulnerabilities).
4. Local SHAP factor attribution for individual predictions.
5. Production-style FastAPI REST service with Pydantic v2 request validation.

---

## Architecture & Pipeline

### Tech Stack
* **Language & Runtime:** Python 3.14
* **Machine Learning:** XGBoost 2.1, scikit-learn 1.9, SHAP 0.54, Pandas, NumPy
* **API & Serving:** FastAPI 0.143, Pydantic v2, Uvicorn
* **Testing:** pytest 8.4

### Training Pipeline (`src/train.py`)
1. **Data Ingestion & Cleaning:** Loads 6,704 records from the Kaggle dataset; drops 6 incomplete rows missing critical target/feature values.
2. **Leakage-Free Preprocessing:** Fits a `ColumnTransformer` strictly on the training split:
   - **One-Hot Encoding**: `Gender` and high-cardinality `Job Title` (`handle_unknown="ignore"`).
   - **Ordinal Encoding**: `Education Level` (*High School < Bachelor's < Master's < PhD*).
   - **Standard Scaling**: `Age` and `Years of Experience`.
3. **Feature Engineering:** Computes an interaction term (`Years of Experience × Education Level`) to model compounding return on higher education over a career trajectory.
4. **Model Comparison:** Trains an OLS Linear Regression baseline alongside a tuned XGBoost Regressor.
5. **Serialization:** Exports the trained XGBoost model in native `.ubj` format and the fitted `ColumnTransformer` via `joblib`.
6. **Interpretability Generation:** Computes SHAP summary, dependence, and waterfall attribution plots.

### Serving Layer (`src/api.py` + `src/inference.py`)
- **Lifespan Initialization:** Preprocessor and XGBoost model assets load once into memory during FastAPI startup, eliminating per-request deserialization overhead.
- **Decoupled Architecture:** Route handlers remain thin (`< 15 lines`); encoding, matrix transformation, and SHAP calculations are isolated inside `inference.py`.
- **Validation:** Pydantic v2 models enforce strict type bounds (*Age: 18–80*, *Years of Experience: 0–60*, enumerated education ranks).
- **Explainable Payload:** Every prediction returns the estimated salary alongside the top 3 SHAP feature contributions explaining the individual output.

---

## Model Performance

Evaluated on an independent holdout test set:

| Model | MAE (USD) | RMSE (USD) | R² Score |
| :--- | :---: | :---: | :---: |
| **Linear Regression Baseline** | $14,102 | $19,406 | 0.8679 |
| **XGBoost Regressor** | **$5,465** | **$8,198** | **0.9764** |

---

## Trade-offs and Limitations

1. **Dataset Scale & Coverage:** The 6,704-row sample is sufficient for pipeline demonstration but insufficient for multi-regional production deployment. Unseen job titles at inference time fall into the OHE default bucket (`0` contribution).
2. **Absence of Temporal Data:** The dataset lacks temporal timestamps; inflation, macroeconomic shifts, and tech-sector market adjustments are outside the model's feature space.
3. **High-Cardinality Job Titles:** One-hot encoding ~50 job titles generates a wide, sparse feature matrix.
4. **Point Estimates:** Outputs a deterministic point estimate ($). A quantile regression model ($P_{10} / P_{50} / P_{90}$) would better reflect market salary distributions.
5. **Local vs. Global SHAP Interpretability:** The top 3 factors returned by the API explain individual inference decisions locally. Global model behavior is captured in `plots/shap_summary.png`.

---

## Quick Start

### 1. Clone & Setup Environment

```powershell
git clone https://github.com/earljohn-spec/salary-predictor.git
cd salary-predictor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
### 2. Train Pipeline & Start Server

```powershell
python src/train.py
uvicorn src.api:app --reload
```

The API will be operational at http://127.0.0.1:8000.
Interactive Swagger documentation is available at http://127.0.0.1:8000/docs.

### 3. Sample Inference Request

```powershell
curl -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  -d '{"Age": 30, "Gender": "Male", "Education Level": "PhD", "Job Title": "Software Engineer", "Years of Experience": 5}'
```

Sample API Response:

```json
{
  "predicted_salary": 113287.55,
  "top_factors": [
    {
      "feature": "num__Years of Experience",
      "impact": -18668.25
    },
    {
      "feature": "ord__Education Level",
      "impact": 15884.12
    },
    {
      "feature": "cat__Job Title_Software Engineer",
      "impact": 15041.86
    }
  ]
}
```

---

Directory Layout

salary-predictor/
├── data/
│   └── raw/
│       └── Salary_Data.csv        # Kaggle dataset (mohithsairamreddy/salary-data, CC0)
├── models/
│   ├── model.ubj              # Native XGBoost binary model (no pickle)
│   ├── preprocessor.joblib    # Fitted ColumnTransformer pipeline
│   ├── feature_names.json     # Encoded feature ordering for SHAP
│   └── metrics.json           # Evaluation metrics (MAE, RMSE, R²)
├── src/
│   ├── train.py               # Feature processing & training pipeline
│   ├── inference.py           # Model loading & SHAP explanation engine
│   └── api.py                 # FastAPI application & route definitions
├── tests/
│   └── test_salary.py         # Test suite (unit + integration)
├── plots/
│   ├── shap_summary.png       # Global feature importance summary
│   ├── shap_dep_*.png         # Top feature dependence plots
│   └── shap_waterfall.png     # Individual prediction SHAP breakdown
└── requirements.txt           # Pinned production dependencies

---

Testing & Quality Assurance

Execute the test suite (15 unit and integration tests covering preprocessing, inference monotonicity, input validation, and route handling):

```powershell
pytest -v
```

Dataset Provenance

- Source: Kaggle - Salary Data
- Record Count: 6,704 rows (6,698 post-cleaning)
- License: CC0 Public Domain


---

### Command to Write directly to file (Optional)
If you are inside the `salary-predictor` folder in PowerShell, you can run this block to overwrite `README.md` directly:

```powershell
$path = "D:\Coding Projects\salary-predictor\README.md"
[System.IO.File]::WriteAllText($path, (Get-Clipboard), (New-Object System.Text.UTF8Encoding $false))
```
