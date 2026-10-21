# XGBoost Salary Prediction & MLOps Pipeline (`salary-predictor`)

[![CI Pipeline](https://github.com/earljohn-spec/salary-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/earljohn-spec/salary-predictor/actions/workflows/ci.yml)
[![Tests Passing](https://img.shields.io/badge/Pytest-28%20Passing-emerald?style=flat-square)](https://github.com/earljohn-spec/salary-predictor)
[![Governance](https://img.shields.io/badge/Governance-PMBOK%20%2F%20IEEE%20WBS-blue?style=flat-square)](docs/WBS.md)
[![Institution](https://img.shields.io/badge/Institution-DNSC%20Panabo-amber?style=flat-square)](https://github.com/earljohn-spec)

Production-ready MLOps pipeline serving an XGBoost Regressor model ($5,465 MAE) via FastAPI and Docker, featuring Pydantic v2 input sanitization and SHAP feature attribution HTML exports.

---

## Core API Endpoints
- `GET /health` — Microservice health status & timestamp
- `GET /model/info` — XGBoost model metrics ($5,465 MAE, 0.9764 R²)
- `POST /predict` — Salary prediction inference (<100ms SLA)
- `POST /explain` — Raw SHAP feature attribution JSON
- `POST /explain/html` — Rendered SHAP waterfall visualization HTML

---

## Quickstart & Testing

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
uvicorn main:app --reload --port 8000

---

## Governance & Institution

- WBS Governance: Formally documented under PMBOK/IEEE standards in docs/WBS.md.
- Institution: Davao Del Norte State College of Panabo (BSIT 3rd Year)
- Role Authority: IT Project Manager (earljohn-spec)