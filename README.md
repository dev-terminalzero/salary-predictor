# XGBoost Salary Prediction & MLOps Pipeline (`salary-predictor`)

**Live demo:** [API docs](https://salary-predictor-6c83.onrender.com/docs) (free tier, first request can take about a minute)

[![CI Pipeline](https://github.com/dev-terminalzero/salary-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/dev-terminalzero/salary-predictor/actions/workflows/ci.yml)
[![Tests Passing](https://img.shields.io/badge/Pytest-22%20Passing-emerald?style=flat-square)](https://github.com/dev-terminalzero/salary-predictor)
[![Governance](https://img.shields.io/badge/Governance-PMBOK%20%2F%20IEEE%20WBS-blue?style=flat-square)](docs/WBS.md)

Production-ready MLOps pipeline serving an XGBoost Regressor model ($9,903.15 MAE, 0.9131 R², deduplicated data) via FastAPI and Docker, featuring Pydantic v2 input validation and real `shap.TreeExplainer` feature attribution exports.

---

## Core API Endpoints
- `GET /` — Web page for trying the model

- `GET /health` — Microservice health status & timestamp
- `GET /model/info` — XGBoost model metrics ($9,903 MAE, 0.9131 R²)
- `POST /predict` — Salary prediction inference (<500ms SLA)
- `POST /explain` — Raw SHAP feature attribution JSON
- `POST /explain/html` — Rendered SHAP waterfall visualization HTML

---

## Quickstart & Testing

Requires Python 3.11+.

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
uvicorn main:app --reload --port 8000
```

---

## Governance

- WBS Governance: Formally documented under PMBOK/IEEE standards in docs/WBS.md.
- Maintainer: Earl John Plaza (`dev-terminalzero`)
