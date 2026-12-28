"""FastAPI application for real XGBoost + SHAP salary prediction."""
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.inference import SalaryPredictor

logger = logging.getLogger(__name__)
predictor: Optional[SalaryPredictor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = SalaryPredictor()
    yield
    predictor = None


app = FastAPI(
    title="Salary Predictor API",
    description="MLOps Inference & Explainability Engine for Tech Salary Forecasting",
    version="2.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    Age: int = Field(ge=18, le=80)
    Gender: str = Field(pattern="^(Male|Female|Other)$")
    Education_Level: str = Field(
        alias="Education Level",
        pattern="^(High School|Associate's|Bachelor's|Master's|PhD)$",
    )
    Job_Title: str = Field(alias="Job Title", min_length=1, max_length=100)
    Years_of_Experience: int = Field(alias="Years of Experience", ge=0, le=60)

    model_config = {"populate_by_name": True}


class BatchPredictionRequest(BaseModel):
    items: List[PredictionRequest]


def _require_predictor() -> SalaryPredictor:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return predictor


def _to_features(request: PredictionRequest) -> dict:
    return {
        "Age": request.Age,
        "Gender": request.Gender,
        "Education Level": request.Education_Level,
        "Job Title": request.Job_Title,
        "Years of Experience": request.Years_of_Experience,
    }


INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX_HTML)


@app.get("/api")
def service_metadata():
    return {
        "service": "salary-predictor",
        "version": "2.2.0",
        "status": "operational",
        "project_manager": "Earl John Plaza",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_loaded": predictor is not None,
    }


@app.get("/model/info")
def model_info():
    p = _require_predictor()
    return {
        "algorithm": p.algorithm,
        "mae": p.metrics["mae"],
        "rmse": p.metrics["rmse"],
        "r2_score": p.metrics["r2_score"],
        "baseline_mae": p.metrics["baseline_mae"],
        "framework": "XGBoost + SHAP + FastAPI + Pydantic v2",
    }


@app.get("/options")
def options():
    encoder = _require_predictor().preprocessor.named_transformers_["cat"]
    job_titles = encoder.categories_[1]
    return {"job_titles": [str(title) for title in job_titles]}


@app.post("/predict")
def predict_salary(request: PredictionRequest):
    p = _require_predictor()
    try:
        result = p.predict(_to_features(request))
        return {
            **result,
            "currency": "USD",
            "input": request.model_dump(by_alias=True),
        }
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Internal prediction error")


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest):
    p = _require_predictor()
    results = []
    for item in request.items:
        pred = p.predict(_to_features(item))
        results.append({**pred, "input": item.model_dump(by_alias=True)})
    return {"batch_count": len(results), "predictions": results}


@app.post("/explain")
def explain_prediction(request: PredictionRequest):
    p = _require_predictor()
    return p.explain(_to_features(request))


@app.post("/explain/html", response_class=HTMLResponse)
def explain_prediction_html(request: PredictionRequest):
    p = _require_predictor()
    return HTMLResponse(content=p.explain_html(_to_features(request)), status_code=200)