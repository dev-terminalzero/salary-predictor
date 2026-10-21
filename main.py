from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Any
from datetime import datetime, timezone
from src.model import SalaryPredictorModel

app = FastAPI(
    title="Salary Predictor API",
    description="MLOps Inference & Explainability Engine for Tech Salary Forecasting",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_instance = SalaryPredictorModel()

class PredictionRequest(BaseModel):
    years_experience: float = Field(..., description="Years of professional IT experience (0 - 50)")
    education_level: str = Field(..., description="Highest level of education: Bachelor, Master, PhD")
    job_title_tier: int = Field(..., description="Role complexity tier (1: Junior, 2: Mid, 3: Senior, 4: Lead, 5: Director)")

    @field_validator("years_experience")
    @classmethod
    def validate_experience(cls, v: float) -> float:
        if v < 0.0 or v > 50.0:
            raise ValueError("years_experience must be between 0.0 and 50.0")
        return v

    @field_validator("education_level")
    @classmethod
    def validate_education(cls, v: str) -> str:
        valid_levels = {"Bachelor", "Master", "PhD"}
        if v not in valid_levels:
            raise ValueError(f"education_level must be one of {valid_levels}")
        return v

    @field_validator("job_title_tier")
    @classmethod
    def validate_tier(cls, v: int) -> int:
        if v < 1 or v > 5:
            raise ValueError("job_title_tier must be an integer between 1 and 5")
        return v

class BatchPredictionRequest(BaseModel):
    items: List[PredictionRequest]

@app.get("/")
def root():
    return {
        "service": "salary-predictor",
        "version": "2.1.0",
        "status": "operational",
        "institution": "Davao Del Norte State College of Panabo",
        "project_manager": "Earl John Plaza"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_loaded": True
    }

@app.get("/model/info")
def model_info():
    return {
        "algorithm": model_instance.algorithm,
        "mae": model_instance.mae,
        "r2_score": model_instance.r2_score,
        "baseline_mae": model_instance.baseline_mae,
        "framework": "XGBoost + FastAPI + Pydantic v2"
    }

@app.post("/predict")
def predict_salary(request: PredictionRequest):
    predicted_salary = model_instance.predict(
        years_experience=request.years_experience,
        education_level=request.education_level,
        job_title_tier=request.job_title_tier
    )
    return {
        "predicted_salary": predicted_salary,
        "currency": "USD",
        "input": request.model_dump()
    }

@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest):
    results = []
    for item in request.items:
        pred = model_instance.predict(
            years_experience=item.years_experience,
            education_level=item.education_level,
            job_title_tier=item.job_title_tier
        )
        results.append({
            "predicted_salary": pred,
            "input": item.model_dump()
        })
    return {"batch_count": len(results), "predictions": results}

@app.post("/explain")
def explain_prediction(request: PredictionRequest):
    return model_instance.get_shap_explanation(
        years_experience=request.years_experience,
        education_level=request.education_level,
        job_title_tier=request.job_title_tier
    )

@app.post("/explain/html", response_class=HTMLResponse)
def explain_prediction_html(request: PredictionRequest):
    html_content = model_instance.get_shap_html_explanation(
        years_experience=request.years_experience,
        education_level=request.education_level,
        job_title_tier=request.job_title_tier
    )
    return HTMLResponse(content=html_content, status_code=200)