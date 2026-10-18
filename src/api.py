"""FastAPI application for salary prediction."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference import SalaryPredictor

predictor: SalaryPredictor | None = None
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = SalaryPredictor()
    yield


app = FastAPI(title="Salary Predictor", lifespan=lifespan)


class SalaryInput(BaseModel):
    Age: int = Field(ge=18, le=80)
    Gender: str = Field(pattern="^(Male|Female|Other)$")
    Education_Level: str = Field(
        alias="Education Level",
        pattern="^(High School|Associate's|Bachelor's|Master's|PhD)$",
    )
    Job_Title: str = Field(alias="Job Title", min_length=1, max_length=100)
    Years_of_Experience: int = Field(alias="Years of Experience", ge=0, le=60)

    model_config = {"populate_by_name": True}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(input: SalaryInput):
    try:
        features = {
            "Age": input.Age,
            "Gender": input.Gender,
            "Education Level": input.Education_Level,
            "Job Title": input.Job_Title,
            "Years of Experience": input.Years_of_Experience,
        }
        return predictor.predict(features)
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Internal prediction error")