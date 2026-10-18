"""Test suite for salary predictor."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.inference import SalaryPredictor
from src.train import build_preprocessor, add_interactions, load_and_clean

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"


# --- Fixtures ---

@pytest.fixture(scope="module")
def predictor():
    return SalaryPredictor()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def sample_features():
    return {
        "Age": 35,
        "Gender": "Female",
        "Education Level": "Master's",
        "Job Title": "Data Analyst",
        "Years of Experience": 8,
    }


@pytest.fixture(scope="module")
def sample_payload():
    return {
        "Age": 35,
        "Gender": "Female",
        "Education Level": "Master's",
        "Job Title": "Data Analyst",
        "Years of Experience": 8,
    }


# --- Unit: Data Pipeline ---

def test_load_and_clean_shape():
    df = load_and_clean()
    assert len(df) > 6000
    assert "Salary" in df.columns
    assert df["Salary"].min() > 0


def test_load_and_clean_types():
    df = load_and_clean()
    assert df["Age"].dtype in (np.int32, np.int64, int)
    assert df["Years of Experience"].dtype in (np.int32, np.int64, int)


def test_preprocessor_output_shape():
    df = load_and_clean()
    X = df.drop(columns=["Salary"])
    preprocessor = build_preprocessor()
    X_t = preprocessor.fit_transform(X)
    assert X_t.shape[0] == len(X)
    assert X_t.shape[1] > 5  # one-hot expansion


def test_add_interactions_adds_column():
    df = load_and_clean()
    X = df.drop(columns=["Salary"])
    preprocessor = build_preprocessor()
    X_t = preprocessor.fit_transform(X)
    names = preprocessor.get_feature_names_out().tolist()
    X_t2, names2 = add_interactions(X_t, names)
    assert X_t2.shape[1] == X_t.shape[1] + 1
    assert "experience_x_education" in names2


# --- Unit: Inference ---

def test_predictor_loads(predictor):
    assert predictor.model is not None
    assert predictor.preprocessor is not None
    assert len(predictor.feature_names) > 5


def test_predict_returns_salary(predictor, sample_features):
    result = predictor.predict(sample_features)
    assert "predicted_salary" in result
    assert result["predicted_salary"] > 0


def test_predict_returns_factors(predictor, sample_features):
    result = predictor.predict(sample_features)
    assert "top_factors" in result
    assert len(result["top_factors"]) == 3
    for f in result["top_factors"]:
        assert "feature" in f
        assert "impact" in f


def test_higher_experience_higher_salary(predictor):
    low = predictor.predict({
        "Age": 25, "Gender": "Male",
        "Education Level": "High School",
        "Job Title": "Data Analyst",
        "Years of Experience": 1,
    })
    high = predictor.predict({
        "Age": 45, "Gender": "Male",
        "Education Level": "PhD",
        "Job Title": "Data Analyst",
        "Years of Experience": 20,
    })
    assert high["predicted_salary"] > low["predicted_salary"]


# --- Integration: API ---

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_endpoint(client, sample_payload):
    r = client.post("/predict", json=sample_payload)
    assert r.status_code == 200
    data = r.json()
    assert data["predicted_salary"] > 0
    assert len(data["top_factors"]) == 3


def test_predict_rejects_missing_field(client):
    r = client.post("/predict", json={"Age": 30})
    assert r.status_code == 422


def test_predict_rejects_invalid_gender(client, sample_payload):
    sample_payload["Gender"] = "Unknown"
    r = client.post("/predict", json=sample_payload)
    assert r.status_code == 422


def test_predict_rejects_negative_experience(client, sample_payload):
    sample_payload["Years of Experience"] = -5
    r = client.post("/predict", json=sample_payload)
    assert r.status_code == 422


def test_predict_rejects_age_too_low(client, sample_payload):
    sample_payload["Age"] = 10
    r = client.post("/predict", json=sample_payload)
    assert r.status_code == 422


def test_predict_rejects_age_too_high(client, sample_payload):
    sample_payload["Age"] = 120
    r = client.post("/predict", json=sample_payload)
    assert r.status_code == 422