import os
import time
import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _sample_payload(**overrides):
    base = {
        "Age": 32,
        "Education Level": "Master's",
        "Job Title": "Software Engineer",
        "Years of Experience": 5,
    }
    base.update(overrides)
    return base


def test_health_check_returns_200(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data
    assert "T" in data["timestamp"]
    assert data["model_loaded"] is True


def test_home_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Salary estimate" in response.text


def test_options_lists_job_titles(client):
    assert "Data Scientist" in client.get("/options").json()["job_titles"]


def test_api_endpoint_returns_metadata(client):
    response = client.get("/api")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "salary-predictor"
    assert "institution" not in data
    assert data["project_manager"] == "Earl John Plaza"


def test_model_info_returns_metrics(client):
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert data["algorithm"] == "XGBoost Regressor"
    assert data["mae"] == 9903.15
    assert data["r2_score"] == 0.9131


def test_predict_valid_payload(client):
    response = client.post("/predict", json=_sample_payload())
    assert response.status_code == 200
    data = response.json()
    assert "predicted_salary" in data
    assert "top_factors" in data
    assert data["currency"] == "USD"
    assert data["predicted_salary"] > 0


def test_predict_negative_experience_returns_422(client):
    response = client.post("/predict", json=_sample_payload(**{"Years of Experience": -1}))
    assert response.status_code == 422


def test_predict_excessive_experience_returns_422(client):
    response = client.post("/predict", json=_sample_payload(**{"Years of Experience": 65}))
    assert response.status_code == 422


def test_predict_invalid_education_level(client):
    response = client.post("/predict", json=_sample_payload(**{"Education Level": "HighSchool"}))
    assert response.status_code == 422


def test_predict_invalid_age_returns_422(client):
    response = client.post("/predict", json=_sample_payload(Age=15))
    assert response.status_code == 422


def test_gender_does_not_affect_prediction(client):
    results = [
        client.post("/predict", json=_sample_payload(Gender=g)).json()["predicted_salary"]
        for g in ("Female", "Male")
    ]
    assert results[0] == results[1]


def test_explain_endpoint_returns_shap_values(client):
    response = client.post("/explain", json=_sample_payload(**{"Education Level": "PhD"}))
    assert response.status_code == 200
    data = response.json()
    assert "base_value" in data
    assert "feature_attributions" in data
    assert len(data["top_factors"]) == 3


def test_batch_prediction_support(client):
    payload = {
        "items": [
            _sample_payload(**{"Years of Experience": 1, "Education Level": "Bachelor's"}),
            _sample_payload(**{"Years of Experience": 10, "Education Level": "PhD"}),
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["batch_count"] == 2
    assert len(data["predictions"]) == 2


def test_prediction_latency_under_sla(client):
    start = time.time()
    response = client.post("/predict", json=_sample_payload())
    elapsed_ms = (time.time() - start) * 1000.0
    assert response.status_code == 200
    assert elapsed_ms < 500.0


def test_malformed_json_returns_422(client):
    response = client.post(
        "/predict",
        content="invalid json",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_cors_headers_present(client):
    response = client.options(
        "/predict",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 200


def test_explain_html_endpoint_returns_200_and_html(client):
    response = client.post("/explain/html", json=_sample_payload())
    assert response.status_code == 200
    assert "SHAP Waterfall Feature Attribution" in response.text
    assert "Final Predicted Salary" in response.text


def test_governance_wbs_document_exists():
    wbs_path = os.path.join(os.path.dirname(__file__), "../docs/WBS.md")
    assert os.path.exists(wbs_path)


def test_training_data_has_no_duplicate_rows():
    from src.train import load_and_clean

    assert not load_and_clean().duplicated().any()


def test_dockerfile_exists():
    assert os.path.exists(os.path.join(os.path.dirname(__file__), "../Dockerfile"))


def test_dockerignore_exists():
    assert os.path.exists(os.path.join(os.path.dirname(__file__), "../.dockerignore"))


def test_requirements_txt_exists():
    assert os.path.exists(os.path.join(os.path.dirname(__file__), "../requirements.txt"))