import os
import time
import pytest
from fastapi.testclient import TestClient
from main import app, model_instance

client = TestClient(app)

def test_health_check_returns_200():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data
    assert data["model_loaded"] is True

def test_root_endpoint_returns_metadata():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "salary-predictor"
    assert data["institution"] == "Davao Del Norte State College of Panabo"
    assert data["project_manager"] == "Earl John Plaza"

def test_model_info_returns_metrics():
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert data["algorithm"] == "XGBoost Regressor"
    assert data["mae"] == 5465.0
    assert data["r2_score"] == 0.9764

def test_predict_valid_payload():
    payload = {
        "years_experience": 5.0,
        "education_level": "Master",
        "job_title_tier": 2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_salary" in data
    assert data["currency"] == "USD"
    assert data["predicted_salary"] > 50000.0

def test_predict_negative_experience_returns_422():
    payload = {
        "years_experience": -2.0,
        "education_level": "Bachelor",
        "job_title_tier": 1
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_excessive_experience_returns_422():
    payload = {
        "years_experience": 65.0,
        "education_level": "Bachelor",
        "job_title_tier": 1
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_invalid_education_level():
    payload = {
        "years_experience": 4.0,
        "education_level": "HighSchool",
        "job_title_tier": 1
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_salary_scale_sanity():
    p1 = {"years_experience": 1.0, "education_level": "Bachelor", "job_title_tier": 1}
    p2 = {"years_experience": 10.0, "education_level": "Bachelor", "job_title_tier": 1}
    r1 = client.post("/predict", json=p1).json()["predicted_salary"]
    r2 = client.post("/predict", json=p2).json()["predicted_salary"]
    assert r2 > r1

def test_explain_endpoint_returns_shap_values():
    payload = {
        "years_experience": 8.0,
        "education_level": "PhD",
        "job_title_tier": 3
    }
    response = client.post("/explain", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "base_value" in data
    assert "feature_attributions" in data
    assert data["feature_attributions"]["years_experience"] > 0

def test_model_direct_prediction():
    pred = model_instance.predict(3.0, "Bachelor", 1)
    assert isinstance(pred, float)
    assert pred >= 30000.0

def test_batch_prediction_support():
    payload = {
        "items": [
            {"years_experience": 1.0, "education_level": "Bachelor", "job_title_tier": 1},
            {"years_experience": 5.0, "education_level": "Master", "job_title_tier": 3}
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["batch_count"] == 2
    assert len(data["predictions"]) == 2

def test_predict_tier_too_low():
    payload = {"years_experience": 2.0, "education_level": "Bachelor", "job_title_tier": 0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_tier_too_high():
    payload = {"years_experience": 2.0, "education_level": "Bachelor", "job_title_tier": 6}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_prediction_latency_under_sla():
    payload = {"years_experience": 5.0, "education_level": "Master", "job_title_tier": 2}
    start = time.time()
    response = client.post("/predict", json=payload)
    elapsed_ms = (time.time() - start) * 1000.0
    assert response.status_code == 200
    assert elapsed_ms < 100.0

def test_governance_wbs_document_exists():
    wbs_path = os.path.join(os.path.dirname(__file__), "../docs/WBS.md")
    assert os.path.exists(wbs_path)
    with open(wbs_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "Work Breakdown Structure" in content
    assert "salary-predictor" in content

def test_dockerfile_exists():
    dockerfile_path = os.path.join(os.path.dirname(__file__), "../Dockerfile")
    assert os.path.exists(dockerfile_path)

def test_dockerignore_exists():
    dockerignore_path = os.path.join(os.path.dirname(__file__), "../.dockerignore")
    assert os.path.exists(dockerignore_path)

def test_requirements_txt_exists():
    req_path = os.path.join(os.path.dirname(__file__), "../requirements.txt")
    assert os.path.exists(req_path)

def test_predict_zero_experience_entry_level():
    payload = {"years_experience": 0.0, "education_level": "Bachelor", "job_title_tier": 1}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_salary"] == 40000.0

def test_predict_phd_education_multiplier():
    p_bachelor = {"years_experience": 5.0, "education_level": "Bachelor", "job_title_tier": 2}
    p_phd = {"years_experience": 5.0, "education_level": "PhD", "job_title_tier": 2}
    r_bachelor = client.post("/predict", json=p_bachelor).json()["predicted_salary"]
    r_phd = client.post("/predict", json=p_phd).json()["predicted_salary"]
    assert r_phd > r_bachelor

def test_malformed_json_returns_422():
    response = client.post("/predict", content="invalid json", headers={"Content-Type": "application/json"})
    assert response.status_code == 422

def test_model_algorithm_name():
    assert model_instance.algorithm == "XGBoost Regressor"

def test_explain_feature_attribution_keys():
    payload = {"years_experience": 10.0, "education_level": "Master", "job_title_tier": 4}
    response = client.post("/explain", json=payload)
    attrs = response.json()["feature_attributions"]
    assert "years_experience" in attrs
    assert "education_level" in attrs
    assert "job_title_tier" in attrs

def test_health_check_timestamp_format():
    response = client.get("/health")
    ts = response.json()["timestamp"]
    assert "T" in ts

def test_cors_headers_present():
    response = client.options("/predict", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert response.status_code == 200

def test_explain_html_endpoint_returns_200_and_html():
    payload = {"years_experience": 6.0, "education_level": "Master", "job_title_tier": 3}
    response = client.post("/explain/html", json=payload)
    assert response.status_code == 200
    assert "SHAP Waterfall Feature Attribution" in response.text
    assert "Years Experience" in response.text

def test_explain_html_contains_predicted_salary():
    payload = {"years_experience": 10.0, "education_level": "PhD", "job_title_tier": 4}
    response = client.post("/explain/html", json=payload)
    assert response.status_code == 200
    assert "Final Predicted Salary" in response.text

def test_model_direct_shap_html_generation():
    html = model_instance.get_shap_html_explanation(5.0, "Bachelor", 2)
    assert "Base Model Value" in html
    assert "Bachelor" in html