# Work Breakdown Structure (WBS)

**Project:** XGBoost Salary Prediction & MLOps Pipeline (`salary-predictor`)  
**IT Project Manager:** Earl John Plaza  
**Institution:** Davao Del Norte State College of Panabo (BSIT 3rd Year)  
**Governance Standard:** PMBOK / IEEE Systems Engineering Standard  

---

## 1.0 salary-predictor

### 1.1 Project Governance & Scope Management (PM: Earl John Plaza)
- **1.1.1 Project Charter & Scope Baseline:** Define ML forecasting parameters ($5,465 MAE target), SLA latency (<100ms), and API serving endpoints.
- **1.1.2 RACI Matrix & Governance Rules:** Define PM (Accountable), AI Architect, DevOps Lead, AppSec Engineer, and SRE Lead responsibilities.
- **1.1.3 Work Breakdown Structure (WBS):** Decompose MLOps pipeline, model serialization, containerization, and automated Pytest suite.
- **1.1.4 Quality Gate & Release Governance:** Enforce 100% deterministic test execution and zero CVE container image standards.

### 1.2 MLOps & AI System Architecture (Director of Data Science & AI)
- **1.2.1 XGBoost Model Specification:** Train and calibrate XGBoost Regressor against baseline metrics ($14,102 MAE vs $5,465 MAE).
- **1.2.2 SHAP Explainability Engine:** Implement feature attribution calculation for years of experience, education, and role tier.
- **1.2.3 Binary Model Serialization:** Guarantee model loading stability and schema backwards compatibility.

### 1.3 FastAPI Microservice & Container Runtime (VP of Cloud Infrastructure & DevOps)
- **1.3.1 OpenAPI / FastAPI Web Layer:** Implement `GET /`, `GET /health`, `POST /predict`, `POST /predict/batch`, and `POST /explain`.
- **1.3.2 Docker Containerization:** Write minimal Python 3.11-slim `Dockerfile` and `.dockerignore` for production deployment.
- **1.3.3 CORS & Middleware Configuration:** Secure cross-origin resource access for frontend consumption.

### 1.4 Cybersecurity & Input Sanitization Gate (CISO / AppSec Lead)
- **1.4.1 Pydantic v2 Boundary Validation:** Enforce strict field validators on `years_experience` (0.0 to 50.0) and `job_title_tier` (1 to 5).
- **1.4.2 Category Enum Whitelisting:** Enforce strict validation on `education_level` (`Bachelor`, `Master`, `PhD`).
- **1.4.3 Malformed Payload Defense:** Return standard HTTP 422 Unprocessable Entity responses for out-of-bounds requests.

### 1.5 Quality Assurance & SLA Testing (Head of QA & SRE Lead)
- **1.5.1 API Endpoint Integration Tests:** Verify status codes and payload structure across all endpoints.
- **1.5.2 Inference Latency SLA Assertions:** Assert prediction response time stays under 100ms.
- **1.5.3 Monotonicity & Model Sanity Checks:** Verify higher experience and education levels yield higher predicted salary ranges.