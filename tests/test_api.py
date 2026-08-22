import os
import time

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("DATABASE_URL", "sqlite:///./test.db")
os.environ.setdefault("MLFLOW_TRACKING_URI", "")


SAMPLE_APPLICATION = {
    "person_age": 30,
    "person_income": 55000,
    "person_home_ownership": "RENT",
    "person_emp_length": 5,
    "loan_intent": "PERSONAL",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 10.5,
    "loan_percent_income": 0.18,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 4,
}


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_single(client):
    response = client.post("/predict", json=SAMPLE_APPLICATION)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert body["recommendation"] in {"APPROVE", "REVIEW", "REJECT"}


def test_batch_predict_returns_job_id(client):
    response = client.post(
        "/batch-predict",
        json={"applications": [SAMPLE_APPLICATION, SAMPLE_APPLICATION]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted"] == 2
    assert len(body["results"]) == 2
    assert "job_id" in body and body["job_id"]


def test_batch_save_progress_completes(client):
    response = client.post(
        "/batch-predict",
        json={"applications": [SAMPLE_APPLICATION] * 3},
    )
    job_id = response.json()["job_id"]

    # Background task runs inline within TestClient's context; poll briefly.
    for _ in range(20):
        progress = client.get(f"/batch-save-progress/{job_id}")
        assert progress.status_code == 200
        data = progress.json()
        if data["status"] == "done":
            assert data["saved"] == data["total"] == 3
            break
        time.sleep(0.1)
    else:
        pytest.fail("Batch save job did not complete in time")


def test_batch_save_progress_unknown_job(client):
    response = client.get("/batch-save-progress/does-not-exist")
    assert response.status_code == 404


def test_list_models(client):
    response = client.get("/models")
    assert response.status_code == 200
    body = response.json()
    assert body["champion"] in {"XGBoost", "CatBoost", "LightGBM"}
    model_types = {m["model_type"] for m in body["models"]}
    assert body["champion"] in model_types
    assert any(m["is_champion"] for m in body["models"])


def test_predict_with_explicit_model_type(client):
    models = client.get("/models").json()["models"]
    for model in models:
        response = client.post(
            "/predict",
            params={"model_type": model["model_type"]},
            json=SAMPLE_APPLICATION,
        )
        assert response.status_code == 200
        body = response.json()
        assert body["model_name"] == model["display_name"]


def test_predict_with_unknown_model_type_returns_400(client):
    response = client.post(
        "/predict",
        params={"model_type": "NotAModel"},
        json=SAMPLE_APPLICATION,
    )
    assert response.status_code == 400
