from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_endpoint():
    payload = {
        "HR": 125.0,
        "O2Sat": 91.0,
        "Temp": 39.1,
        "SBP": 88.0,
        "MAP": 62.0,
        "DBP": 50.0,
        "Resp": 28.0,
        "Lactate": 4.1,
        "WBC": 18.0,
        "Creatinine": 1.6,
        "Platelets": 110.0,
        "Age": 70.0,
        "Gender": 1,
        "ICULOS": 20,
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["sepsis_probability"] <= 1.0
    assert len(data["shap_explanation"]) > 0
