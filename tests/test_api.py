from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_dashboard_loads():
    response = client.get("/")
    assert response.status_code == 200
    assert "AIOps Dashboard" in response.text


def test_summary():
    data = client.get("/api/summary").json()
    assert data["rows_processed"] > 500
    assert data["model_metrics"]["r2"] > 0.5
    assert "net_load_kw" in data["latest"]
    assert data["active_alerts"]


def test_forecast_endpoint():
    data = client.get("/api/forecast").json()
    assert data["horizon_hours"] == 24
    assert len(data["forecast"]) == 24


def test_anomalies_and_alerts_endpoints():
    anomalies = client.get("/api/anomalies").json()
    assert anomalies["count"] > 0
    assert anomalies["anomalies"][0]["reasons"]
    alerts = client.get("/api/alerts").json()["alerts"]
    assert alerts and alerts[0]["level"] in {
        "informational", "warning", "critical"}
