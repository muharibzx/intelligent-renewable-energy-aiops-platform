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
    assert "Smart Grid AIOps Control Center" in response.text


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


def test_history_endpoint():
    data = client.get("/api/history?hours=48").json()
    assert data["hours"] == 48
    assert len(data["records"]) == 48
    assert "net_load_kw" in data["records"][0]


def test_history_rejects_out_of_range():
    assert client.get("/api/history?hours=0").status_code == 422
    assert client.get("/api/history?hours=9999").status_code == 422


def test_dispatch_endpoint():
    data = client.get("/api/dispatch").json()
    assert data["approval_required"] is True
    assert len(data["schedule"]) == 24
    metrics = data["metrics"]
    assert metrics["peak_after_kw"] <= metrics["peak_before_kw"]
    assert "14:00 charges 76 kW" in metrics["valley_note"]
    assert "new minimum is 11:00 at 191 kW" in metrics["valley_note"]
    assert "only 4 kW above" in metrics["valley_note"]
    for row in data["schedule"]:
        assert row["action"] in {"charge", "discharge", "hold"}
        assert 20 - 0.01 <= row["soc_pct"] <= 90 + 0.01


def test_dashboard_has_charts_and_dispatch():
    html = client.get("/").text
    assert "battery dispatch" in html.lower()
    assert "One-line grid topology" in html
    assert "Feeder fault" in html
    assert "Frequency is injected noise" in html
    assert "not a swing/dynamic model" in html
    assert "data-flisr-reset" in html


def test_insights_endpoint_compares_model_to_baselines():
    data = client.get("/api/insights").json()
    assert data["model_metrics"]["mae_kw"] > 0
    assert data["baselines"]["persistence_24h"]["mae_kw"] > 0
    assert data["baselines"]["seasonal_naive_168h"]["rows_compared"] > 0
    assert data["data_quality"]["completeness_percent"] == 100
    assert data["data_quality"]["duplicate_timestamps"] == 0
    ev = data["anomaly_evaluation"]
    assert ev["true_positives"] == 3
    assert ev["false_positives"] == 14
    assert ev["false_negatives"] == 3
    assert "in-sample" in ev["evaluation"]


def test_incidents_endpoint_and_summary_fields():
    data = client.get("/api/incidents").json()
    assert data["count"] == len(data["incidents"]) > 0
    first = data["incidents"][0]
    assert first["incident_id"] == "INC-001"
    assert first["status"] == "open"
    summary = client.get("/api/summary").json()
    assert summary["open_incidents"] == data["incidents"]
    assert "persistence_24h" in summary["baselines"]
