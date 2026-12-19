import pandas as pd

from src.alerts import generate_alerts
from src.anomaly import anomaly_evaluation, detect_anomalies
from src.forecast import forecast_next_hours, train_forecast_model
from src.pipeline import prepare_dataset


def _dataset():
    return prepare_dataset(seed=42)


def test_forecast_model_metrics_are_sane():
    result = train_forecast_model(_dataset(), seed=42)
    m = result.metrics
    assert m["mae_kw"] > 0
    assert m["rmse_kw"] >= m["mae_kw"]
    assert m["r2"] > 0.5, f"R2 too low: {m['r2']}"
    assert sum(result.feature_importance.values()) > 0.99


def test_forecast_next_24_hours():
    df = _dataset()
    result = train_forecast_model(df, seed=42)
    forecast = forecast_next_hours(result.model, df, horizon=24)
    assert len(forecast) == 24
    stamps = [pd.Timestamp(f["timestamp"]) for f in forecast]
    assert stamps == sorted(stamps)
    assert stamps[0] > pd.Timestamp(df["timestamp"].iloc[-1])
    assert all(isinstance(f["predicted_net_load_kw"], float) for f in forecast)


def test_anomaly_detection_finds_injected_faults():
    df = _dataset()
    flagged = detect_anomalies(df, seed=42)
    assert len(flagged) > 0
    reasons = {r for row in flagged["reasons"] for r in row}
    # The generator injects over-voltage and frequency-dip faults.
    assert "voltage_out_of_limits" in reasons
    assert "frequency_out_of_limits" in reasons
    assert set(flagged["severity"]) <= {"warning", "critical"}


def test_anomaly_evaluation_in_sample_counts_and_misses():
    df = _dataset()
    flagged = detect_anomalies(df, seed=42)
    ev = anomaly_evaluation(df, flagged)
    # In-sample: fit and scored on all 696 rows, no anomaly hold-out.
    assert ev["rows_scored"] == 696
    assert "in-sample" in ev["evaluation"]
    assert ev["true_positives"] == 3
    assert ev["false_positives"] == 14
    assert ev["false_negatives"] == 3
    assert ev["precision_pct"] == 17.6
    assert ev["recall_pct"] == 50.0
    assert ev["f1_pct"] == 26.1
    missed = {m["name"] for m in ev["missed_injected_faults"]}
    assert any("inverter trip" in name for name in missed)
    assert sum("load spike" in name for name in missed) == 2


def test_alerts_structure_and_levels():
    df = _dataset()
    result = train_forecast_model(df, seed=42)
    forecast = forecast_next_hours(result.model, df, horizon=24)
    anomalies = detect_anomalies(df, seed=42)
    alerts = generate_alerts(df, forecast, anomalies)
    assert alerts, "expected at least the all-clear or anomaly alert"
    for alert in alerts:
        assert alert["level"] in {"informational", "warning", "critical"}
        assert alert["message"] and alert["recommendation"]
    anomaly_alert = next(a for a in alerts
                         if a["type"] == "anomalies_detected")
    # Limit violations and uncalibrated forest flags stay separate;
    # never a blanket "17 anomalous readings" claim.
    assert "3 engineering-limit violations" in anomaly_alert["message"]
    assert "14 uncalibrated Isolation Forest flags" in anomaly_alert["message"]
    assert "17 anomalous" not in anomaly_alert["message"]
    assert anomaly_alert["evidence"]["limit_violation_count"] == 3
    assert anomaly_alert["evidence"]["isolation_forest_flag_count"] == 14
