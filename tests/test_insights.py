import pandas as pd

from src.insights import baselines, data_quality, incidents


def _frame(rows=200):
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=rows, freq="h"),
        "net_load_kw": range(rows),
    })


def test_baselines_match_known_lags():
    result = baselines(_frame())
    assert result["persistence_24h"]["mae_kw"] == 24
    assert result["seasonal_naive_168h"]["mae_kw"] == 168
    assert result["persistence_24h"]["rows_compared"] == 40  # final 20% hold-out, same rows as the ML model


def test_data_quality_counts_missing_and_duplicates():
    df = _frame(10)
    assert data_quality(df)["completeness_percent"] == 100
    df.loc[1, "timestamp"] = df.loc[0, "timestamp"]
    df.loc[2, "net_load_kw"] = None
    quality = data_quality(df)
    assert quality["duplicate_timestamps"] == 1
    assert quality["missing_cells"] == 1
    assert quality["completeness_percent"] < 100


def test_incidents_from_alerts_keep_severity_and_action():
    records = incidents([
        {"level": "critical", "type": "voltage_out_of_limits",
         "message": "Voltage high", "evidence": {"voltage_v": 452},
         "recommendation": "Investigate feeder loading."},
        {"severity": "warning", "title": "Battery low"},
    ])
    assert records[0]["incident_id"] == "INC-001"
    assert records[0]["severity"] == "critical"
    assert records[0]["operator_approval_required"] is True
    assert records[0]["recommended_action"] == "Investigate feeder loading."
    assert records[1]["incident_id"] == "INC-002"
    assert records[1]["status"] == "open"
