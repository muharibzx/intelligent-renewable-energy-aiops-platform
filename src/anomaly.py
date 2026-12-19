"""Anomaly detection: Isolation Forest + engineering-limit rules.

Two complementary layers, as proposed in the presentation:
1. Statistical: an Isolation Forest flags unusual combinations of readings.
2. Rule-based: voltage / frequency outside configured engineering limits.
An anomaly is a flag for operator investigation, not proof of equipment
failure.
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest

# The 6 deliberately injected faults in src/data_generator.py
# (seed-42 dataset starting 2026-11-01 00:00, hourly).
INJECTED_FAULTS = [
    {"timestamp": "2026-11-07T06:00:00", "name": "over-voltage 452 V"},
    {"timestamp": "2026-11-07T07:00:00", "name": "over-voltage 447 V"},
    {"timestamp": "2026-11-14T08:00:00", "name": "frequency dip 48.9 Hz"},
    {"timestamp": "2026-11-20T14:00:00", "name": "solar inverter trip (solar 4.0 kW)"},
    {"timestamp": "2026-11-26T00:00:00", "name": "load spike x1.85"},
    {"timestamp": "2026-11-26T01:00:00", "name": "load spike x1.7"},
]

ANOMALY_FEATURES = [
    "solar_kw", "wind_kw", "load_kw", "net_load_kw",
    "voltage_v", "frequency_hz", "battery_soc_pct",
]


def detect_anomalies(df: pd.DataFrame, seed: int = 42,
                     contamination: float = 0.02,
                     voltage_min: float = 380.0, voltage_max: float = 420.0,
                     frequency_min: float = 49.5,
                     frequency_max: float = 50.5) -> pd.DataFrame:
    """Return the rows flagged as anomalous, with reasons and severity."""
    data = df.copy()
    model = IsolationForest(n_estimators=200, contamination=contamination,
                            random_state=seed)
    data["anomaly_score"] = model.fit_predict(data[ANOMALY_FEATURES])
    data["decision_score"] = model.decision_function(data[ANOMALY_FEATURES])

    def reasons(row) -> list[str]:
        found = []
        if row["anomaly_score"] == -1:
            found.append("isolation_forest_outlier")
        if row["voltage_v"] < voltage_min or row["voltage_v"] > voltage_max:
            found.append("voltage_out_of_limits")
        if row["frequency_hz"] < frequency_min or row["frequency_hz"] > frequency_max:
            found.append("frequency_out_of_limits")
        return found

    data["reasons"] = data.apply(reasons, axis=1)
    flagged = data[data["reasons"].map(len) > 0].copy()

    def severity(row) -> str:
        hard = {"voltage_out_of_limits", "frequency_out_of_limits"}
        if hard & set(row["reasons"]):
            return "critical"
        return "warning"

    flagged["severity"] = flagged.apply(severity, axis=1)
    return flagged


def anomalies_to_records(flagged: pd.DataFrame, limit: int = 50) -> list[dict]:
    records = []
    for _, row in flagged.tail(limit).iterrows():
        records.append({
            "timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
            "severity": row["severity"],
            "reasons": row["reasons"],
            "solar_kw": round(float(row["solar_kw"]), 2),
            "wind_kw": round(float(row["wind_kw"]), 2),
            "load_kw": round(float(row["load_kw"]), 2),
            "net_load_kw": round(float(row["net_load_kw"]), 2),
            "voltage_v": round(float(row["voltage_v"]), 2),
            "frequency_hz": round(float(row["frequency_hz"]), 3),
        })
    return records


def anomaly_evaluation(df: pd.DataFrame, flagged: pd.DataFrame) -> dict:
    """Score flagged rows against the 6 injected faults.

    IN-SAMPLE evaluation: the Isolation Forest is fit and scored on all
    rows of the processed frame (696 rows for the seed-42 dataset).
    There is no anomaly train/test split, so this is not a hold-out
    estimate and must not be described as one.
    """
    flagged_ts = {pd.Timestamp(t).isoformat() for t in flagged["timestamp"]}
    injected_ts = {f["timestamp"] for f in INJECTED_FAULTS}
    tp = len(flagged_ts & injected_ts)
    fp = len(flagged_ts - injected_ts)
    misses = [f for f in INJECTED_FAULTS if f["timestamp"] not in flagged_ts]
    fn = len(misses)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "evaluation": "in-sample: Isolation Forest fit and scored on "
                      f"all {len(df)} processed rows; no anomaly "
                      "train/test split (not a hold-out)",
        "rows_scored": int(len(df)),
        "injected_faults": len(INJECTED_FAULTS),
        "flagged": int(len(flagged)),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision_pct": round(100 * precision, 1),
        "recall_pct": round(100 * recall, 1),
        "f1_pct": round(100 * f1, 1),
        "missed_injected_faults": misses,
        "note": "False positives are uncalibrated Isolation Forest flags "
                "on normal variation (contamination=0.02), not "
                "confirmed faults.",
    }
