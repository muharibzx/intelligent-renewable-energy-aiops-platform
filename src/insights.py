"""Model baselines, data-quality checks and incident records.

These turn raw model/alert output into evidence an operator (or examiner)
can judge: is the ML forecast actually better than a naive baseline, is
the telemetry complete, and what incidents need follow-up?
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def baselines(df: pd.DataFrame) -> dict:
    """Naive net-load baselines the ML model must beat.

    persistence_24h: net load equals the same hour yesterday.
    seasonal_naive_168h: net load equals the same hour last week.

    Scored ONLY on the same chronological hold-out the Random Forest is
    scored on (final 20% of rows — 139 rows for the seed-42 dataset), so
    the comparison is like-for-like. Lag predictions may read pre-test
    history, exactly as a real forecaster would.
    """
    y = df["net_load_kw"].reset_index(drop=True)
    split_at = int(len(y) * 0.8)
    out: dict = {}
    for name, lag in [("persistence_24h", 24), ("seasonal_naive_168h", 168)]:
        pred = y.shift(lag)
        mask = pred.notna() & (y.index >= split_at)
        if not mask.any():
            out[name] = {"mae_kw": None, "rmse_kw": None, "rows_compared": 0}
            continue
        err = y[mask] - pred[mask]
        out[name] = {
            "mae_kw": round(float(np.mean(np.abs(err))), 3),
            "rmse_kw": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "rows_compared": int(mask.sum()),
        }
    return out


def data_quality(df: pd.DataFrame) -> dict:
    """Completeness checks on the processed telemetry frame."""
    duplicates = (int(df.duplicated(subset=["timestamp"]).sum())
                  if "timestamp" in df else 0)
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_timestamps": duplicates,
        "completeness_percent": round(
            100 * (1 - df.isna().mean().mean()), 2) if len(df) else 0.0,
    }


def incidents(alerts: list[dict], limit: int = 20) -> list[dict]:
    """Convert active alerts into trackable incident records."""
    records = []
    for i, alert in enumerate(alerts[:limit], start=1):
        severity = alert.get("level", alert.get("severity", "informational"))
        records.append({
            "incident_id": f"INC-{i:03d}",
            "severity": severity,
            "type": alert.get("type", "alert"),
            "title": alert.get("message", alert.get("title", "Alert")),
            "evidence": alert.get("evidence", {}),
            "recommended_action": alert.get(
                "recommendation",
                "Check voltage/frequency and renewable output around "
                "the event time."),
            "status": "open",
            "operator_approval_required": severity == "critical",
        })
    return records
