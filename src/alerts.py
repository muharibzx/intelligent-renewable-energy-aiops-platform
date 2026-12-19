"""Intelligent alert rules (informational / warning / critical).

Alerts combine the forecast, the latest telemetry and anomaly results.
Every alert carries evidence and a recommended operator action; nothing
here actuates grid equipment. Critical control actions always require
operator approval, as stated in the presentation.
"""
from __future__ import annotations

import pandas as pd

from .config import settings


def _alert(level: str, kind: str, message: str, evidence: dict,
           recommendation: str) -> dict:
    return {"level": level, "type": kind, "message": message,
            "evidence": evidence, "recommendation": recommendation}


def generate_alerts(df: pd.DataFrame, forecast: list[dict],
                    anomalies: pd.DataFrame) -> list[dict]:
    alerts: list[dict] = []
    latest = df.iloc[-1]

    # 1. Forecast shortfall: predicted net load above the alert threshold.
    peak = max(forecast, key=lambda f: f["predicted_net_load_kw"], default=None)
    if peak and peak["predicted_net_load_kw"] > settings.net_load_alert_kw:
        alerts.append(_alert(
            "warning", "forecast_shortfall",
            f"Forecast net load peaks at {peak['predicted_net_load_kw']:.0f} kW "
            f"at {peak['timestamp']}, above the "
            f"{settings.net_load_alert_kw:.0f} kW alert threshold.",
            {"peak_net_load_kw": peak["predicted_net_load_kw"],
             "at": peak["timestamp"]},
            "Check battery charge and dispatchable generation before the peak; "
            "consider shifting flexible loads."))

    # 2. Low renewable share right now.
    if float(latest["renewable_share_pct"]) < settings.low_renewable_share_pct:
        alerts.append(_alert(
            "informational", "low_renewable_share",
            f"Renewables are supplying only "
            f"{float(latest['renewable_share_pct']):.1f}% of load.",
            {"renewable_share_pct": round(float(latest["renewable_share_pct"]), 2)},
            "Expect higher net load; verify storage availability."))

    # 3. Battery nearly empty.
    if float(latest["battery_soc_pct"]) < settings.battery_low_soc_pct:
        alerts.append(_alert(
            "warning", "battery_low",
            f"Battery state of charge is "
            f"{float(latest['battery_soc_pct']):.0f}%.",
            {"battery_soc_pct": round(float(latest["battery_soc_pct"]), 2)},
            "Prioritise charging at the next renewable surplus."))

    # 4. Voltage / frequency outside engineering limits (latest reading).
    if not settings.voltage_min_v <= float(latest["voltage_v"]) <= settings.voltage_max_v:
        alerts.append(_alert(
            "critical", "voltage_out_of_limits",
            f"Voltage is {float(latest['voltage_v']):.1f} V, outside "
            f"{settings.voltage_min_v:.0f}-{settings.voltage_max_v:.0f} V.",
            {"voltage_v": round(float(latest["voltage_v"]), 2)},
            "Investigate feeder loading and inverter settings immediately."))
    if not settings.frequency_min_hz <= float(latest["frequency_hz"]) <= settings.frequency_max_hz:
        alerts.append(_alert(
            "critical", "frequency_out_of_limits",
            f"Frequency is {float(latest['frequency_hz']):.2f} Hz, outside "
            f"{settings.frequency_min_hz}-{settings.frequency_max_hz} Hz.",
            {"frequency_hz": round(float(latest["frequency_hz"]), 3)},
            "Check generation/load balance and dispatch reserves."))

    # 5. Recent anomalies from the detection layer. Keep the two layers
    # separate in the wording: hard engineering-limit violations are
    # confirmed faults; Isolation Forest flags are uncalibrated,
    # in-sample outliers for review, not confirmed anomalies.
    if len(anomalies):
        hard = {"voltage_out_of_limits", "frequency_out_of_limits"}
        is_limit = anomalies["reasons"].map(lambda r: bool(hard & set(r)))
        limit_count = int(is_limit.sum())
        forest_count = int(len(anomalies) - limit_count)
        alerts.append(_alert(
            "critical" if limit_count else "warning", "anomalies_detected",
            f"{limit_count} engineering-limit violations (critical) and "
            f"{forest_count} uncalibrated Isolation Forest flags for "
            f"review (in-sample, not confirmed faults).",
            {"limit_violation_count": limit_count,
             "isolation_forest_flag_count": forest_count,
             "flagged_total": int(len(anomalies))},
            "Act on the limit violations first; treat forest flags as "
            "uncalibrated candidates and review their evidence."))

    if not alerts:
        alerts.append(_alert(
            "informational", "all_clear",
            "No active alerts. Grid indicators are within configured limits.",
            {}, "Continue routine monitoring."))
    return alerts
