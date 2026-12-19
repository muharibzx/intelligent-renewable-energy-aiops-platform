"""FastAPI application: operator dashboard + JSON API.

Run:  uvicorn src.app:app --reload
Then open http://127.0.0.1:8000/ for the dashboard, /api/docs for the
Swagger API documentation (moved off /docs so it cannot collide with
the dashboard/docs routes).

The platform state (data -> pipeline -> forecast model -> anomalies ->
alerts) is built once and cached; it is rebuilt on process restart.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse

from .alerts import generate_alerts
from .battery import BatterySpec, optimise_dispatch
from .anomaly import (anomalies_to_records, anomaly_evaluation,
                      detect_anomalies)
from .config import settings
from .forecast import forecast_next_hours, train_forecast_model
from .insights import baselines, data_quality, incidents
from .pipeline import prepare_dataset

app = FastAPI(
    title="Renewable Grid AIOps Platform",
    description="Intelligent Renewable Energy Grid Integration AIOps "
                "Platform - functional demonstration on synthetic data.",
    version="1.2.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)


@lru_cache(maxsize=1)
def platform_state() -> dict:
    df = prepare_dataset(settings.data_path, seed=settings.random_seed)
    result = train_forecast_model(df, seed=settings.random_seed)
    forecast = forecast_next_hours(
        result.model, df, horizon=settings.forecast_horizon_hours)
    anomalies = detect_anomalies(df, seed=settings.random_seed)
    alerts = generate_alerts(df, forecast, anomalies)
    soc = float(df["battery_soc_pct"].iloc[-1])
    dispatch = optimise_dispatch(forecast, BatterySpec(
        capacity_kwh=settings.battery_capacity_kwh,
        max_power_kw=settings.battery_max_power_kw,
        initial_soc_pct=soc if 20 <= soc <= 90 else 55.0))
    return {"df": df, "result": result, "forecast": forecast,
            "anomalies": anomalies, "alerts": alerts, "dispatch": dispatch,
            "baselines": baselines(df), "data_quality": data_quality(df),
            "anomaly_evaluation": anomaly_evaluation(df, anomalies),
            "incidents": incidents(alerts)}


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "renewable-grid-aiops",
            "version": app.version,
            "data": "synthetic demonstration dataset"}


@app.get("/api/summary")
def summary() -> dict:
    state = platform_state()
    df = state["df"]
    latest = df.iloc[-1]
    return {
        "rows_processed": int(len(df)),
        "period": {"from": str(df["timestamp"].iloc[0]),
                   "to": str(df["timestamp"].iloc[-1])},
        "latest": {
            "timestamp": str(latest["timestamp"]),
            "solar_kw": round(float(latest["solar_kw"]), 2),
            "wind_kw": round(float(latest["wind_kw"]), 2),
            "load_kw": round(float(latest["load_kw"]), 2),
            "net_load_kw": round(float(latest["net_load_kw"]), 2),
            "renewable_share_pct": round(float(latest["renewable_share_pct"]), 2),
            "battery_soc_pct": round(float(latest["battery_soc_pct"]), 2),
            "voltage_v": round(float(latest["voltage_v"]), 2),
            "frequency_hz": round(float(latest["frequency_hz"]), 3),
        },
        "model_metrics": state["result"].metrics,
        "anomaly_count": int(len(state["anomalies"])),
        "active_alerts": state["alerts"],
        "dispatch_metrics": state["dispatch"]["metrics"],
        "baselines": state["baselines"],
        "data_quality": state["data_quality"],
        "open_incidents": state["incidents"],
    }


@app.get("/api/forecast")
def forecast() -> dict:
    state = platform_state()
    return {
        "horizon_hours": settings.forecast_horizon_hours,
        "target": "net_load_kw (load - solar - wind)",
        "assumption": "Future weather approximated by same hour yesterday "
                      "(persistence); lag features roll forward hourly.",
        "model_metrics": state["result"].metrics,
        "forecast": state["forecast"],
    }


@app.get("/api/history")
def history(hours: int = Query(168, ge=1, le=720)) -> dict:
    """Recent telemetry for dashboard charts (default: last 7 days)."""
    df = platform_state()["df"].tail(hours)
    cols = ["timestamp", "solar_kw", "wind_kw", "load_kw", "net_load_kw",
            "battery_soc_pct", "voltage_v", "frequency_hz"]
    records = df[cols].copy()
    records["timestamp"] = records["timestamp"].astype(str)
    return {"hours": int(len(records)),
            "records": records.round(2).to_dict("records")}


@app.get("/api/dispatch")
def dispatch() -> dict:
    """Recommended battery schedule; operator approval required."""
    return {"approval_required": True, **platform_state()["dispatch"]}


@app.get("/api/anomalies")
def anomalies(limit: int = Query(50, ge=1, le=500)) -> dict:
    state = platform_state()
    return {"count": int(len(state["anomalies"])),
            "anomalies": anomalies_to_records(state["anomalies"], limit=limit)}


@app.get("/api/alerts")
def alerts() -> dict:
    return {"alerts": platform_state()["alerts"]}


@app.get("/api/insights")
def insights() -> dict:
    """Baseline comparison + data quality: is the model worth trusting?"""
    state = platform_state()
    return {
        "model_metrics": state["result"].metrics,
        "baselines": state["baselines"],
        "data_quality": state["data_quality"],
        "anomaly_evaluation": state["anomaly_evaluation"],
        "note": "Baselines are naive net-load predictors (same hour "
                "yesterday / last week). The ML model should beat both "
                "on MAE/RMSE before its forecast is trusted.",
    }


@app.get("/api/incidents")
def incident_list() -> dict:
    records = platform_state()["incidents"]
    return {"count": len(records), "incidents": records}


_DOCS_INDEX = Path(__file__).resolve().parent.parent / "docs" / "index.html"
DASHBOARD_HTML = (
    _DOCS_INDEX.read_text(encoding="utf-8")
    if _DOCS_INDEX.exists()
    else (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")
)


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return DASHBOARD_HTML
