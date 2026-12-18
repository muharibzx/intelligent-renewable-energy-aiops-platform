"""FastAPI application: operator dashboard + JSON API.

Run:  uvicorn src.app:app --reload
Then open http://127.0.0.1:8000/ for the dashboard, /docs for the API.

The platform state (data -> pipeline -> forecast model -> anomalies ->
alerts) is built once and cached; it is rebuilt on process restart.
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from .alerts import generate_alerts
from .anomaly import anomalies_to_records, detect_anomalies
from .config import settings
from .forecast import forecast_next_hours, train_forecast_model
from .pipeline import prepare_dataset

app = FastAPI(
    title="Renewable Grid AIOps Platform",
    description="Intelligent Renewable Energy Grid Integration AIOps "
                "Platform - functional demonstration on synthetic data.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def platform_state() -> dict:
    df = prepare_dataset(settings.data_path, seed=settings.random_seed)
    result = train_forecast_model(df, seed=settings.random_seed)
    forecast = forecast_next_hours(
        result.model, df, horizon=settings.forecast_horizon_hours)
    anomalies = detect_anomalies(df, seed=settings.random_seed)
    alerts = generate_alerts(df, forecast, anomalies)
    return {"df": df, "result": result, "forecast": forecast,
            "anomalies": anomalies, "alerts": alerts}


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "renewable-grid-aiops",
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


@app.get("/api/anomalies")
def anomalies(limit: int = 50) -> dict:
    state = platform_state()
    return {"count": int(len(state["anomalies"])),
            "anomalies": anomalies_to_records(state["anomalies"], limit=limit)}


@app.get("/api/alerts")
def alerts() -> dict:
    return {"alerts": platform_state()["alerts"]}


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Renewable Grid AIOps Dashboard</title>
<style>
 body{font-family:system-ui,Arial,sans-serif;background:#f4ebdd;color:#292722;
      margin:0;padding:24px}
 h1{color:#493629} .cards{display:flex;flex-wrap:wrap;gap:14px}
 .card{background:#fff;border:1px solid #c19a6b;border-radius:14px;
       padding:16px 20px;min-width:170px;box-shadow:0 2px 8px #0001}
 .card b{font-size:26px;display:block;color:#493629}
 table{border-collapse:collapse;background:#fff;margin-top:10px}
 td,th{border:1px solid #ddd;padding:6px 12px;text-align:right}
 th{background:#73785b;color:#fff}
 .alert{border-left:6px solid #c19a6b;background:#fff;padding:10px 14px;
        margin:8px 0;border-radius:8px}
 .critical{border-color:#b3261e}.warning{border-color:#e6a100}
 small{color:#666}
</style></head><body>
<h1>Intelligent Renewable Energy Grid &mdash; AIOps Dashboard</h1>
<p><small>Functional demonstration on a SYNTHETIC dataset (not a live grid).
API docs at <a href="/docs">/docs</a>.</small></p>
<div class="cards" id="cards">Loading&hellip;</div>
<h2>Active alerts</h2><div id="alerts"></div>
<h2>Next 24 hours &mdash; net-load forecast (kW)</h2>
<table id="forecast"><tr><th>Time</th><th>Net load</th><th>Solar</th>
<th>Wind</th><th>Implied load</th></tr></table>
<script>
async function load(){
 const s = await (await fetch('/api/summary')).json();
 const L = s.latest, M = s.model_metrics;
 const card = (label,value,unit)=>`<div class="card">${label}<b>${value} ${unit}</b></div>`;
 document.getElementById('cards').innerHTML =
   card('Solar',L.solar_kw,'kW')+card('Wind',L.wind_kw,'kW')+
   card('Load',L.load_kw,'kW')+card('Net load',L.net_load_kw,'kW')+
   card('Renewable share',L.renewable_share_pct,'%')+
   card('Battery SoC',L.battery_soc_pct,'%')+
   card('Voltage',L.voltage_v,'V')+card('Frequency',L.frequency_hz,'Hz')+
   card('Forecast MAE',M.mae_kw,'kW')+card('Forecast R\\u00b2',M.r2,'')+
   card('Anomalies',s.anomaly_count,'');
 document.getElementById('alerts').innerHTML = s.active_alerts.map(a=>
   `<div class="alert ${a.level}"><b>${a.level.toUpperCase()}</b> &mdash;
    ${a.message}<br><small>${a.recommendation}</small></div>`).join('');
 const f = await (await fetch('/api/forecast')).json();
 document.getElementById('forecast').innerHTML += f.forecast.map(r=>
   `<tr><td>${r.timestamp.replace('T',' ')}</td>
    <td>${r.predicted_net_load_kw}</td><td>${r.assumed_solar_kw}</td>
    <td>${r.assumed_wind_kw}</td><td>${r.implied_load_kw}</td></tr>`).join('');
}
load();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return DASHBOARD_HTML
