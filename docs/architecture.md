# System Architecture & Technical Documentation

This document maps the implemented repository to the six-layer architecture
proposed in the presentation and records the engineering decisions.

## Layer mapping

| # | Presentation layer | Implementation in this repo |
|---|---|---|
| 1 | Physical & edge integration | Simulated by `src/data_generator.py`: solar PV (340 kWp), wind (190 kW), battery SoC, load, weather, voltage, frequency, hourly — the same nameplate capacities shown in the dashboard diagram. In production this layer is inverters, turbine controllers, BMS, smart meters and IoT gateways. |
| 2 | Data acquisition | CSV ingestion in `src/pipeline.load_data()` (sample file in `data/`). Production equivalent: SCADA / MQTT / OPC UA feeds into the same schema. |
| 3 | Data management | `src/pipeline.clean_data()` + `add_features()`: schema validation, de-duplication, physical sanity clips, interpolation of missing readings, lag/rolling features, net-load target. |
| 4 | AI & intelligence | `src/forecast.py` (Random Forest net-load forecasting, MAE/RMSE/R²) and `src/anomaly.py` (Isolation Forest + engineering-limit rules). |
| 5 | DER orchestration & rule-based dispatch | Implemented rule-based battery dispatch in `src/battery.py` — one policy everywhere (charge below median forecast net load, discharge above the 75th percentile, clipped by 150 kW / SoC 20–90% / efficiency) — plus alert recommendations in `src/alerts.py`. The dashboard executes dispatch only after operator approval; LP/MIP/MPC optimisation is design-reference future work. |
| 6 | Operations, security & visualisation | FastAPI dashboard/API (`src/app.py`), Docker deployment, env-based configuration, health check. Production hardening (RBAC, MFA, TLS, audit logs) is listed under limitations. |

## Data flow

1. Telemetry arrives hourly with the schema in `src/data_generator.COLUMNS`.
2. The pipeline validates and repairs it, then engineers features:
   hour/day cycles (sin/cos), weather, 1h and 24h lags, 6h rolling net load,
   battery SoC. Target: `net_load_kw = load_kw − solar_kw − wind_kw`.
3. The forecast model trains on the first 80% chronologically and is scored
   on the final 20% (no shuffling, so the future never leaks into training).
4. The 24-hour forecast rolls forward hour by hour, updating lag features
   with its own predictions; future weather uses same-hour-yesterday
   persistence (stated in the API response).
5. Anomaly detection flags statistical outliers and any voltage/frequency
   reading outside configured engineering limits (380–420 V, 49.5–50.5 Hz).
6. The alert engine combines forecast, latest telemetry and anomalies into
   informational / warning / critical alerts, each with evidence and a
   recommended operator action. Nothing actuates equipment automatically.

## Model choice

Random Forest was chosen over linear regression / ARIMA / LSTM for this
dataset size (696 usable rows): it captures the non-linear daily solar/load
patterns, needs no scaling, trains in seconds, and gives feature importances
for explainability. Metrics on the chronological hold-out are in
`models/metrics.json` (MAE 25.569 kW, RMSE 42.032 kW, R² 0.8547 at seed 42).

## Standards considered (from the presentation)

- **IEEE 1547** — DER interconnection and grid-support requirements.
- **IEC 61850** — substation communication and automation.
- **IEC 62351** — power-system communication security.
- **ISO/IEC 27001** — information security management.

Mentioning these standards does not claim certification or compliance; they
guided the design (operator approval, alert evidence, configuration via
environment variables, no secrets in code).

## Security notes for this demo

- No credentials, keys or personal data in the repository.
- Configuration through environment variables (`.env.example`).
- The demo API is unauthenticated by design for local review; production
  deployment must add authentication, RBAC, TLS and audit logging.
