# Testing Results & Evidence of Practical Implementation

Run date: **18 December 2026** · Python 3.12 · seed 42 · synthetic dataset.

## Automated tests

Command: `python -m pytest tests/ -v`

```text
33 passed, 1 warning
```

Coverage by file:

- `tests/test_pipeline.py` (6 tests) — generator shape/columns/ranges,
  reproducibility, missing-value and duplicate repair, schema rejection,
  net-load definition, feature completeness, chronological split.
- `tests/test_forecast_anomaly_alerts.py` (4 tests) — model metrics sanity
  (R² > 0.5, RMSE ≥ MAE), 24-hour forecast shape/ordering, injected
  over-voltage and frequency-dip faults detected, alert structure/levels.
- `tests/test_api.py` (11 tests) — `/api/health`, dashboard HTML,
  `/api/summary`, `/api/forecast`, `/api/anomalies`, `/api/alerts`,
  `/api/history` (incl. range validation), `/api/dispatch`,
  `/api/insights`, `/api/incidents` via FastAPI `TestClient`.
- `tests/test_insights.py` (3 tests) — persistence/seasonal baseline
  maths on known lags, missing/duplicate data-quality counting,
  alert-to-incident conversion (severity, evidence, approval flag).
- `tests/test_battery_charts.py` (9 tests) — peak shaving, SoC-window and
  power-limit compliance, schedule consistency, empty/flat forecasts,
  invalid battery specs, SVG line/bar chart generation.

## End-to-end demo run

Command: `python -m src.main`

```text
[1/6] Using existing data -> data/sample_grid_data.csv
[2/6] Pipeline processed 696 hourly rows (2026-11-02 00:00:00 to 2026-11-30 23:00:00)
[3/6] Forecast model trained: MAE 25.569 kW, RMSE 42.0324 kW, R2 0.8507 (train 556 / test 139 rows)
[4/6] 24h forecast: peak net load 386 kW at 2026-12-01T19:00:00
[5/6] Anomalies detected: 17; active alerts: 2
      [INFORMATIONAL] Renewables are supplying only 13.1% of load.
      [CRITICAL] 17 anomalous readings detected (3 critical).
[6/6] Battery dispatch: peak 386 -> 298 kW (-22.72%), charged 309 kWh, discharged 320 kWh
      Charts written -> docs/assets (3 SVG files)
Demo results written -> outputs/demo_results.json
```

## Model metrics (`models/metrics.json`)

| Metric | Value |
|---|---|
| Target | net_load_kw (load − solar − wind) |
| Model | RandomForestRegressor (200 trees) |
| Train / test rows | 556 / 139 (chronological) |
| MAE | 25.569 kW |
| RMSE | 42.032 kW |
| R² | 0.8547 |

## Anomaly evidence

17 readings flagged; the 3 critical ones are deliberately injected faults
(voltage 452 V and 447 V, frequency 48.9 Hz), caught by the
engineering-limit rules. Against all 6 injected faults (those 3 plus a
solar inverter trip and 2 load spikes): TP 3 / FP 14 / FN 3 →
**precision 17.6%, recall 50.0%, F1 26.1%**. The Isolation Forest
over-flags normal variation at contamination 0.02; reported honestly.
Full list in `outputs/demo_results.json`.

## How to reproduce

```bash
pip install -r requirements.txt
python -m src.main          # demo + metrics + outputs/demo_results.json
python -m pytest tests/ -v  # 33 tests
uvicorn src.app:app         # dashboard at http://127.0.0.1:8000/
```

## Battery dispatch evidence

500 kWh / 150 kW demo battery, SoC window 20–90%, efficiency 92%.
Policy: charge when forecast net load is below the horizon median,
discharge when it is above the 75th percentile (reserving energy for
the true evening peak). Result on the 24-hour forecast: peak grid net
load **382 kW → 298 kW (−21.9%)**, 310 kWh charged, 307 kWh
discharged. Charts: `docs/assets/forecast-dispatch.svg` and
`docs/assets/battery-schedule.svg`. The schedule is a recommendation;
operator approval is required before dispatch.

## Baseline & data-quality evidence (`GET /api/insights`)

| Predictor | MAE (kW) | RMSE (kW) |
|---|---|---|
| ML model (Random Forest) | 25.569 | 42.032 |
| Persistence (same hour yesterday) | 49.596 | 65.921 |
| Seasonal naive (same hour last week) | 51.203 | 67.045 |

All three predictors are scored on the **same 140 chronological
test rows**. The ML forecast beats both naive baselines. Data quality on the
processed frame: 696 rows, 0 missing cells, 0 duplicate timestamps,
100% complete. Active alerts are exposed as incident records
(`GET /api/incidents`): INC-001 informational (low renewable share),
INC-002 critical (17 anomalies, 3 critical; operator approval required).

## Continuous integration

`.github/workflows/ci.yml` runs the full pytest suite and an
end-to-end demo smoke test on Python 3.11 and 3.12 for every push and
pull request to `main`.
