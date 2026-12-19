# Testing Results & Evidence of Practical Implementation

Run date: **18 December 2026** · Python 3.12 · seed 42 · synthetic dataset.

## Automated tests

Command: `python -m pytest tests/ -v`

```text
35 passed, 1 warning
```

Coverage by file:

- `tests/test_pipeline.py` (6 tests) — generator shape/columns/ranges,
  reproducibility, missing-value and duplicate repair, schema rejection,
  net-load definition, feature completeness, chronological split.
- `tests/test_forecast_anomaly_alerts.py` (5 tests) — model metrics sanity
  (R² > 0.5, RMSE ≥ MAE), 24-hour forecast shape/ordering, injected
  over-voltage and frequency-dip faults detected, alert structure/levels.
- `tests/test_api.py` (11 tests) — `/api/health`, dashboard HTML,
  `/api/summary`, `/api/forecast`, `/api/anomalies`, `/api/alerts`,
  `/api/history` (incl. range validation), `/api/dispatch`,
  `/api/insights`, `/api/incidents` via FastAPI `TestClient`.
- `tests/test_insights.py` (3 tests) — persistence/seasonal baseline
  maths on known lags, missing/duplicate data-quality counting,
  alert-to-incident conversion (severity, evidence, approval flag).
- `tests/test_battery_charts.py` (10 tests) — peak shaving, SoC-window and
  power-limit compliance, schedule consistency, empty/flat forecasts,
  invalid battery specs, SVG line/bar chart generation.

## End-to-end demo run

Command: `python -m src.main`

```text
[1/6] Using existing data -> data/sample_grid_data.csv
[2/6] Pipeline processed 696 hourly rows (2026-11-02 00:00:00 to 2026-11-30 23:00:00)
[3/6] Forecast model trained: MAE 25.569 kW, RMSE 42.0324 kW, R2 0.8547 (train 556 / test 140 rows)
[4/6] 24h forecast: peak net load 382 kW at 2026-12-01T19:00:00
[5/6] Anomalies detected: 17; active alerts: 2
      [INFORMATIONAL] Renewables are supplying only 13.1% of load.
      [CRITICAL] 3 engineering-limit violations (critical) and 14 uncalibrated Isolation Forest flags for review (in-sample, not confirmed faults).
[6/6] Battery dispatch: peak 382 -> 298 kW (-21.88%), charged 310 kWh, discharged 307 kWh
      Charts written -> docs/assets (3 SVG files)
Demo results written -> outputs/demo_results.json
```

## Model metrics (`models/metrics.json`)

| Metric | Value |
|---|---|
| Target | net_load_kw (load − solar − wind) |
| Model | RandomForestRegressor (200 trees) |
| Train / test rows | 556 / 140 (chronological) |
| MAE | 25.569 kW |
| RMSE | 42.032 kW |
| R² | 0.8547 |

## Anomaly evidence

17 readings flagged: 3 engineering-limit violations (deliberately
injected voltage 452 V / 447 V and frequency 48.9 Hz faults) plus 14
uncalibrated Isolation Forest flags. Against all 6 injected faults:
TP 3 / FP 14 / FN 3 → **precision 17.6%, recall 50.0%, F1 26.1%**,
**in-sample** (forest fit and scored on all 696 rows; no anomaly
hold-out). Missed: solar inverter trip (2026-11-20 14:00) and both
load spikes (2026-11-26 00:00 / 01:00). The Isolation Forest
over-flags normal variation at contamination 0.02; reported honestly.
Evaluation object: `GET /api/insights` → `anomaly_evaluation`.
Full list in `outputs/demo_results.json`.

## How to reproduce

```bash
pip install -r requirements.txt
python -m src.main          # demo + metrics + outputs/demo_results.json
python -m pytest tests/ -v  # 35 tests
uvicorn src.app:app         # dashboard at http://127.0.0.1:8000/
```

## Battery dispatch evidence

500 kWh / 150 kW demo battery, SoC window 20–90%, efficiency 92%.
Policy: charge the headroom below the horizon median, discharge the
gap above the 75th percentile (gain 1.0 both sides, same policy in
browser and backend; browser uses its analytic JS profile, API the
Random Forest forecast), with valley headroom reserved before the
deepest valley hour. Result on the 24-hour forecast: peak grid net
load **382 kW → 298 kW (−21.9%)**. Valley, stated defensibly:
the deepest forecast hour 14:00 charges 76 kW (181 → 258 kW grid
load) instead of sitting full; the new minimum is 11:00 at 191 kW,
only 4 kW above that hour's own forecast. The 9.56 kW
`valley_filled_kw` is min(grid) − min(forecast) across different
hours, not the lift at the trough (see `valley_note` in
`GET /api/dispatch`). 310 kWh charged, 307 kWh discharged. Charts: `docs/assets/forecast-dispatch.svg` and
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
INC-002 critical (3 limit violations + 14 uncalibrated forest flags; operator approval required).

## Continuous integration

`.github/workflows/ci.yml` runs the full pytest suite and an
end-to-end demo smoke test on Python 3.11 and 3.12 for every push and
pull request to `main`.
