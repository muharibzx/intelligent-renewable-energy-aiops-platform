# Testing Results & Evidence of Practical Implementation

Run date: **18 December 2026** · Python 3.12 · seed 42 · synthetic dataset.

## Automated tests

Command: `python -m pytest tests/ -v`

```text
15 passed, 1 warning in 8.71s
```

Coverage by file:

- `tests/test_pipeline.py` (6 tests) — generator shape/columns/ranges,
  reproducibility, missing-value and duplicate repair, schema rejection,
  net-load definition, feature completeness, chronological split.
- `tests/test_forecast_anomaly_alerts.py` (4 tests) — model metrics sanity
  (R² > 0.5, RMSE ≥ MAE), 24-hour forecast shape/ordering, injected
  over-voltage and frequency-dip faults detected, alert structure/levels.
- `tests/test_api.py` (5 tests) — `/api/health`, dashboard HTML,
  `/api/summary`, `/api/forecast`, `/api/anomalies`, `/api/alerts`
  via FastAPI `TestClient`.

## End-to-end demo run

Command: `python -m src.main`

```text
[1/5] Synthetic data generated -> data/sample_grid_data.csv
[2/5] Pipeline processed 695 hourly rows (2026-11-02 00:00:00 to 2026-11-30 23:00:00)
[3/5] Forecast model trained: MAE 25.92 kW, RMSE 42.744 kW, R2 0.8507 (train 556 / test 139 rows)
[4/5] 24h forecast: peak net load 386 kW at 2026-12-01T19:00:00
[5/5] Anomalies detected: 17; active alerts: 2
      [INFORMATIONAL] Renewables are supplying only 13.1% of load.
      [CRITICAL] 17 anomalous readings detected (3 critical).
Demo results written -> outputs/demo_results.json
```

## Model metrics (`models/metrics.json`)

| Metric | Value |
|---|---|
| Target | net_load_kw (load − solar − wind) |
| Model | RandomForestRegressor (200 trees) |
| Train / test rows | 556 / 139 (chronological) |
| MAE | 25.92 kW |
| RMSE | 42.74 kW |
| R² | 0.851 |

## Anomaly evidence

17 readings flagged; the 3 critical ones are the deliberately injected
faults (voltage 452 V and 447 V, frequency 48.9 Hz), caught by the
engineering-limit rules. The remaining 14 are Isolation Forest statistical
outliers at warning severity. Full list in `outputs/demo_results.json`.

## How to reproduce

```bash
pip install -r requirements.txt
python -m src.main          # demo + metrics + outputs/demo_results.json
python -m pytest tests/ -v  # 15 tests
uvicorn src.app:app         # dashboard at http://127.0.0.1:8000/
```
