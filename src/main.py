"""End-to-end demo run: data -> pipeline -> forecast -> anomalies -> alerts.

Usage:  python -m src.main
Writes data/sample_grid_data.csv, models/metrics.json,
models/net_load_forecast.joblib and outputs/demo_results.json.
"""
from __future__ import annotations

import json

from .alerts import generate_alerts
from .anomaly import anomalies_to_records, detect_anomalies
from .config import settings
from .data_generator import save_sample_data
from .forecast import forecast_next_hours, save_model, train_forecast_model
from .pipeline import prepare_dataset


def run_demo() -> dict:
    if not settings.data_path.exists():
        save_sample_data(settings.data_path, seed=settings.random_seed)
        print(f"[1/5] Synthetic data generated -> {settings.data_path}")
    else:
        print(f"[1/5] Using existing data -> {settings.data_path}")

    df = prepare_dataset(settings.data_path, seed=settings.random_seed)
    print(f"[2/5] Pipeline processed {len(df)} hourly rows "
          f"({df['timestamp'].iloc[0]} to {df['timestamp'].iloc[-1]})")

    result = train_forecast_model(df, seed=settings.random_seed)
    save_model(result, settings.model_path, settings.metrics_path)
    m = result.metrics
    print(f"[3/5] Forecast model trained: MAE {m['mae_kw']} kW, "
          f"RMSE {m['rmse_kw']} kW, R2 {m['r2']} "
          f"(train {m['train_rows']} / test {m['test_rows']} rows)")

    forecast = forecast_next_hours(
        result.model, df, horizon=settings.forecast_horizon_hours)
    peak = max(forecast, key=lambda f: f["predicted_net_load_kw"])
    print(f"[4/5] {settings.forecast_horizon_hours}h forecast: peak net load "
          f"{peak['predicted_net_load_kw']:.0f} kW at {peak['timestamp']}")

    anomalies = detect_anomalies(df, seed=settings.random_seed)
    alerts = generate_alerts(df, forecast, anomalies)
    print(f"[5/5] Anomalies detected: {len(anomalies)}; "
          f"active alerts: {len(alerts)}")
    for alert in alerts:
        print(f"      [{alert['level'].upper()}] {alert['message']}")

    output = {
        "data": "synthetic demonstration dataset (not a live grid)",
        "rows_processed": int(len(df)),
        "model_metrics": m,
        "feature_importance": result.feature_importance,
        "forecast_next_24h": forecast,
        "anomalies": anomalies_to_records(anomalies),
        "alerts": alerts,
    }
    settings.demo_output_path.parent.mkdir(parents=True, exist_ok=True)
    settings.demo_output_path.write_text(
        json.dumps(output, indent=2), encoding="utf-8")
    print(f"Demo results written -> {settings.demo_output_path}")
    return output


if __name__ == "__main__":
    run_demo()
