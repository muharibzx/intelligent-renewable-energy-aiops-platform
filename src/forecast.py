"""ML forecasting of net load (demand minus renewable generation).

Model: scikit-learn RandomForestRegressor, evaluated on a chronological
hold-out with MAE / RMSE / R², exactly the metrics proposed in the
presentation. Net load is the quantity the operator must cover with
batteries / dispatchable generation, so forecasting it drives scheduling.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .pipeline import FEATURE_COLUMNS, TARGET_COLUMN, chronological_split


@dataclass
class ForecastResult:
    metrics: dict
    model: RandomForestRegressor
    feature_importance: dict = field(default_factory=dict)


def train_forecast_model(df: pd.DataFrame, seed: int = 42) -> ForecastResult:
    train, test = chronological_split(df)
    model = RandomForestRegressor(
        n_estimators=200, max_depth=14, min_samples_leaf=2,
        n_jobs=-1, random_state=seed)
    model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])

    predicted = model.predict(test[FEATURE_COLUMNS])
    actual = test[TARGET_COLUMN].to_numpy()
    metrics = {
        "target": TARGET_COLUMN,
        "model": "RandomForestRegressor",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "mae_kw": round(float(mean_absolute_error(actual, predicted)), 3),
        "rmse_kw": round(float(np.sqrt(mean_squared_error(actual, predicted))), 3),
        "r2": round(float(r2_score(actual, predicted)), 4),
        "mean_actual_net_load_kw": round(float(actual.mean()), 2),
        "note": "Evaluated on a chronological hold-out of SYNTHETIC data.",
    }
    importance = {name: round(float(score), 4) for name, score in
                  sorted(zip(FEATURE_COLUMNS, model.feature_importances_),
                         key=lambda item: item[1], reverse=True)}
    return ForecastResult(metrics=metrics, model=model,
                          feature_importance=importance)


def forecast_next_hours(model: RandomForestRegressor, df: pd.DataFrame,
                        horizon: int = 24) -> list[dict]:
    """Recursive hour-by-hour net-load forecast for the next ``horizon`` hours.

    Future weather is approximated by the same hour yesterday (persistence),
    which is stated honestly in the API response. Lag features are updated
    with each predicted hour so the forecast rolls forward.
    """
    history = df.copy()
    last_ts = pd.Timestamp(history["timestamp"].iloc[-1])
    forecasts: list[dict] = []

    for step in range(1, horizon + 1):
        ts = last_ts + pd.Timedelta(hours=step)
        same_hour_yesterday = history[history["timestamp"] == ts - pd.Timedelta(hours=24)]
        ref = same_hour_yesterday.iloc[-1] if len(same_hour_yesterday) else history.iloc[-1]
        prev = history.iloc[-1]

        row = {
            "hour": ts.hour,
            "day_of_week": ts.weekday(),
            "is_weekend": int(ts.weekday() >= 5),
            "hour_sin": np.sin(2 * np.pi * ts.hour / 24),
            "hour_cos": np.cos(2 * np.pi * ts.hour / 24),
            "temperature_c": float(ref["temperature_c"]),
            "cloud_cover_pct": float(ref["cloud_cover_pct"]),
            "wind_speed_ms": float(ref["wind_speed_ms"]),
            "solar_lag_1": float(prev["solar_kw"]),
            "wind_lag_1": float(prev["wind_kw"]),
            "load_lag_1": float(prev["load_kw"]),
            "load_lag_24": float(ref["load_kw"]),
            "renewable_lag_1": float(prev["renewable_kw"]),
            "net_load_lag_1": float(prev[TARGET_COLUMN]),
            "net_load_roll_6": float(history[TARGET_COLUMN].tail(6).mean()),
            "battery_soc_pct": float(prev["battery_soc_pct"]),
        }
        predicted_net = float(model.predict(
            pd.DataFrame([row])[FEATURE_COLUMNS])[0])

        # Roll the synthetic state forward with persistence assumptions.
        solar = float(ref["solar_kw"]); wind = float(ref["wind_kw"])
        load = predicted_net + solar + wind
        history = pd.concat([history, pd.DataFrame([{
            "timestamp": ts, "solar_kw": solar, "wind_kw": wind,
            "load_kw": load, "renewable_kw": solar + wind,
            TARGET_COLUMN: predicted_net,
            "temperature_c": row["temperature_c"],
            "cloud_cover_pct": row["cloud_cover_pct"],
            "wind_speed_ms": row["wind_speed_ms"],
            "battery_soc_pct": row["battery_soc_pct"],
        }])], ignore_index=True)

        forecasts.append({
            "timestamp": ts.isoformat(),
            "predicted_net_load_kw": round(predicted_net, 2),
            "assumed_solar_kw": round(solar, 2),
            "assumed_wind_kw": round(wind, 2),
            "implied_load_kw": round(load, 2),
        })
    return forecasts


def save_model(result: ForecastResult, model_path: Path,
               metrics_path: Path) -> None:
    model_path = Path(model_path); metrics_path = Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.model, model_path)
    payload = {**result.metrics, "feature_importance": result.feature_importance}
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
