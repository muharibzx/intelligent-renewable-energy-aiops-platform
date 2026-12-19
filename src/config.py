"""Central configuration. Values can be overridden with environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_path: Path = BASE_DIR / "data" / "sample_grid_data.csv"
    metrics_path: Path = BASE_DIR / "models" / "metrics.json"
    model_path: Path = BASE_DIR / "models" / "net_load_forecast.joblib"
    demo_output_path: Path = BASE_DIR / "outputs" / "demo_results.json"
    random_seed: int = int(os.getenv("AIOPS_RANDOM_SEED", "42"))
    forecast_horizon_hours: int = int(os.getenv("AIOPS_FORECAST_HORIZON", "24"))
    # Alert thresholds (illustrative engineering limits for the demo grid)
    net_load_alert_kw: float = float(os.getenv("AIOPS_NET_LOAD_ALERT_KW", "420"))
    low_renewable_share_pct: float = float(os.getenv("AIOPS_LOW_RENEWABLE_SHARE_PCT", "15"))
    battery_low_soc_pct: float = float(os.getenv("AIOPS_BATTERY_LOW_SOC_PCT", "20"))
    voltage_min_v: float = 380.0
    voltage_max_v: float = 420.0
    frequency_min_hz: float = 49.5
    frequency_max_hz: float = 50.5
    # Battery dispatch optimisation (illustrative demo battery)
    battery_capacity_kwh: float = float(
        os.getenv("AIOPS_BATTERY_CAPACITY_KWH", "500"))
    battery_max_power_kw: float = float(
        os.getenv("AIOPS_BATTERY_MAX_POWER_KW", "150"))
    charts_dir: Path = BASE_DIR / "docs" / "assets"


settings = Settings()
