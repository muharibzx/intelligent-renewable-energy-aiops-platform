"""Reproducible synthetic renewable-grid data generator.

The dataset is SYNTHETIC and clearly labelled as such. It simulates one
distribution-level micro-grid with solar PV, wind, battery storage and load,
sampled hourly. It is used to demonstrate and test the AIOps pipeline; it is
not measured data from a live utility grid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Plant nameplate capacities — the single source of truth, mirrored in
# the dashboard diagram/DER table (docs/index.html).
SOLAR_CAPACITY_KWP = 340.0
WIND_CAPACITY_KW = 190.0

COLUMNS = [
    "timestamp", "solar_kw", "wind_kw", "load_kw", "temperature_c",
    "cloud_cover_pct", "wind_speed_ms", "battery_soc_pct",
    "voltage_v", "frequency_hz",
]


def generate_grid_data(days: int = 30, seed: int = 42,
                       start: str = "2026-11-01 00:00",
                       inject_anomalies: bool = True) -> pd.DataFrame:
    """Generate hourly synthetic grid telemetry for ``days`` days."""
    rng = np.random.default_rng(seed)
    hours = days * 24
    ts = pd.date_range(start=start, periods=hours, freq="h")
    hour = ts.hour.to_numpy(dtype=float)
    day_index = np.arange(hours) // 24

    # Weather drivers -------------------------------------------------------
    cloud = np.clip(45 + 30 * np.sin(2 * np.pi * day_index / 9.0)
                    + rng.normal(0, 14, hours), 0, 100)
    temperature = 24 + 7 * np.sin(2 * np.pi * (hour - 9) / 24) \
        + rng.normal(0, 1.6, hours)
    wind_speed = np.clip(5.5 + 2.2 * np.sin(2 * np.pi * day_index / 6.0 + 1.0)
                         + rng.normal(0, 1.7, hours), 0.2, 16)

    # Solar: bell curve peaking at 13:00, reduced by cloud cover -----------
    solar_profile = np.exp(-0.5 * ((hour - 13) / 3.4) ** 2)
    solar = SOLAR_CAPACITY_KWP * solar_profile * (1 - 0.75 * cloud / 100) \
        + rng.normal(0, 5, hours)
    solar = np.where((hour < 6) | (hour > 19), rng.normal(0, 1.2, hours), solar)
    solar = np.clip(solar, 0, None)

    # Wind: cubic-ish response to wind speed, capped at rated power --------
    wind = WIND_CAPACITY_KW * np.clip((wind_speed / 12.0) ** 2, 0, 1) \
        + rng.normal(0, 6, hours)
    wind = np.clip(wind, 0, WIND_CAPACITY_KW)

    # Load: morning + evening peaks, hotter days use more ------------------
    load = (300
            + 90 * np.exp(-0.5 * ((hour - 9) / 2.6) ** 2)
            + 150 * np.exp(-0.5 * ((hour - 19) / 2.4) ** 2)
            + 4.5 * np.maximum(temperature - 26, 0)
            + rng.normal(0, 13, hours))
    load = np.clip(load, 140, None)

    # Battery state of charge follows surplus/deficit ----------------------
    net = load - solar - wind
    soc = np.empty(hours)
    level = 55.0
    for i in range(hours):
        level -= net[i] / 400.0         # discharge on deficit, charge on surplus
        level += (55.0 - level) * 0.03  # operator keeps SoC near mid-range
        level = float(np.clip(level, 8, 98))
        soc[i] = level

    # Voltage / frequency wobble around nominal 400 V / 50 Hz --------------
    voltage = 400 - 0.014 * net + rng.normal(0, 2.0, hours)
    frequency = 50 - 0.0007 * net + rng.normal(0, 0.03, hours)

    df = pd.DataFrame({
        "timestamp": ts,
        "solar_kw": np.round(solar, 2),
        "wind_kw": np.round(wind, 2),
        "load_kw": np.round(load, 2),
        "temperature_c": np.round(temperature, 2),
        "cloud_cover_pct": np.round(cloud, 2),
        "wind_speed_ms": np.round(wind_speed, 2),
        "battery_soc_pct": np.round(soc, 2),
        "voltage_v": np.round(voltage, 2),
        "frequency_hz": np.round(frequency, 3),
    })

    if inject_anomalies and hours > 650:
        # A few deliberate faults so anomaly detection has something to find.
        df.loc[150, "voltage_v"] = 452.0            # over-voltage event
        df.loc[151, "voltage_v"] = 447.0
        df.loc[320, "frequency_hz"] = 48.9          # frequency dip
        df.loc[470, "solar_kw"] = 4.0               # inverter trip, 14:00
        # NOTE: do not move the timestamp — that created a duplicate
        # 13:00 row which cleaning then dropped, deleting the fault.
        df.loc[600, "load_kw"] = df.loc[600, "load_kw"] * 1.85  # load spike
        df.loc[601, "load_kw"] = df.loc[601, "load_kw"] * 1.7

    return df[COLUMNS]


def save_sample_data(path: Path, days: int = 30, seed: int = 42) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_grid_data(days=days, seed=seed).to_csv(path, index=False)
    return path


if __name__ == "__main__":
    from .config import settings
    out = save_sample_data(settings.data_path, seed=settings.random_seed)
    print(f"Synthetic sample data written to {out}")
