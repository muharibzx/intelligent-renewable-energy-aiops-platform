"""Data-processing pipeline: load -> clean -> feature engineering -> split.

This is the "Data Acquisition & Processing Pipeline" from the presentation,
implemented as testable functions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data_generator import COLUMNS, generate_grid_data

NUMERIC_COLUMNS = [c for c in COLUMNS if c != "timestamp"]

FEATURE_COLUMNS = [
    "hour", "day_of_week", "is_weekend", "hour_sin", "hour_cos",
    "temperature_c", "cloud_cover_pct", "wind_speed_ms",
    "solar_lag_1", "wind_lag_1", "load_lag_1", "load_lag_24",
    "renewable_lag_1", "net_load_lag_1", "net_load_roll_6",
    "battery_soc_pct",
]
TARGET_COLUMN = "net_load_kw"


def load_data(path: Path | None = None, seed: int = 42) -> pd.DataFrame:
    """Load grid telemetry from CSV, or generate synthetic data if absent."""
    if path is not None and Path(path).exists():
        return pd.read_csv(path, parse_dates=["timestamp"])
    return generate_grid_data(seed=seed)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, de-duplicate, sort and repair missing/invalid readings."""
    df = df.copy()
    missing_cols = [c for c in COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("timestamp").drop_duplicates(subset="timestamp")

    # Physical sanity clips (sensor glitches outside these are repaired).
    df["solar_kw"] = df["solar_kw"].clip(lower=0)
    df["wind_kw"] = df["wind_kw"].clip(lower=0)
    df["load_kw"] = df["load_kw"].clip(lower=0)
    df["cloud_cover_pct"] = df["cloud_cover_pct"].clip(0, 100)
    df["battery_soc_pct"] = df["battery_soc_pct"].clip(0, 100)

    # Repair missing readings: time-interpolate, then forward/back fill.
    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].interpolate(
        method="linear", limit_direction="both").ffill().bfill()
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer model features and the net-load target."""
    df = df.copy()
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.map(lambda t: t.weekday())
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["renewable_kw"] = df["solar_kw"] + df["wind_kw"]
    df[TARGET_COLUMN] = df["load_kw"] - df["renewable_kw"]
    df["renewable_share_pct"] = (
        100 * df["renewable_kw"] / df["load_kw"].replace(0, np.nan)).fillna(0)

    df["solar_lag_1"] = df["solar_kw"].shift(1)
    df["wind_lag_1"] = df["wind_kw"].shift(1)
    df["load_lag_1"] = df["load_kw"].shift(1)
    df["load_lag_24"] = df["load_kw"].shift(24)
    df["renewable_lag_1"] = df["renewable_kw"].shift(1)
    df["net_load_lag_1"] = df[TARGET_COLUMN].shift(1)
    df["net_load_roll_6"] = df[TARGET_COLUMN].shift(1).rolling(6).mean()
    return df


def prepare_dataset(path: Path | None = None, seed: int = 42) -> pd.DataFrame:
    """Full pipeline: load -> clean -> features -> drop warm-up rows."""
    df = add_features(clean_data(load_data(path, seed=seed)))
    return df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, test_ratio: float = 0.2):
    """Time-ordered train/test split (no shuffling: future must not leak)."""
    split_at = int(len(df) * (1 - test_ratio))
    return df.iloc[:split_at].copy(), df.iloc[split_at:].copy()
