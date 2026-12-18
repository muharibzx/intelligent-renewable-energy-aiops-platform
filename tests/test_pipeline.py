import numpy as np
import pandas as pd
import pytest

from src.data_generator import COLUMNS, generate_grid_data
from src.pipeline import (FEATURE_COLUMNS, TARGET_COLUMN, add_features,
                          chronological_split, clean_data, prepare_dataset)


def test_generator_shape_columns_and_ranges():
    df = generate_grid_data(days=10, seed=1)
    assert list(df.columns) == COLUMNS
    assert len(df) == 240
    assert (df["solar_kw"] >= 0).all()
    assert (df["load_kw"] > 0).all()
    assert df["battery_soc_pct"].between(0, 100).all()
    assert df["timestamp"].is_monotonic_increasing


def test_generator_is_reproducible():
    a = generate_grid_data(days=5, seed=7)
    b = generate_grid_data(days=5, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_clean_repairs_missing_and_duplicates():
    df = generate_grid_data(days=5, seed=2)
    df.loc[10, "solar_kw"] = np.nan
    df.loc[20, "load_kw"] = np.nan
    df = pd.concat([df, df.iloc[[30]]], ignore_index=True)  # duplicate ts
    cleaned = clean_data(df)
    assert cleaned["timestamp"].is_unique
    assert not cleaned[["solar_kw", "load_kw"]].isna().any().any()


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError):
        clean_data(pd.DataFrame({"timestamp": ["2026-01-01"]}))


def test_features_net_load_definition():
    df = add_features(clean_data(generate_grid_data(days=5, seed=3)))
    expected = df["load_kw"] - df["solar_kw"] - df["wind_kw"]
    pd.testing.assert_series_equal(df[TARGET_COLUMN], expected,
                                   check_names=False)
    for col in FEATURE_COLUMNS:
        assert col in df.columns


def test_prepare_and_chronological_split():
    df = prepare_dataset(seed=42)
    assert len(df) > 500
    assert not df[FEATURE_COLUMNS].isna().any().any()
    train, test = chronological_split(df)
    assert train["timestamp"].max() < test["timestamp"].min()
    assert len(test) == pytest.approx(len(df) * 0.2, abs=1)
