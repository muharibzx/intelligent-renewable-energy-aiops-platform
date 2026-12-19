"""Tests for battery dispatch optimisation and SVG chart generation."""
import pytest

from src.battery import BatterySpec, optimise_dispatch
from src.charts import bar_chart, line_chart


def _forecast(loads):
    return [{"timestamp": f"2026-12-01T{hour:02d}:00:00",
             "predicted_net_load_kw": float(load)}
            for hour, load in enumerate(loads)]


# A valley-then-peak day: charge early, discharge into the evening peak.
DAY = [100, 90, 80, 90, 120, 180, 260, 340, 400, 420, 380, 300]


def test_dispatch_shaves_peak():
    result = optimise_dispatch(_forecast(DAY))
    metrics = result["metrics"]
    assert metrics["peak_before_kw"] == 420
    assert metrics["peak_after_kw"] < metrics["peak_before_kw"]
    assert metrics["peak_reduction_kw"] > 0
    assert metrics["energy_discharged_kwh"] > 0


def test_dispatch_respects_soc_window_and_power():
    spec = BatterySpec(capacity_kwh=200, max_power_kw=60,
                       min_soc_pct=25, max_soc_pct=85,
                       initial_soc_pct=50)
    result = optimise_dispatch(_forecast(DAY * 2), spec)
    for row in result["schedule"]:
        assert 25 - 0.01 <= row["soc_pct"] <= 85 + 0.01
        assert abs(row["battery_kw"]) <= 60 + 0.01


def test_dispatch_grid_load_is_consistent():
    result = optimise_dispatch(_forecast(DAY))
    for row in result["schedule"]:
        assert row["grid_net_load_kw"] == pytest.approx(
            row["forecast_net_load_kw"] + row["battery_kw"], abs=0.02)
        if row["action"] == "charge":
            assert row["battery_kw"] > 0
        if row["action"] == "discharge":
            assert row["battery_kw"] < 0


def test_dispatch_valley_filling_reserves_headroom():
    # Deep solar valley late in the horizon: battery must not sit full
    # through it — it charges at the valley hour and raises the valley.
    loads = [300, 290, 280, 270, 260, 250, 240, 230, 220, 210,
             200, 190, 180, 170, 160, 200, 260, 340, 420, 400,
             360, 320, 300, 290]
    result = optimise_dispatch(_forecast(loads))
    metrics = result["metrics"]
    assert metrics["charge_gain"] == 1.0
    assert metrics["discharge_gain"] == 1.0
    assert metrics["valley_after_kw"] > metrics["valley_before_kw"]
    valley_row = result["schedule"][14]
    assert valley_row["action"] == "charge"
    assert valley_row["battery_kw"] > 0
    assert valley_row["grid_net_load_kw"] > valley_row["forecast_net_load_kw"]
    # Defensible valley wording: note names the trough hour charge and
    # the new minimum hour, not just the min-to-min difference.
    assert metrics["valley_forecast_timestamp"].endswith("T14:00:00")
    assert metrics["valley_charge_kw"] == valley_row["battery_kw"]
    assert metrics["valley_new_min_kw"] == metrics["valley_after_kw"]
    assert "14:00 charges" in metrics["valley_note"]
    assert "new minimum is" in metrics["valley_note"]
    assert "not the" in metrics["valley_note"]


def test_dispatch_empty_forecast():
    result = optimise_dispatch([])
    assert result["schedule"] == []
    assert result["metrics"]["peak_reduction_kw"] == 0.0


def test_dispatch_flat_forecast_holds():
    result = optimise_dispatch(_forecast([200] * 12))
    assert all(row["action"] == "hold" for row in result["schedule"])
    assert result["metrics"]["peak_reduction_kw"] == 0.0


def test_invalid_battery_spec_rejected():
    with pytest.raises(ValueError):
        optimise_dispatch(_forecast(DAY), BatterySpec(capacity_kwh=0))
    with pytest.raises(ValueError):
        optimise_dispatch(_forecast(DAY),
                          BatterySpec(min_soc_pct=90, max_soc_pct=20))
    with pytest.raises(ValueError):
        optimise_dispatch(_forecast(DAY), BatterySpec(efficiency=1.5))


def test_line_chart_svg():
    svg = line_chart({"Load": [1, 2, 3], "Solar": [0, 5, 1]},
                     "Test chart", y_label="kW")
    assert svg.startswith("<svg")
    assert "Test chart" in svg and "Load" in svg and "Solar" in svg
    assert svg.count("<polyline") == 2


def test_bar_chart_svg_signed():
    svg = bar_chart([50, -80, 0, 30], "Battery", y_label="kW")
    assert svg.startswith("<svg") and "Battery" in svg
    assert svg.count("<rect") >= 5  # background + 4 bars


def test_charts_reject_empty():
    with pytest.raises(ValueError):
        line_chart({}, "empty")
    with pytest.raises(ValueError):
        bar_chart([], "empty")
