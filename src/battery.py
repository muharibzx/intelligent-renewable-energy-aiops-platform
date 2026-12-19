"""Battery dispatch optimisation (peak shaving / valley filling).

Given the next-hours net-load forecast, schedule battery charge/discharge
so the grid sees a flatter net load: charge when forecast net load is low
(renewables plentiful), discharge when it is high (evening peak).

Method: a transparent, deterministic threshold policy an operator can
audit - no black box. For every hour we compare the forecast net load
against the horizon median:

* net load above the 75th percentile -> discharge toward that level
  (reserving stored energy for the true peak instead of wasting it
  on merely above-average hours)
* net load below the median  -> charge, proportional to the headroom

Every step is clipped by the physical constraints: charge/discharge
power limit (kW), usable energy window (min/max state of charge) and
round-trip efficiency. The schedule is a *recommendation*; a human
operator approves it before anything is dispatched.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BatterySpec:
    capacity_kwh: float = 500.0        # nameplate energy capacity
    max_power_kw: float = 150.0        # charge/discharge power limit
    min_soc_pct: float = 20.0          # never discharge below this
    max_soc_pct: float = 90.0          # never charge above this
    efficiency: float = 0.92           # round-trip, applied on charge
    initial_soc_pct: float = 55.0      # starting state of charge

    def validate(self) -> None:
        if self.capacity_kwh <= 0 or self.max_power_kw <= 0:
            raise ValueError("capacity and power must be positive")
        if not (0 <= self.min_soc_pct < self.max_soc_pct <= 100):
            raise ValueError("require 0 <= min_soc < max_soc <= 100")
        if not (0 < self.efficiency <= 1):
            raise ValueError("efficiency must be in (0, 1]")
        if not (self.min_soc_pct <= self.initial_soc_pct <= self.max_soc_pct):
            raise ValueError("initial SoC outside usable window")


def optimise_dispatch(forecast: list[dict],
                      spec: BatterySpec | None = None) -> dict:
    """Build an hourly charge/discharge schedule from a net-load forecast.

    ``forecast`` rows need ``timestamp`` and ``predicted_net_load_kw``
    (the shape produced by :func:`src.forecast.forecast_next_hours`).
    Returns the schedule plus before/after peak metrics.
    """
    spec = spec or BatterySpec()
    spec.validate()
    if not forecast:
        return {"schedule": [], "metrics": _empty_metrics(spec)}

    loads = [float(row["predicted_net_load_kw"]) for row in forecast]
    ordered = sorted(loads)

    def quantile(q: float) -> float:
        pos = q * (len(ordered) - 1)
        low = int(pos)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)

    median = quantile(0.5)
    discharge_threshold = quantile(0.75)

    energy_kwh = spec.capacity_kwh * spec.initial_soc_pct / 100.0
    min_energy = spec.capacity_kwh * spec.min_soc_pct / 100.0
    max_energy = spec.capacity_kwh * spec.max_soc_pct / 100.0

    schedule: list[dict] = []
    charged = discharged = 0.0
    for row, net_load in zip(forecast, loads):
        delta = net_load - median          # >0 peak, <0 valley
        if net_load > discharge_threshold:  # discharge into the peak
            power = min(spec.max_power_kw,
                        net_load - discharge_threshold,
                        max(0.0, energy_kwh - min_energy))
            energy_kwh -= power            # 1-hour steps: kW == kWh
            discharged += power
            action = "discharge" if power > 0.01 else "hold"
            battery_kw = -power            # negative = supplying grid
        elif delta < 0:                    # charge from the valley
            room = max(0.0, max_energy - energy_kwh) / spec.efficiency
            power = min(spec.max_power_kw, -delta, room)
            energy_kwh += power * spec.efficiency
            charged += power
            action = "charge" if power > 0.01 else "hold"
            battery_kw = power             # positive = drawing from grid
        else:
            action, battery_kw = "hold", 0.0
        schedule.append({
            "timestamp": row["timestamp"],
            "forecast_net_load_kw": round(net_load, 2),
            "action": action,
            "battery_kw": round(battery_kw, 2) + 0.0,
            "grid_net_load_kw": round(net_load + battery_kw, 2),
            "soc_pct": round(100.0 * energy_kwh / spec.capacity_kwh, 2),
        })

    grid_loads = [row["grid_net_load_kw"] for row in schedule]
    metrics = {
        "battery_capacity_kwh": spec.capacity_kwh,
        "battery_max_power_kw": spec.max_power_kw,
        "soc_window_pct": [spec.min_soc_pct, spec.max_soc_pct],
        "initial_soc_pct": spec.initial_soc_pct,
        "final_soc_pct": schedule[-1]["soc_pct"],
        "peak_before_kw": round(max(loads), 2),
        "peak_after_kw": round(max(grid_loads), 2),
        "peak_reduction_kw": round(max(loads) - max(grid_loads), 2),
        "peak_reduction_pct": round(
            100.0 * (max(loads) - max(grid_loads)) / max(loads), 2)
        if max(loads) else 0.0,
        "valley_before_kw": round(min(loads), 2),
        "valley_after_kw": round(min(grid_loads), 2),
        "energy_charged_kwh": round(charged, 2),
        "energy_discharged_kwh": round(discharged, 2),
        "policy": "charge below median, discharge above 75th "
                  "percentile (peak reserve), "
                  "clipped by power, SoC window and efficiency; "
                  "operator approval required before dispatch",
    }
    return {"schedule": schedule, "metrics": metrics}


def _empty_metrics(spec: BatterySpec) -> dict:
    return {"battery_capacity_kwh": spec.capacity_kwh,
            "battery_max_power_kw": spec.max_power_kw,
            "peak_before_kw": 0.0, "peak_after_kw": 0.0,
            "peak_reduction_kw": 0.0, "peak_reduction_pct": 0.0,
            "energy_charged_kwh": 0.0, "energy_discharged_kwh": 0.0}
