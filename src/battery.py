"""Battery dispatch optimisation (peak shaving / valley filling).

Given the next-hours net-load forecast, schedule battery charge/discharge
so the grid sees a flatter net load: charge when forecast net load is low
(renewables plentiful), discharge when it is high (evening peak).

Method: a transparent, deterministic threshold policy an operator can
audit - no black box. For every hour we compare the forecast net load
against the horizon median:

* net load above the 75th percentile -> discharge the gap above that
  level (reserving stored energy for the true peak instead of wasting
  it on merely above-average hours)
* net load below the median  -> charge the headroom below it

Gain is exactly 1.0 on both sides — the same policy the browser
dashboard uses (the browser applies it to its analytic JS profile,
the API to the Random Forest forecast, so schedules differ).

Valley reserve: before the deepest forecast valley hour, charging is
capped so at least one full-power hour of headroom remains — the
battery must not sit full through the solar trough it was meant to
absorb (valley filling).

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
    charge_gain: float = 1.0           # x headroom below median
    discharge_gain: float = 1.0        # x gap above 75th percentile

    def validate(self) -> None:
        if self.capacity_kwh <= 0 or self.max_power_kw <= 0:
            raise ValueError("capacity and power must be positive")
        if not (0 <= self.min_soc_pct < self.max_soc_pct <= 100):
            raise ValueError("require 0 <= min_soc < max_soc <= 100")
        if not (0 < self.efficiency <= 1):
            raise ValueError("efficiency must be in (0, 1]")
        if not (self.min_soc_pct <= self.initial_soc_pct <= self.max_soc_pct):
            raise ValueError("initial SoC outside usable window")
        if self.charge_gain <= 0 or self.discharge_gain <= 0:
            raise ValueError("dispatch gains must be positive")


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

    # Valley reserve: cap charging before the deepest valley hour so
    # headroom remains to absorb it instead of sitting at max SoC.
    valley_index = min(range(len(loads)), key=lambda i: loads[i])
    # Release half the reserve 1 hour before the valley so charging
    # ramps into it without filling up before the valley hour itself.
    reserve_release = max(0, valley_index - 1)
    reserve_kwh = min(spec.max_power_kw * spec.efficiency,
                      max_energy - min_energy)
    pre_valley_cap = max_energy - reserve_kwh

    schedule: list[dict] = []
    charged = discharged = 0.0
    for i, (row, net_load) in enumerate(zip(forecast, loads)):
        delta = net_load - median          # >0 peak, <0 valley
        if net_load > discharge_threshold:  # discharge into the peak
            power = min(spec.max_power_kw,
                        (net_load - discharge_threshold)
                        * spec.discharge_gain,
                        max(0.0, energy_kwh - min_energy))
            energy_kwh -= power            # 1-hour steps: kW == kWh
            discharged += power
            action = "discharge" if power > 0.01 else "hold"
            battery_kw = -power            # negative = supplying grid
        elif delta < 0:                    # charge from the valley
            cap = (pre_valley_cap if i < reserve_release
                   else max_energy - reserve_kwh / 2
                   if i == reserve_release and valley_index > 0
                   else max_energy)
            room = max(0.0, cap - energy_kwh) / spec.efficiency
            power = min(spec.max_power_kw, -delta * spec.charge_gain, room)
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
    valley_row = schedule[valley_index]
    new_min_index = min(range(len(grid_loads)), key=lambda i: grid_loads[i])
    new_min_row = schedule[new_min_index]
    # Defensible valley wording: valley_filled_kw is only the change in
    # the horizon minimum (min grid - min forecast), and the two minima
    # are usually different hours. Lead with what actually happened at
    # the deepest forecast hour and at the new minimum hour instead.
    valley_note = (
        f"Deepest forecast valley {str(valley_row['timestamp'])[11:16]} "
        f"charges {max(valley_row['battery_kw'], 0.0):.0f} kW "
        f"({valley_row['forecast_net_load_kw']:.0f} -> "
        f"{valley_row['grid_net_load_kw']:.0f} kW grid load); the new "
        f"minimum is {str(new_min_row['timestamp'])[11:16]} at "
        f"{new_min_row['grid_net_load_kw']:.0f} kW, only "
        f"{new_min_row['grid_net_load_kw'] - new_min_row['forecast_net_load_kw']:.0f} kW "
        f"above that hour's own forecast. valley_filled_kw is just "
        f"min(grid) - min(forecast) across different hours, not the "
        f"lift at the trough hour.")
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
        "valley_filled_kw": round(min(grid_loads) - min(loads), 2),
        "valley_reserve_kwh": round(reserve_kwh, 2),
        "valley_forecast_timestamp": str(valley_row["timestamp"]),
        "valley_charge_kw": round(max(valley_row["battery_kw"], 0.0), 2),
        "valley_grid_kw": valley_row["grid_net_load_kw"],
        "valley_new_min_timestamp": str(new_min_row["timestamp"]),
        "valley_new_min_kw": new_min_row["grid_net_load_kw"],
        "valley_new_min_lift_kw": round(
            new_min_row["grid_net_load_kw"]
            - new_min_row["forecast_net_load_kw"], 2),
        "valley_note": valley_note,
        "charge_gain": spec.charge_gain,
        "discharge_gain": spec.discharge_gain,
        "energy_charged_kwh": round(charged, 2),
        "energy_discharged_kwh": round(discharged, 2),
        "policy": "charge headroom below median, discharge gap "
                  "above 75th percentile (peak reserve, gain 1.0), "
                  "valley headroom reserved before the deepest "
                  "valley hour, clipped by power, SoC window and "
                  "efficiency; operator approval required",
    }
    return {"schedule": schedule, "metrics": metrics}


def _empty_metrics(spec: BatterySpec) -> dict:
    return {"battery_capacity_kwh": spec.capacity_kwh,
            "battery_max_power_kw": spec.max_power_kw,
            "peak_before_kw": 0.0, "peak_after_kw": 0.0,
            "peak_reduction_kw": 0.0, "peak_reduction_pct": 0.0,
            "energy_charged_kwh": 0.0, "energy_discharged_kwh": 0.0}
