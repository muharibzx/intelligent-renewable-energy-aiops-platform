"""Dependency-free SVG chart generation for reports and the README.

Charts are rendered as plain SVG text (no matplotlib needed), so they
render natively on GitHub and in any browser. Colours follow the
presentation's camel & cream palette.
"""
from __future__ import annotations

from pathlib import Path

PALETTE = {
    "cream": "#F4EBDD", "camel": "#C19A6B", "mocha": "#493629",
    "olive": "#73785B", "charcoal": "#292722", "red": "#B3261E",
    "amber": "#E6A100", "blue": "#3E6B8C",
}


def _scale(values: list[float], lo: float, hi: float,
           pad_frac: float = 0.08) -> tuple[float, float]:
    vmin, vmax = min(values), max(values)
    span = (vmax - vmin) or 1.0
    return vmin - span * pad_frac, vmax + span * pad_frac


def line_chart(series: dict[str, list[float]], title: str,
               y_label: str = "", width: int = 880, height: int = 360,
               colours: list[str] | None = None) -> str:
    """Multi-series line chart as an SVG string."""
    colours = colours or [PALETTE["mocha"], PALETTE["olive"],
                          PALETTE["camel"], PALETTE["blue"]]
    left, right, top, bottom = 64, 16, 44, 36
    plot_w, plot_h = width - left - right, height - top - bottom
    all_values = [v for values in series.values() for v in values]
    if not all_values:
        raise ValueError("line_chart needs at least one value")
    vmin, vmax = _scale(all_values, 0, 0)
    n = max(len(v) for v in series.values())

    def x(i: int) -> float:
        return left + (plot_w * i / max(n - 1, 1))

    def y(v: float) -> float:
        return top + plot_h * (1 - (v - vmin) / (vmax - vmin))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui,Arial,sans-serif">',
        f'<rect width="{width}" height="{height}" fill="{PALETTE["cream"]}"/>',
        f'<text x="{left}" y="26" font-size="17" font-weight="bold" '
        f'fill="{PALETTE["mocha"]}">{title}</text>',
    ]
    for step in range(5):  # horizontal gridlines + y labels
        value = vmin + (vmax - vmin) * step / 4
        yy = y(value)
        parts.append(
            f'<line x1="{left}" y1="{yy:.1f}" x2="{width - right}" '
            f'y2="{yy:.1f}" stroke="#D8C9AE" stroke-width="1"/>'
            f'<text x="{left - 8}" y="{yy + 4:.1f}" font-size="11" '
            f'text-anchor="end" fill="{PALETTE["charcoal"]}">'
            f'{value:,.0f}</text>')
    if y_label:
        parts.append(
            f'<text x="16" y="{top + plot_h / 2:.0f}" font-size="12" '
            f'fill="{PALETTE["charcoal"]}" text-anchor="middle" '
            f'transform="rotate(-90 16 {top + plot_h / 2:.0f})">'
            f'{y_label}</text>')
    legend_x = left
    for idx, (name, values) in enumerate(series.items()):
        colour = colours[idx % len(colours)]
        points = " ".join(f"{x(i):.1f},{y(v):.1f}"
                          for i, v in enumerate(values))
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{colour}" '
            f'stroke-width="2.4" stroke-linejoin="round"/>')
        parts.append(
            f'<rect x="{legend_x}" y="{height - 24}" width="14" height="4" '
            f'fill="{colour}"/><text x="{legend_x + 19}" y="{height - 19}" '
            f'font-size="12" fill="{PALETTE["charcoal"]}">{name}</text>')
        legend_x += 24 + 8 * len(name) + 46
    parts.append("</svg>")
    return "\n".join(parts)


def bar_chart(values: list[float], title: str, y_label: str = "",
              width: int = 880, height: int = 320,
              positive: str | None = None, negative: str | None = None) -> str:
    """Signed bar chart (e.g. battery charge +, discharge -)."""
    positive = positive or PALETTE["olive"]
    negative = negative or PALETTE["camel"]
    left, right, top, bottom = 64, 16, 44, 36
    plot_w, plot_h = width - left - right, height - top - bottom
    if not values:
        raise ValueError("bar_chart needs at least one value")
    vmin = min(0.0, min(values))
    vmax = max(0.0, max(values))
    span = (vmax - vmin) or 1.0
    vmin -= span * 0.08
    vmax += span * 0.08

    def y(v: float) -> float:
        return top + plot_h * (1 - (v - vmin) / (vmax - vmin))

    bar_w = plot_w / len(values) * 0.72
    step = plot_w / len(values)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui,Arial,sans-serif">',
        f'<rect width="{width}" height="{height}" fill="{PALETTE["cream"]}"/>',
        f'<text x="{left}" y="26" font-size="17" font-weight="bold" '
        f'fill="{PALETTE["mocha"]}">{title}</text>',
        f'<line x1="{left}" y1="{y(0):.1f}" x2="{width - right}" '
        f'y2="{y(0):.1f}" stroke="{PALETTE["mocha"]}" stroke-width="1.4"/>',
    ]
    for step_i in range(5):
        value = vmin + (vmax - vmin) * step_i / 4
        parts.append(
            f'<text x="{left - 8}" y="{y(value) + 4:.1f}" font-size="11" '
            f'text-anchor="end" fill="{PALETTE["charcoal"]}">'
            f'{value:,.0f}</text>')
    if y_label:
        parts.append(
            f'<text x="16" y="{top + plot_h / 2:.0f}" font-size="12" '
            f'fill="{PALETTE["charcoal"]}" text-anchor="middle" '
            f'transform="rotate(-90 16 {top + plot_h / 2:.0f})">'
            f'{y_label}</text>')
    for i, value in enumerate(values):
        bx = left + i * step + (step - bar_w) / 2
        by, bh = min(y(value), y(0)), abs(y(value) - y(0))
        colour = positive if value >= 0 else negative
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" '
            f'height="{max(bh, 1):.1f}" rx="2" fill="{colour}"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def generate_charts(df, forecast: list[dict], dispatch: dict,
                    out_dir: Path) -> list[Path]:
    """Write the three evidence charts used in README/docs. Returns paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    recent = df.tail(24 * 7)  # last 7 days of history
    written = []

    history = line_chart(
        {"Load": recent["load_kw"].tolist(),
         "Solar": recent["solar_kw"].tolist(),
         "Wind": recent["wind_kw"].tolist(),
         "Net load": recent["net_load_kw"].tolist()},
        "Grid telemetry - last 7 days (synthetic)", y_label="kW")
    path = out_dir / "telemetry-history.svg"
    path.write_text(history, encoding="utf-8")
    written.append(path)

    schedule = dispatch["schedule"]
    forecast_chart = line_chart(
        {"Forecast net load": [r["forecast_net_load_kw"] for r in schedule],
         "After battery dispatch": [r["grid_net_load_kw"] for r in schedule]},
        "Next 24h net-load forecast vs battery dispatch", y_label="kW",
        colours=[PALETTE["red"], PALETTE["olive"]])
    path = out_dir / "forecast-dispatch.svg"
    path.write_text(forecast_chart, encoding="utf-8")
    written.append(path)

    battery_chart = bar_chart(
        [r["battery_kw"] for r in schedule],
        "Battery schedule - charge (+) / discharge (-)", y_label="kW")
    path = out_dir / "battery-schedule.svg"
    path.write_text(battery_chart, encoding="utf-8")
    written.append(path)
    return written
