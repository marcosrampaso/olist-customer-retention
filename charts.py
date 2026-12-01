"""Render shareable PNGs from the analysis's aggregate tables."""

import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


INK = "#182E3A"
MUTED = "#405867"
PAPER = "#F7FBFA"
GRID = "#D0DEDF"
TEAL = "#08746A"
BLUE = "#23519B"


def _read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _chart(title, subtitle, *, height, left=0.13, bottom=0.17, top=0.77):
    figure = Figure(figsize=(5.6, height), facecolor=PAPER)
    figure.subplots_adjust(left=left, right=0.94, bottom=bottom, top=top)
    figure.text(0.045, 0.94, title, color=INK, size=18, weight="bold", va="top")
    figure.text(0.045, 0.84, subtitle, color=MUTED, size=12, va="top")
    axes = figure.add_subplot(facecolor=PAPER)
    axes.set_axisbelow(True)
    axes.tick_params(axis="both", length=0, colors=MUTED, labelsize=12, pad=6)
    for spine in axes.spines.values():
        spine.set_visible(False)
    return figure, axes


def _percent_axis(axes, *, orientation="y"):
    axis = axes.yaxis if orientation == "y" else axes.xaxis
    axis.set_major_locator(MaxNLocator(nbins=4))
    axis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    axes.grid(axis=orientation, color=GRID, linewidth=0.8)


def _repurchase_horizons(output_dir):
    rows = sorted(
        _read_table(output_dir / "repurchase_horizons.csv"),
        key=lambda row: int(row["horizon_days"]),
    )
    rates = [float(row["rate"]) for row in rows]
    labels = [f'{row["horizon_days"]} days' for row in rows]
    customers = int(rows[0]["customers"])
    figure, axes = _chart(
        "Repurchase by follow-up window",
        f"After first delivery for the same {customers:,} buyers",
        height=3.5,
    )
    bars = axes.bar(range(len(rows)), rates, width=0.57, color=TEAL)
    axes.set_xticks(range(len(rows)), labels)
    axes.set_ylim(0, max(max(rates) * 1.35, 0.012))
    _percent_axis(axes)

    axes.bar_label(
        bars,
        labels=[f"{rate:.2%}" for rate in rates],
        padding=5,
        color=INK,
        fontsize=13,
        weight="bold",
    )
    figure.savefig(output_dir / "repurchase-horizons.png", dpi=180)


def _repurchase_cohorts(output_dir):
    rows = sorted(_read_table(output_dir / "cohorts.csv"), key=lambda row: row["cohort_month"])
    positions = list(range(len(rows)))
    rates = [float(row["rate"]) for row in rows]
    lower = [float(row["ci_low"]) for row in rows]
    upper = [float(row["ci_high"]) for row in rows]
    figure, axes = _chart(
        "90-day repurchase by cohort",
        "Buyers grouped by first delivery month",
        height=3.9,
        bottom=0.24,
    )
    band = axes.fill_between(positions, lower, upper, color=TEAL, alpha=0.18)
    line, = axes.plot(positions, rates, color=TEAL, linewidth=2, marker="o", markersize=4)

    tick_count = min(len(positions), 5)
    tick_step = (len(positions) - 1) / max(tick_count - 1, 1)
    ticks = [round(index * tick_step) for index in range(tick_count)]
    months = [rows[i]["cohort_month"][:7].split("-") for i in ticks]
    axes.set_xticks(ticks, [f"{month}/{year[-2:]}" for year, month in months])
    axes.set_ylim(0, max(max(upper) * 1.15, 0.012))
    _percent_axis(axes)
    figure.legend(
        [line, band],
        ["Observed rate", "95% confidence interval"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncols=2,
        frameon=False,
        fontsize=11,
        labelcolor=MUTED,
    )
    figure.savefig(output_dir / "repurchase-cohorts.png", dpi=180)


def _model_comparison(output_dir):
    rows = {row["model"]: row for row in _read_table(output_dir / "model_metrics.csv")}
    names = ["Prevalence", "Segment rate", "Logistic regression", "Gradient boosting"]
    specs = [
        ("average_precision", "Average precision", TEAL, "o", -0.16),
        ("precision_at_10pct", "Precision in top 10%", BLUE, "s", 0.16),
    ]
    figure, axes = _chart(
        "Repurchase model comparison",
        "90-day ranking on later delivery cohorts",
        height=4.65,
        left=0.34,
        bottom=0.22,
        top=0.76,
    )
    handles = []
    max_rate = max(float(rows[name][metric]) for name in names for metric, *_ in specs)
    for metric, label, color, marker, offset in specs:
        rates = [float(rows[name][metric]) for name in names]
        positions = [index + offset for index in range(len(names))]
        axes.hlines(positions, 0, rates, color=color, linewidth=1.2, alpha=0.65)
        dots = axes.scatter(rates, positions, color=color, marker=marker, s=37, label=label, zorder=3)
        handles.append(dots)
        for rate, position in zip(rates, positions):
            axes.annotate(
                f"{rate:.2%}",
                (rate, position),
                xytext=(6, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                color=INK,
                fontsize=11,
            )

    axes.set_yticks(range(len(names)), names)
    axes.set_ylim(len(names) - 0.5, -0.5)
    axes.set_xlim(0, max(max_rate * 1.33, 0.014))
    _percent_axis(axes, orientation="x")
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncols=2,
        frameon=False,
        fontsize=11,
        labelcolor=MUTED,
    )
    figure.savefig(output_dir / "model-comparison.png", dpi=180)


def render_charts(output_dir):
    """Render the horizon, cohort, and model comparison tables in place."""
    output_dir = Path(output_dir)
    _repurchase_horizons(output_dir)
    _repurchase_cohorts(output_dir)
    _model_comparison(output_dir)
