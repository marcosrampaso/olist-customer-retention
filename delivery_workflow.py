"""Evaluate an early carrier handoff checkpoint and size its possible operational gain."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score

from analysis import DELIVERY, SNAPSHOT, read_tables, require_unique
from delivery_risk import CAPACITIES, NUMERIC, TARGET, TEST_START, boosting, build_orders, daily_ranking, model_scores, route_baseline
from marketplace import APPROVED, CARRIER, EXTRA_FILES


HOLDOUT_START = pd.Timestamp("2018-07-01")
HOLDOUT_END = pd.Timestamp("2018-08-01")
DAY = pd.Timedelta(days=1)
SCAN_HOUR = pd.Timedelta(hours=8)
CHECKPOINT_NUMERIC = ["hours_to_deadline", "hours_since_handoff", "handoff_known"]
ROUTE = "Historical route rule"
FROZEN = "Original approval model"
REFRESHED = "Updated approval features"
CHECKPOINT = "Carrier checkpoint model"
EFFECTIVENESS = (0.10, 0.25, 0.40)


def build_checkpoints(orders, carrier_dates):
    """Score at 08:00 on the first scan at least 48 hours after approval."""
    rows = orders.copy()
    rows["check_at"] = (rows[APPROVED] + 2 * DAY - SCAN_HOUR).dt.ceil("D") + SCAN_HOUR
    rows["check_day"] = rows["check_at"].dt.normalize()
    rows["hours_to_deadline"] = (rows["promised_day"] + DAY - rows["check_at"]).dt.total_seconds() / 3600
    open_at_scan = rows[DELIVERY].isna() | rows[DELIVERY].gt(rows["check_at"])
    rows = rows.loc[open_at_scan & rows["hours_to_deadline"].ge(24)].copy()
    handoff = rows["order_id"].map(carrier_dates)
    seen = handoff.ge(rows[APPROVED]) & handoff.le(rows["check_at"])
    rows["handoff_known"] = seen.astype(int)
    rows["hours_since_handoff"] = ((rows["check_at"] - handoff).dt.total_seconds() / 3600).where(seen, -1)
    rows["recorded_late"] = rows[TARGET] & rows[DELIVERY].lt(SNAPSHOT)
    return rows


def compare_policies(test, scores):
    results = []
    days = pd.date_range(HOLDOUT_START, HOLDOUT_END - DAY)
    caught_daily = pd.DataFrame(index=days)
    for name in scores:
        ranked, position, places = daily_ranking(test, scores[name], "check_day")
        for capacity in CAPACITIES:
            reviewed = ranked.loc[position.lt(np.floor(places * capacity))]
            caught = int(reviewed[TARGET].sum())
            late = int(reviewed["recorded_late"].sum())
            results.append({
                "policy": name, "capacity": capacity, "reviewed": len(reviewed),
                "misses_flagged": caught, "late_deliveries_flagged": late, "other_misses_flagged": caught - late,
                "precision": caught / len(reviewed), "recall": caught / test[TARGET].sum(),
            })
            if capacity == 0.10:
                caught_daily[name] = reviewed.groupby("check_day")["recorded_late"].sum().reindex(days, fill_value=0)
    return pd.DataFrame(results), caught_daily


def block_interval(values):
    """Pair policies on the same days and preserve dependence within a week."""
    rng = np.random.default_rng(42)
    length = len(values)
    starts = rng.integers(0, length, (2_000, (length + 6) // 7))
    indices = ((starts[:, :, None] + np.arange(7)) % length).reshape(2_000, -1)[:, :length]
    return np.quantile(values[indices].sum(axis=1), [0.025, 0.975]).tolist()


def scenario_rows(queue):
    rows = []
    for result in queue.loc[queue["policy"].isin([ROUTE, FROZEN, CHECKPOINT])].itertuples():
        for rate in EFFECTIVENESS:
            avoided = result.late_deliveries_flagged * rate
            rows.append({
                "policy": result.policy, "capacity": result.capacity, "prevention_rate": rate,
                "reviews": result.reviewed, "flagged_late_deliveries": result.late_deliveries_flagged,
                "estimated_delays_avoided": round(avoided, 2),
                "break_even_review_cost_fraction": avoided / result.reviewed,
            })
    return pd.DataFrame(rows)


def render_queue(queue, output):
    rows = queue.loc[queue["capacity"].eq(0.10)]
    fig = Figure(figsize=(7.5, 3.8), facecolor="#edf2ef", layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor("#edf2ef")
    late = ax.barh(rows["policy"], rows["late_deliveries_flagged"], height=.5, color="#145b5f", label="Recorded late arrivals")
    totals = ax.barh(rows["policy"], rows["other_misses_flagged"], left=rows["late_deliveries_flagged"], height=.5,
                    color="#a3bdb5", label="Misses without recorded arrival by cutoff")
    ax.bar_label(late, label_type="center", color="white", weight="bold")
    ax.bar_label(totals, labels=rows["misses_flagged"].astype(str), padding=5, color="#122e3e", weight="bold")
    ax.set_xlim(0, rows["misses_flagged"].max() * 1.14)
    ax.invert_yaxis()
    ax.set_xlabel("Missed deadlines flagged")
    ax.set_title("July replay · same daily review limit", loc="left", fontweight="bold", pad=16)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.17), ncols=1)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.22)
    fig.savefig(output / "checkpoint-queue.png", dpi=160)


def main(data_dir, output):
    tables = read_tables(data_dir)
    tables["sellers"] = pd.read_csv(data_dir / EXTRA_FILES["sellers"])
    require_unique(tables["sellers"], ["seller_id"], "sellers")
    orders, _ = build_orders(tables, approval_end=HOLDOUT_END)
    carrier = tables["orders"].set_index("order_id")[CARRIER].pipe(pd.to_datetime)
    rows = build_checkpoints(orders, carrier)
    train = rows.loc[rows["check_day"].lt(HOLDOUT_START) & rows["promised_day"].lt(HOLDOUT_START)]
    test_period = rows["check_day"].ge(HOLDOUT_START) & rows["check_day"].lt(HOLDOUT_END)
    test = rows.loc[test_period & rows["promised_day"].lt(SNAPSHOT)]
    original_train = orders.loc[orders["promised_day"].lt(TEST_START)]
    scores = pd.DataFrame({
        ROUTE: route_baseline(train, test),
        FROZEN: model_scores(original_train, test, boosting()),
        REFRESHED: model_scores(train, test, boosting()),
        CHECKPOINT: model_scores(train, test, boosting(), NUMERIC + CHECKPOINT_NUMERIC),
    }, index=test.index)
    queue, daily = compare_policies(test, scores)
    scenarios = scenario_rows(queue)
    flag_counts = pd.crosstab(test["handoff_known"], test[TARGET], margins=False)
    summary = {
        "training_orders": len(train), "original_training_orders": len(original_train), "snapshot_exclusive": str(SNAPSHOT.date()),
        "holdout_start": str(HOLDOUT_START.date()), "holdout_end_exclusive": str(HOLDOUT_END.date()),
        "excluded_immature_test_deadlines": int((test_period & rows["promised_day"].ge(SNAPSHOT)).sum()),
        "test_orders": len(test), "test_misses": int(test[TARGET].sum()), "test_late_deliveries": int(test["recorded_late"].sum()),
        "test_approval_to_scan_hours_median": float((test["check_at"] - test[APPROVED]).dt.total_seconds().median() / 3600),
        "test_median_hours_to_deadline": float(test["hours_to_deadline"].median()),
        "handoff_at_scan": {
            name: {"orders": int(flag_counts.loc[status].sum()), "misses": int(flag_counts.loc[status, True])}
            for status, name in [(0, "unconfirmed"), (1, "confirmed")]
        },
        "average_precision": {name: average_precision_score(test[TARGET], scores[name]) for name in scores},
        "late_flags_gain_at_10pct_95pct_week_block_interval": {
            name: block_interval((daily[CHECKPOINT] - daily[name]).to_numpy()) for name in (ROUTE, FROZEN, REFRESHED)
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    queue.to_csv(output / "queue.csv", index=False)
    scenarios.to_csv(output / "impact.csv", index=False)
    browser_data = queue.loc[queue["policy"].isin([ROUTE, FROZEN, CHECKPOINT]),
                             ["policy", "capacity", "reviewed", "misses_flagged", "late_deliveries_flagged"]]
    (output / "scenarios.json").write_text(browser_data.to_json(orient="records", indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    render_queue(queue, output)
    print(f"Saved delivery workflow results to {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/delivery-workflow"))
    args = parser.parse_args()
    main(args.data_dir, args.output_dir)
