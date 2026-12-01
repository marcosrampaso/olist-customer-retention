"""Replay a daily delivery-risk queue using only fields available at approval."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analysis import COHORT_START, DELIVERY, PROMISE, PURCHASE, SNAPSHOT, read_tables, require_unique
from marketplace import APPROVED, EXTRA_FILES, order_item_features


TEST_START = pd.Timestamp("2018-04-01")
TEST_END = pd.Timestamp("2018-07-01")
CAPACITIES = (0.05, 0.10, 0.20)
TARGET = "missed_promise"
NUMERIC = ["promise_days", "approval_hours", "item_count", "seller_count", "log_value", "freight_share"]
CATEGORICAL = ["origin", "destination", "weekday"]
MODELS = ["Route and lead time", "Logistic regression", "Gradient boosting"]


def build_orders(tables, approval_end=TEST_END):
    orders = tables["orders"].copy()
    for column in (PURCHASE, APPROVED, DELIVERY, PROMISE):
        orders[column] = pd.to_datetime(orders[column])
    orders["approval_day"] = orders[APPROVED].dt.normalize()
    orders["promised_day"] = orders[PROMISE].dt.normalize()
    eligible = (
        orders[APPROVED].ge(orders[PURCHASE])
        & orders["approval_day"].ge(COHORT_START)
        & orders["approval_day"].lt(approval_end)
        & orders["promised_day"].ge(orders["approval_day"])
    )
    contradictory = orders[DELIVERY].lt(orders[APPROVED]) | (
        orders[DELIVERY].isna() & orders["order_status"].eq("delivered")
    )
    quality = {
        "contradictory_delivery_rows_excluded": int((eligible & contradictory).sum()),
        "test_deadlines_after_snapshot_excluded": int((eligible & ~contradictory
            & orders["approval_day"].ge(TEST_START) & orders["promised_day"].ge(SNAPSHOT)).sum()),
    }
    rows = orders.loc[eligible & ~contradictory].merge(
        tables["customers"][["customer_id", "customer_state"]],
        on="customer_id", how="left", validate="one_to_one",
    ).join(order_item_features(tables), on="order_id", how="left", validate="one_to_one")

    arrived = rows[DELIVERY].notna() & rows[DELIVERY].dt.normalize().le(rows["promised_day"])
    rows[TARGET] = ~arrived
    rows["promise_days"] = (rows["promised_day"] - rows["approval_day"]).dt.days
    rows["approval_hours"] = (rows[APPROVED] - rows[PURCHASE]).dt.total_seconds() / 3600
    rows["origin"] = rows["seller_state"].where(rows["seller_count"].eq(1), "Multiple sellers")
    rows["origin"] = rows["origin"].where(rows["seller_count"].gt(0)).fillna("Unknown")
    rows["destination"] = rows["customer_state"].fillna("Unknown")
    rows["weekday"] = rows[APPROVED].dt.day_name()
    rows["lead_band"] = pd.cut(rows["promise_days"], [-1, 7, 14, 21, 30, float("inf")], labels=False)
    rows[["item_count", "seller_count"]] = rows[["item_count", "seller_count"]].fillna(0)
    rows["log_value"] = np.log1p(rows["item_value"].fillna(0))
    total = rows["item_value"] + rows["freight"]
    rows["freight_share"] = rows["freight"].div(total.where(total.gt(0))).fillna(0)
    return rows, quality


def route_baseline(train, test):
    route = ["origin", "destination"]
    groups = route + ["lead_band"]
    prevalence = train[TARGET].mean()
    route_results = train.groupby(route)[TARGET].agg(["sum", "count"])
    route_risk = ((route_results["sum"] + 30 * prevalence) / (route_results["count"] + 30)).rename("route_risk")
    segment_results = train.groupby(groups)[TARGET].agg(["sum", "count"])
    estimates = test[groups].join(route_risk, on=route).join(segment_results, on=groups)
    anchor = estimates["route_risk"].fillna(prevalence)
    return (estimates["sum"].fillna(0) + 30 * anchor) / (estimates["count"].fillna(0) + 30)


def boosting():
    return HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=15, min_samples_leaf=80, learning_rate=0.06,
        l2_regularization=2.0, early_stopping=False, random_state=42,
    )


def model_scores(train, test, estimator, numeric=NUMERIC):
    transform = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False), CATEGORICAL),
    ])
    model = make_pipeline(transform, estimator)
    model.fit(train, train[TARGET])
    return model.predict_proba(test)[:, 1]


def fit_scores(train, test):
    return pd.DataFrame({
        MODELS[0]: route_baseline(train, test),
        MODELS[1]: model_scores(train, test, LogisticRegression(max_iter=500)),
        MODELS[2]: model_scores(train, test, boosting()),
    }, index=test.index)


def daily_ranking(test, scores, day):
    ranked = test.assign(score=scores).sort_values(
        [day, "score", APPROVED, "order_id"], ascending=[True, False, True, True],
    )
    grouped = ranked.groupby(day)
    return ranked, grouped.cumcount(), grouped[TARGET].transform("size")


def replay_queue(test, scores):
    daily = pd.DataFrame(index=pd.Index(test["approval_day"].unique()).sort_values())
    comparison = []
    positives = test[TARGET].sum()
    for name in MODELS:
        ranked, position, places = daily_ranking(test, scores[name], "approval_day")
        for capacity in CAPACITIES:
            reviewed = ranked.loc[position.lt(np.floor(places * capacity))]
            caught = reviewed[TARGET].sum()
            comparison.append({
                "model": name, "capacity": capacity, "reviewed": len(reviewed), "misses_caught": caught,
                "precision": caught / len(reviewed), "recall": caught / positives,
            })
            if capacity == 0.10:
                daily[name] = reviewed.groupby("approval_day")[TARGET].sum().reindex(daily.index, fill_value=0)
    return pd.DataFrame(comparison), daily


def paired_intervals(daily):
    rng = np.random.default_rng(42)
    indices = rng.integers(len(daily), size=(2_000, len(daily)))
    bounds = {}
    for name in MODELS[1:]:
        difference = (daily[name] - daily[MODELS[0]]).to_numpy()
        bounds[name] = np.quantile(difference[indices].sum(axis=1), [0.025, 0.975]).tolist()
    return bounds


def draw_queue(comparison, path):
    top_tenth = comparison.loc[comparison["capacity"].eq(0.10)]
    fig = Figure(figsize=(7.5, 3.8), facecolor="#f5f7f3", layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor("#f5f7f3")
    bars = ax.barh(top_tenth["model"], top_tenth["recall"], height=0.52, color=["#607785", "#327b7a", "#194d70"])
    ax.invert_yaxis()
    ax.set_title("Which queue catches more missed deadlines?", loc="left", fontweight="bold", pad=15)
    ax.set_xlabel("Share of all missed deadlines flagged within the 10% daily review limit")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlim(0, max(top_tenth["recall"]) * 1.34)
    ax.bar_label(bars, labels=[f"{rate:.1%}" for rate in top_tenth["recall"]], padding=6, color="#142a39")
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.23)
    fig.savefig(path, dpi=160)


def main(data_dir, output):
    tables = read_tables(data_dir)
    tables["sellers"] = pd.read_csv(data_dir / EXTRA_FILES["sellers"])
    require_unique(tables["sellers"], ["seller_id"], "sellers")
    orders, quality = build_orders(tables)
    before_test = orders["approval_day"].lt(TEST_START)
    known_at_training = orders["promised_day"].lt(TEST_START)
    train = orders.loc[before_test & known_at_training]
    test = orders.loc[~before_test & orders["promised_day"].lt(SNAPSHOT)]
    scores = fit_scores(train, test)
    queue, daily = replay_queue(test, scores)
    prevalence = test[TARGET].mean()
    ranking = pd.DataFrame({
        "model": ["Random ranking", *MODELS],
        "average_precision": [prevalence, *[average_precision_score(test[TARGET], scores[name]) for name in MODELS]],
    })
    summary = {
        "training_orders": len(train), "training_misses": int(train[TARGET].sum()),
        "training_promises_end_exclusive": str(TEST_START.date()),
        "training_orders_with_unresolved_deadlines_excluded": int((before_test & ~known_at_training).sum()),
        "test_approval_start": str(TEST_START.date()), "test_approval_end_exclusive": str(TEST_END.date()),
        "test_deadline_end_exclusive": str(SNAPSHOT.date()), "test_days": len(daily),
        "test_orders": len(test), "test_misses": int(test[TARGET].sum()),
        "test_no_delivery_record_by_snapshot": int((test[DELIVERY].isna() | test[DELIVERY].ge(SNAPSHOT)).sum()),
        "difference_in_misses_caught_vs_route_95pct_daily_bootstrap": paired_intervals(daily),
        **quality,
    }
    output.mkdir(parents=True, exist_ok=True)
    queue.to_csv(output / "queue.csv", index=False)
    ranking.to_csv(output / "ranking.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    draw_queue(queue, output / "delivery-risk-queue.png")
    print(f"Saved delivery risk results to {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/delivery-risk"))
    args = parser.parse_args()
    main(args.data_dir, args.output_dir)
