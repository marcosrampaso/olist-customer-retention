"""Export aggregate chart and simulator data as an offline portfolio asset."""

import argparse
from datetime import date
import json
from pathlib import Path

import pandas as pd


def series(frame, **columns):
    return [{"label": label, "values": frame[column].round(8).tolist()} for label, column in columns.items()]


def chart(title, labels, values, *, kind="grouped", unit="count", **options):
    return {"title": title, "labels": list(labels), "series": values, "kind": kind, "unit": unit, **options}


def export_data(results, target):
    checkpoint = pd.read_csv(results / "delivery-workflow/queue.csv").query("capacity == 0.10")
    approval = pd.read_csv(results / "delivery-risk/queue.csv").query("capacity == 0.10")
    horizons = pd.read_csv(results / "repurchase_horizons.csv")
    cohorts = pd.read_csv(results / "cohorts.csv")
    models = pd.read_csv(results / "model_metrics.csv").set_index("model").loc[
        ["Prevalence", "Segment rate", "Logistic regression", "Gradient boosting"]
    ]
    topics = pd.read_csv(results / "marketplace/review_topics.csv")
    forecast = pd.read_csv(results / "marketplace/forecast_daily.csv")
    ratings = pd.read_csv(results / "marketplace/delivery_ratings.csv").sort_values("late")

    chart_data = {
        "checkpoint-queue": chart(
            "Missed deadlines flagged in July", checkpoint.policy, series(checkpoint, **{
                "Recorded late arrivals": "late_deliveries_flagged",
                "No arrival recorded by cutoff": "other_misses_flagged",
            }), kind="stacked", shortLabels=["Route rule", "Original", "Refit", "Checkpoint"],
            details=[f"{n} missed deadlines flagged in total." for n in checkpoint.misses_flagged],
        ),
        "delivery-risk-queue": chart(
            "Share of missed deadlines flagged", approval.model, series(approval, **{"Misses flagged": "recall"}),
            unit="percent", shortLabels=["Route rule", "Logistic", "Boosting"], details=[
                f"{row.misses_caught} missed deadlines flagged among {row.reviewed:,} reviews."
                for row in approval.itertuples()
            ],
        ),
        "repurchase-horizons": chart(
            "Repeat purchase by follow-up window", [f"{n} days" for n in horizons.horizon_days],
            series(horizons, **{"Repeat purchase": "rate"}), unit="percent2", details=[
                f"{row.repeat_customers:,} repeat buyers out of {row.customers:,}." for row in horizons.itertuples()
            ],
        ),
        "repurchase-cohorts": chart(
            "90-day repeat purchase by delivery cohort", cohorts.cohort_month,
            series(cohorts, **{"Repeat purchase": "rate"}), kind="line", unit="percent2",
            shortLabels=[date.fromisoformat(f"{month}-01").strftime("%b %y") for month in cohorts.cohort_month],
            interval={"low": cohorts.ci_low.round(8).tolist(), "high": cohorts.ci_high.round(8).tolist()}, details=[
                f"{row.repeat_customers:,} out of {row.customers:,} buyers. 95% interval: {row.ci_low:.2%} to {row.ci_high:.2%}."
                for row in cohorts.itertuples()
            ],
        ),
        "model-comparison": chart(
            "Repeat-purchase model comparison", models.index,
            series(models, **{"Average precision": "average_precision", "Precision in top 10%": "precision_at_10pct"}),
            unit="percent2", shortLabels=["Random", "Segment", "Logistic", "Boosting"],
        ),
        "review-themes": chart(
            "Themes in written reviews", topics.topic,
            series(topics, **{"1–2 stars": "low_rating_share", "4–5 stars": "high_rating_share"}),
            unit="percent", shortLabels=["Late / missing", "Damage / wrong", "Fast delivery"],
        ),
        "order-forecast": chart(
            "Actual and predicted daily orders", forecast.date,
            series(forecast, **{"Orders placed": "actual", "Ridge forecast": "ridge", "Previous-day baseline": "yesterday"}),
            kind="line", initialSeries=2, shortLabels=[date.fromisoformat(day).strftime("%d %b") for day in forecast.date],
        ),
        "delivery-and-ratings": chart(
            "Share of 1–2 star ratings by delivery outcome", ["On time", "Late"],
            series(ratings, **{"1–2 star ratings": "low_rating_rate"}), unit="percent",
            details=[f"{n:,} rated orders." for n in ratings.rated_orders],
        ),
    }
    scenarios = json.loads((results / "delivery-workflow/scenarios.json").read_text())
    payload = json.dumps({"scenarios": scenarios, "charts": chart_data}, ensure_ascii=False, separators=(",", ":"))
    target.write_text(f"// Generated from the Olist aggregate results by export_portfolio_data.py.\nconst olistData = {payload};\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_data(args.results, args.output)
