"""Build the Olist post-delivery repurchase analysis from the four source CSVs."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd


FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
}
PURCHASE = "order_purchase_timestamp"
DELIVERY = "order_delivered_customer_date"
PROMISE = "order_estimated_delivery_date"
CUSTOMER = "customer_unique_id"
COHORT_START = pd.Timestamp("2017-02-01")
SNAPSHOT = pd.Timestamp("2018-09-01")
TEST_START = pd.Timestamp("2018-03-01")
HORIZONS = (30, 90, 180)
TARGET_DAYS = 90
FULFILLMENT_DAYS = 45


def require_unique(frame, columns, source):
    if frame[columns].isna().any().any() or frame.duplicated(columns).any():
        raise ValueError(f"{source} has a missing or duplicate key: {columns}")


def read_tables(data_dir):
    missing = [name for name in FILES.values() if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing CSVs in {data_dir}: {', '.join(missing)}")
    tables = {key: pd.read_csv(data_dir / name) for key, name in FILES.items()}
    require_unique(tables["orders"], ["order_id"], "orders")
    require_unique(tables["orders"], ["customer_id"], "orders")
    require_unique(tables["customers"], ["customer_id"], "customers")
    require_unique(tables["items"], ["order_id", "order_item_id"], "items")
    require_unique(tables["products"], ["product_id"], "products")
    return tables


def build_cohort(tables):
    orders = tables["orders"].merge(
        tables["customers"][["customer_id", CUSTOMER, "customer_state"]],
        on="customer_id", how="left", validate="one_to_one",
    )
    if orders[CUSTOMER].isna().any():
        raise ValueError("Every order must map to a stable customer ID.")
    for column in (PURCHASE, DELIVERY, PROMISE):
        orders[column] = pd.to_datetime(orders[column], format="%Y-%m-%d %H:%M:%S")
    if orders[[PURCHASE, "order_status"]].isna().any().any():
        raise ValueError("Every order needs a purchase timestamp and status.")

    delivered = orders["order_status"].eq("delivered")
    valid_delivery = delivered & orders[DELIVERY].notna() & orders[DELIVERY].ge(orders[PURCHASE])
    delivery_lag = orders[DELIVERY] - orders[PURCHASE]
    orders["completed_in_window"] = (
        valid_delivery
        & orders[DELIVERY].lt(SNAPSHOT)
        & delivery_lag.le(pd.Timedelta(days=FULFILLMENT_DAYS))
    )
    ordered = orders.sort_values([CUSTOMER, PURCHASE, "order_id"])
    first = ordered.drop_duplicates(CUSTOMER).set_index(CUSTOMER)
    second = ordered.loc[ordered.groupby(CUSTOMER, sort=False).cumcount().eq(1)].set_index(CUSTOMER)
    first_valid = first["order_id"].isin(orders.loc[valid_delivery, "order_id"])
    scoring_window = first[PURCHASE].ge(COHORT_START) & first[DELIVERY].lt(SNAPSHOT)
    second_purchase = second[PURCHASE].reindex(first.index)
    already_reordered = second_purchase.le(first[DELIVERY])
    cohort = first.loc[first_valid & scoring_window & ~already_reordered].copy()
    cohort = cohort.rename(columns={DELIVERY: "score_at"})
    cohort["cohort_month"] = cohort["score_at"].dt.strftime("%Y-%m")
    cohort["delivery_days"] = (cohort["score_at"] - cohort[PURCHASE]).dt.total_seconds() / 86400
    cohort["promised_days"] = (
        cohort[PROMISE].dt.normalize() - cohort[PURCHASE].dt.normalize()
    ).dt.days
    cohort["delivery_vs_promise_days"] = (
        cohort["score_at"].dt.normalize() - cohort[PROMISE].dt.normalize()
    ).dt.days
    cohort["promise_status"] = np.select(
        [cohort[PROMISE].isna(), cohort["delivery_vs_promise_days"].gt(0)],
        ["unknown", "late"], default="on time",
    )

    future_orders = orders.merge(
        cohort[["score_at"]], left_on=CUSTOMER, right_index=True, validate="many_to_one",
    )
    future_orders["days_after_delivery"] = (
        future_orders[PURCHASE] - future_orders["score_at"]
    ).dt.total_seconds() / 86400
    future_orders = future_orders.loc[future_orders["days_after_delivery"].gt(0)]
    qualifying = future_orders.loc[future_orders["completed_in_window"]]
    cohort["days_to_repeat"] = qualifying.groupby(CUSTOMER)["days_after_delivery"].min()
    cohort["days_to_repeat_after_24h"] = qualifying.loc[
        qualifying["days_after_delivery"].gt(1)
    ].groupby(CUSTOMER)["days_after_delivery"].min()

    repeat_after_90 = future_orders.loc[future_orders["days_after_delivery"].le(TARGET_DAYS)]
    mature_90 = cohort.index[mature(cohort, TARGET_DAYS)]
    repeat_after_90 = repeat_after_90.loc[repeat_after_90[CUSTOMER].isin(mature_90)]
    any_90 = repeat_after_90[CUSTOMER].nunique()
    qualifying_90 = repeat_after_90.loc[repeat_after_90["completed_in_window"], CUSTOMER].nunique()

    quality = {
        "source_rows": {name: len(table) for name, table in tables.items()},
        "order_status_counts": orders["order_status"].value_counts().to_dict(),
        "purchase_timestamp_range": [str(orders[PURCHASE].min()), str(orders[PURCHASE].max())],
        "raw_delivery_timestamp_range": [str(orders[DELIVERY].min()), str(orders[DELIVERY].max())],
        "unique_customers": len(first),
        "customers_with_multiple_recorded_orders": len(second),
        "delivered_status_missing_timestamp": int((delivered & orders[DELIVERY].isna()).sum()),
        "delivered_status_timestamp_before_purchase": int(
            (delivered & orders[DELIVERY].lt(orders[PURCHASE])).sum()
        ),
        "valid_deliveries_over_fulfillment_limit": int(
            (valid_delivery & delivery_lag.gt(pd.Timedelta(days=FULFILLMENT_DAYS))).sum()
        ),
        "first_order_valid_delivered_in_scope": int((first_valid & scoring_window).sum()),
        "excluded_already_reordered_at_delivery": int(
            (first_valid & scoring_window & already_reordered).sum()
        ),
        "scoring_population_before_followup_filter": len(cohort),
        "mature_90d_customers_with_any_new_order": any_90,
        "mature_90d_customers_with_qualifying_new_order": qualifying_90,
        "mature_90d_customers_reclassified_with_any_status_target": any_90 - qualifying_90,
    }
    coverage = pd.concat(
        [
            orders.groupby(orders[PURCHASE].dt.strftime("%Y-%m")).size().rename("purchases"),
            orders.loc[valid_delivery].groupby(
                orders[DELIVERY].dt.strftime("%Y-%m")
            ).size().rename("valid_deliveries"),
        ],
        axis=1,
    ).fillna(0).astype(int).rename_axis("calendar_month")
    return cohort, quality, coverage


def add_order_features(cohort, tables, quality):
    items = tables["items"].merge(
        tables["products"][["product_id", "product_category_name"]],
        on="product_id", how="left", validate="many_to_one", indicator=True,
    )
    quality["item_rows_without_product_lookup"] = int(items["_merge"].eq("left_only").sum())
    if items[["price", "freight_value"]].isna().any().any():
        raise ValueError("Source order items have missing price or freight.")
    if items[["price", "freight_value"]].lt(0).any().any():
        raise ValueError("Source order items have a negative price or freight.")
    items = items.loc[items["order_id"].isin(cohort["order_id"])]
    amounts = items.groupby("order_id").agg(
        item_count=("order_item_id", "size"),
        seller_count=("seller_id", "nunique"),
        item_value_brl=("price", "sum"),
        freight_brl=("freight_value", "sum"),
    )
    main_item = items.sort_values(
        ["order_id", "price", "order_item_id"], ascending=[True, False, True]
    ).drop_duplicates("order_id").set_index("order_id")
    features = amounts.join(main_item["product_category_name"].rename("main_category"))
    cohort = cohort.join(features, on="order_id", validate="one_to_one")
    quality["scoring_orders_missing_items"] = int(cohort["item_count"].isna().sum())
    quality["scoring_orders_missing_main_category"] = int(cohort["main_category"].isna().sum())
    quality["scoring_orders_missing_estimated_delivery"] = int(cohort[PROMISE].isna().sum())
    cohort[["customer_state", "main_category"]] = cohort[
        ["customer_state", "main_category"]
    ].fillna("unknown")
    return cohort


def maturity_date(cohort, horizon):
    return cohort["score_at"] + pd.Timedelta(days=horizon + FULFILLMENT_DAYS)


def mature(cohort, horizon):
    return maturity_date(cohort, horizon).lt(SNAPSHOT)


def wilson(success, total):
    rate = success / total
    z = 1.959963984540054
    denominator = 1 + z**2 / total
    midpoint = (rate + z**2 / (2 * total)) / denominator
    half_width = z * np.sqrt((rate * (1 - rate) + z**2 / (4 * total)) / total) / denominator
    return midpoint - half_width, midpoint + half_width


def horizon_table(cohort):
    comparable = cohort.loc[mature(cohort, max(HORIZONS))]
    rows = []
    for horizon in HORIZONS:
        repeated = comparable["days_to_repeat"].le(horizon)
        rows.append(
            {
                "horizon_days": horizon, "customers": len(repeated),
                "repeat_customers": int(repeated.sum()), "rate": repeated.mean(),
                "rate_excluding_first_24h": comparable["days_to_repeat_after_24h"].le(horizon).mean(),
            }
        )
    return pd.DataFrame(rows)


def monthly_cohorts(cohort):
    # Omit the partially observed final scoring month so coverage is consistent.
    last_eligible = SNAPSHOT - pd.Timedelta(days=TARGET_DAYS + FULFILLMENT_DAYS)
    complete_month_end = last_eligible.to_period("M").start_time
    eligible = cohort.loc[cohort["score_at"].lt(complete_month_end)].copy()
    eligible["repeat"] = eligible["days_to_repeat"].le(TARGET_DAYS)
    by_month = eligible.groupby("cohort_month", as_index=False).agg(
        customers=("repeat", "size"), repeat_customers=("repeat", "sum")
    )
    by_month["rate"] = by_month["repeat_customers"] / by_month["customers"]
    by_month["ci_low"], by_month["ci_high"] = wilson(
        by_month["repeat_customers"], by_month["customers"]
    )
    return by_month


def run(data_dir, output_dir, bootstrap_samples):
    from charts import render_charts
    from modeling import evaluate

    tables = read_tables(data_dir)
    cohort, quality, coverage = build_cohort(tables)
    cohort = add_order_features(cohort, tables, quality)
    # Read the four digests separately so the exact source snapshot is auditable.
    quality["source_sha256"] = {}
    for name in FILES.values():
        with (data_dir / name).open("rb") as source:
            quality["source_sha256"][name] = file_digest(source, "sha256").hexdigest()

    output_dir.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(output_dir / "calendar_coverage.csv")
    horizon_table(cohort).to_csv(output_dir / "repurchase_horizons.csv", index=False)
    monthly_cohorts(cohort).to_csv(output_dir / "cohorts.csv", index=False)
    mature_cohort = cohort.loc[mature(cohort, TARGET_DAYS)].copy()
    mature_cohort["repeat"] = mature_cohort["days_to_repeat"].le(TARGET_DAYS)
    mature_cohort["label_ready_at"] = maturity_date(mature_cohort, TARGET_DAYS)
    model_summary = evaluate(mature_cohort, TEST_START, output_dir, bootstrap_samples)
    report = {
        "scope": {
            "first_purchase_start_inclusive": str(COHORT_START),
            "snapshot_exclusive": str(SNAPSHOT),
            "test_start_inclusive": str(TEST_START),
            "target_days": TARGET_DAYS,
            "fulfillment_days": FULFILLMENT_DAYS,
        },
        "quality": quality,
        "evaluation": model_summary,
    }
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    render_charts(output_dir)
    print(f"Saved the Olist analysis to {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--bootstrap-samples", type=int, default=400)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    run(args.data_dir, args.output_dir, args.bootstrap_samples)
