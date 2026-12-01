"""Answer marketplace questions using delivered orders, reviews, and order history."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis import COHORT_START, DELIVERY, FILES, PROMISE, PURCHASE, SNAPSHOT, read_tables, require_unique


REVIEW_START = pd.Timestamp("2018-04-01")
PROFILE_END = pd.Timestamp("2018-07-01")
FORECAST_START = pd.Timestamp("2018-06-01")
FORECAST_END = pd.Timestamp("2018-08-01")
APPROVED = "order_approved_at"
CARRIER = "order_delivered_carrier_date"
REVIEW_TIME = "review_answer_timestamp"
REVIEW_TEXT = "review_comment_message"
EXTRA_FILES = {
    "reviews": "olist_order_reviews_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "translations": "product_category_name_translation.csv",
}
REVIEW_TOPICS = {
    "Late or missing delivery": r"atras\w*|(?:não|nao|ainda n[aã]o) (?:receb|cheg)\w*|não foi entreg\w*",
    "Damaged or wrong item": r"avari\w*|quebrad\w*|danific\w*|produto errado|produto diferente",
    "Fast delivery": r"\br[aá]pid\w*|antes do prazo",
}
CLUSTER_FEATURES = ["delivery_days", "promised_days", "value_log", "freight_share", "item_count", "seller_count"]


def read_inputs(data_dir):
    tables = read_tables(data_dir)
    for name, filename in EXTRA_FILES.items():
        tables[name] = pd.read_csv(data_dir / filename)
    require_unique(tables["sellers"], ["seller_id"], "sellers")
    require_unique(tables["translations"], ["product_category_name"], "category translations")
    if tables["reviews"]["review_score"].isna().any() or not tables["reviews"]["review_score"].between(1, 5).all():
        raise ValueError("Expected valid review scores from 1 to 5.")
    return tables


def order_item_features(tables):
    items = tables["items"].merge(
        tables["products"][["product_id", "product_category_name"]],
        on="product_id", how="left", validate="many_to_one",
    ).merge(
        tables["sellers"][["seller_id", "seller_state"]],
        on="seller_id", how="left", validate="many_to_one",
    )
    items["known_category"] = items["product_category_name"].notna()
    return items.groupby("order_id").agg(
        item_value=("price", "sum"), freight=("freight_value", "sum"),
        item_count=("order_item_id", "size"), seller_count=("seller_id", "nunique"),
        seller_state=("seller_state", "first"), category=("product_category_name", "first"),
        category_count=("product_category_name", "nunique"), all_categories_known=("known_category", "all"),
    )


def delivery_orders(tables):
    orders = tables["orders"].copy()
    for column in (PURCHASE, DELIVERY, PROMISE, APPROVED, CARRIER):
        orders[column] = pd.to_datetime(orders[column])
    eligible = (
        orders[PURCHASE].ge(COHORT_START)
        & orders[PURCHASE].lt(PROFILE_END)
        & orders["order_status"].eq("delivered")
        & orders[DELIVERY].ge(orders[PURCHASE])
        & orders[DELIVERY].lt(SNAPSHOT)
        & orders[PROMISE].notna()
    )
    profiles = orders.loc[eligible].merge(
        tables["customers"][["customer_id", "customer_state"]],
        on="customer_id", validate="one_to_one",
    )
    profiles = profiles.join(order_item_features(tables), on="order_id", how="left", validate="one_to_one")
    profiles["delivery_days"] = (profiles[DELIVERY] - profiles[PURCHASE]).dt.total_seconds() / 86400
    profiles["promised_days"] = (profiles[PROMISE] - profiles[PURCHASE].dt.normalize()).dt.days
    profiles["late"] = profiles[DELIVERY].dt.normalize().gt(profiles[PROMISE].dt.normalize())
    profiles["value_log"] = np.log1p(profiles["item_value"])
    total_value = profiles["item_value"] + profiles["freight"]
    profiles["freight_share"] = profiles["freight"] / total_value.where(total_value.gt(0))
    valid_stages = profiles[APPROVED].ge(profiles[PURCHASE]) & profiles[CARRIER].ge(profiles[APPROVED]) & profiles[DELIVERY].ge(profiles[CARRIER])
    profiles["handling_days"] = ((profiles[CARRIER] - profiles[APPROVED]).dt.total_seconds() / 86400).where(valid_stages)
    profiles["transit_days"] = ((profiles[DELIVERY] - profiles[CARRIER]).dt.total_seconds() / 86400).where(valid_stages)

    reviews = tables["reviews"].copy()
    reviews[REVIEW_TIME] = pd.to_datetime(reviews[REVIEW_TIME])
    reviews = reviews.loc[reviews[REVIEW_TIME].lt(SNAPSHOT)]
    reviews = reviews.sort_values([REVIEW_TIME, "review_id", "review_score", REVIEW_TEXT], na_position="first").drop_duplicates("order_id", keep="last")
    kept = ["order_id", "review_score", REVIEW_TIME, REVIEW_TEXT]
    profiles = profiles.merge(reviews[kept], on="order_id", how="left", validate="one_to_one")
    profiles[REVIEW_TEXT] = profiles[REVIEW_TEXT].fillna("").str.strip()
    profiles["has_comment"] = profiles[REVIEW_TEXT].ne("")
    profiles["low_score"] = profiles["review_score"].le(2).astype(float).where(profiles["review_score"].notna())
    return orders, profiles


def text_results(profiles):
    polar = profiles.loc[profiles["has_comment"] & profiles["review_score"].isin([1, 2, 4, 5])].copy()
    train = polar.loc[polar[PURCHASE].lt(REVIEW_START) & polar[REVIEW_TIME].lt(REVIEW_START)]
    test = polar.loc[polar[PURCHASE].ge(REVIEW_START)]
    if min(train["low_score"].nunique(), test["low_score"].nunique()) < 2:
        raise ValueError("Both text splits must contain low and high ratings.")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=12, max_features=30_000),
        LogisticRegression(max_iter=500, random_state=42),
    ).fit(train[REVIEW_TEXT], train["low_score"].astype(bool))
    labels = test["low_score"].astype(bool)
    scores = model.predict_proba(test[REVIEW_TEXT])[:, 1]
    metrics = {
        "train_reviews": len(train), "test_reviews": len(test),
        "prevalence": labels.mean(), "average_precision": average_precision_score(labels, scores),
        "roc_auc": roc_auc_score(labels, scores),
    }
    topic_rows = []
    for topic, pattern in REVIEW_TOPICS.items():
        mentions = test[REVIEW_TEXT].str.contains(pattern, case=False, regex=True)
        topic_rows.append({
            "topic": topic, "low_rating_share": mentions.loc[labels].mean(),
            "high_rating_share": mentions.loc[~labels].mean(),
        })
    return metrics, pd.DataFrame(topic_rows)


def cluster_experiences(profiles):
    complete = profiles.dropna(subset=CLUSTER_FEATURES).copy()
    features = StandardScaler().fit_transform(complete[CLUSTER_FEATURES])
    complete["cluster"] = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(features)
    complete["has_rating"] = complete["review_score"].notna()
    complete["rating_without_comment"] = complete["low_score"].where(~complete["has_comment"])
    by_cluster = complete.groupby("cluster").agg(
        orders=("order_id", "size"), median_delivery_days=("delivery_days", "median"),
        median_promised_days=("promised_days", "median"), median_value_brl=("item_value", "median"),
        median_items=("item_count", "median"), median_sellers=("seller_count", "median"),
        late_rate=("late", "mean"), rated_share=("has_rating", "mean"),
        comment_share=("has_comment", "mean"), low_rating_rate=("low_score", "mean"),
        ratings_without_comment=("rating_without_comment", "count"),
        low_rating_rate_without_comment=("rating_without_comment", "mean"),
    ).sort_values("median_delivery_days").reset_index(drop=True)
    return by_cluster


def delivery_and_categories(profiles, translations):
    grouped = profiles.groupby("late").agg(
        orders=("order_id", "size"), rated_orders=("low_score", "count"),
        low_rating_rate=("low_score", "mean"), median_handling_days=("handling_days", "median"),
        median_transit_days=("transit_days", "median"), valid_stages=("transit_days", "count"),
    ).reset_index()
    one_seller = profiles.loc[profiles["seller_count"].eq(1) & profiles["seller_state"].notna()]
    routes = one_seller.groupby(["seller_state", "customer_state"]).agg(
        orders=("order_id", "size"), late_orders=("late", "sum"), median_transit_days=("transit_days", "median"),
    ).reset_index()
    routes = routes.loc[routes["orders"].ge(200)].copy()
    routes["late_rate"] = routes["late_orders"] / routes["orders"]
    routes = routes.sort_values(["late_orders", "seller_state", "customer_state"], ascending=[False, True, True])
    category_subset = profiles.loc[
        ~profiles["late"] & profiles["category_count"].eq(1) & profiles["all_categories_known"].eq(True)
    ]
    categories = category_subset.groupby("category").agg(
        orders=("order_id", "size"), rated_orders=("low_score", "count"),
        low_rating_rate=("low_score", "mean"),
    ).reset_index()
    categories = categories.loc[categories["rated_orders"].ge(200)].merge(
        translations, left_on="category", right_on="product_category_name", how="left", validate="one_to_one",
    ).drop(columns="product_category_name")
    return grouped, routes, categories.sort_values(["low_rating_rate", "category"], ascending=[False, True])


def forecast_orders(orders):
    date_range = pd.date_range(COHORT_START, FORECAST_END - pd.Timedelta(days=1))
    daily = orders.groupby(orders[PURCHASE].dt.normalize()).size().reindex(date_range, fill_value=0)
    frame = pd.DataFrame({"orders": daily})
    for lag in (1, 7, 14, 28):
        frame[f"lag_{lag}"] = daily.shift(lag)
    for window in (7, 28):
        frame[f"mean_{window}"] = daily.shift().rolling(window).mean()
    weekdays = pd.get_dummies(pd.Series(daily.index.dayofweek, index=daily.index), prefix="weekday", dtype=int)
    frame = frame.join(weekdays).dropna()
    train = frame.loc[frame.index < FORECAST_START]
    test = frame.loc[frame.index >= FORECAST_START]
    regressor = make_pipeline(StandardScaler(), Ridge(alpha=10))
    regressor.fit(train.drop(columns="orders"), train["orders"])
    predictions = pd.DataFrame(
        {
            "actual": test["orders"], "yesterday": test["lag_1"], "last_week": test["lag_7"],
            "trailing_7_day_mean": test["mean_7"], "ridge": regressor.predict(test.drop(columns="orders")).clip(0),
        }
    ).rename_axis("date")
    errors = predictions.drop(columns="actual").sub(predictions["actual"], axis=0).abs()
    metrics = errors.mean().rename("mae").to_frame()
    metrics["wape"] = errors.sum() / predictions["actual"].sum()
    return predictions, metrics.rename_axis("model").reset_index()


def render_charts(output, forecasts, delivery, topics):
    fig = Figure(figsize=(7.2, 4.0), facecolor="#F7FBFA")
    axis = fig.subplots()
    axis.plot(forecasts.index, forecasts["actual"], color="#233745", label="Orders placed")
    axis.plot(forecasts.index, forecasts["ridge"], color="#08746A", label="Ridge")
    fig.suptitle("Next-day order volume · temporal holdout", fontweight="bold")
    axis.set_ylabel("Orders")
    axis.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output / "order-forecast.png", dpi=170)

    fig = Figure(figsize=(7.2, 3.8), facecolor="#F7FBFA")
    axis = fig.subplots()
    axis.bar(["On time", "Late"], delivery["low_rating_rate"].astype(float), color=["#23519B", "#08746A"], width=.52)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.set_title("Low ratings by delivery outcome", loc="left", fontweight="bold")
    axis.set_ylabel("Share of rated orders scoring 1 or 2")
    axis.bar_label(axis.containers[0], labels=[f"{x:.1%}" for x in delivery["low_rating_rate"]], padding=5)
    axis.set_ylim(0, delivery["low_rating_rate"].max() * 1.22)
    fig.tight_layout()
    fig.savefig(output / "delivery-and-ratings.png", dpi=170)

    fig = Figure(figsize=(7.2, 4.0), facecolor="#F7FBFA")
    axis = fig.subplots()
    positions = np.arange(len(topics))
    axis.barh(positions - .17, topics["low_rating_share"], height=.3, label="1–2 stars", color="#23519B")
    axis.barh(positions + .17, topics["high_rating_share"], height=.3, label="4–5 stars", color="#08746A")
    axis.set_yticks(positions, topics["topic"])
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.set_title("Themes in written reviews", loc="left", fontweight="bold")
    axis.set_xlabel("Share of comments matching each term list")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "review-themes.png", dpi=170)


def main(data_dir, output):
    tables = read_inputs(data_dir)
    orders, profiles = delivery_orders(tables)
    text, topics = text_results(profiles)
    clusters = cluster_experiences(profiles)
    delivery, routes, categories = delivery_and_categories(profiles, tables["translations"])
    forecasts, forecast_metrics = forecast_orders(orders)
    summary = {
        "source_sha256": {},
        "profile_purchase_start": str(COHORT_START.date()),
        "profile_purchase_end_exclusive": str(PROFILE_END.date()),
        "delivery_and_review_cutoff_exclusive": str(SNAPSHOT.date()),
        "delivered_orders": len(profiles),
        "rated_orders": int(profiles["low_score"].count()),
        "comments": int(profiles["has_comment"].sum()),
        "rating_only_orders": int((profiles["review_score"].notna() & ~profiles["has_comment"]).sum()),
        "unrated_orders": int(profiles["review_score"].isna().sum()),
        "text_model": text,
        "forecast_first_day": str(FORECAST_START.date()),
        "forecast_last_day": str(forecasts.index.max().date()),
        "forecast_test_days": len(forecasts),
    }
    for name in (FILES | EXTRA_FILES).values():
        with (data_dir / name).open("rb") as stream:
            summary["source_sha256"][name] = file_digest(stream, "sha256").hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "review_topics": topics, "experience_segments": clusters, "delivery_ratings": delivery,
        "delivery_routes": routes, "category_ratings": categories, "forecast_metrics": forecast_metrics,
    }.items():
        table.to_csv(output / f"{name}.csv", index=False)
    forecasts.to_csv(output / "forecast_daily.csv")
    (output / "marketplace_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    render_charts(output, forecasts, delivery, topics)
    print(f"Saved marketplace results to {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/marketplace"))
    args = parser.parse_args()
    main(args.data_dir, args.output_dir)
