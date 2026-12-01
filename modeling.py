"""Compare fixed models on a single, chronologically separated holdout."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC = [
    "delivery_days", "promised_days", "delivery_vs_promise_days",
    "item_count", "seller_count", "item_value_brl", "freight_brl",
]
CATEGORICAL = ["customer_state", "main_category", "promise_status"]
SEGMENTS = ["main_category", "promise_status"]
CAPACITIES = (0.05, 0.10, 0.20)
SEED = 42


def fit_models(train, test):
    X_train = train[NUMERIC + CATEGORICAL]
    X_test = test[NUMERIC + CATEGORICAL]
    y_train = train["repeat"]
    # Shrink sparse segment rates toward the training prevalence.
    prior_strength = 100
    prevalence = y_train.mean()
    segments = train.groupby(SEGMENTS)["repeat"].agg(["sum", "size"])
    segment_rates = (segments["sum"] + prior_strength * prevalence) / (
        segments["size"] + prior_strength
    )
    test_segments = pd.MultiIndex.from_frame(test[SEGMENTS])
    predictions = {
        "Segment rate": segment_rates.reindex(test_segments).fillna(prevalence).to_numpy(),
    }
    candidates = {
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=100,
            l2_regularization=1.0, early_stopping=False, random_state=SEED,
        ),
    }
    for name, estimator in candidates.items():
        preprocessing = ColumnTransformer(
            [
                ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
                ("categorical", OneHotEncoder(
                    handle_unknown="infrequent_if_exist", min_frequency=100, sparse_output=False,
                ), CATEGORICAL),
            ]
        )
        pipeline = make_pipeline(preprocessing, estimator).fit(X_train, y_train)
        predictions[name] = pipeline.predict_proba(X_test)[:, 1]
    return predictions


def budget_metrics(labels, capacity, order=None):
    slots = max(1, int(capacity * len(labels)))
    positives = int(labels.sum())
    if order is None:
        caught = slots * positives / len(labels)
    else:
        caught = int(labels[order[:slots]].sum())
    precision = caught / slots
    return {
        "contact_slots": slots,
        "repeaters_in_top": caught,
        "precision": precision,
        "recall": caught / positives,
        "lift": precision / labels.mean(),
    }


def evaluate(cohort, test_start, output_dir, bootstrap_samples):
    train = cohort.loc[cohort["label_ready_at"].lt(test_start)]
    test = cohort.loc[cohort["score_at"].ge(test_start)].sort_index()
    if min(train["repeat"].nunique(), test["repeat"].nunique()) < 2:
        raise ValueError("Training and chronological holdout need both classes.")
    if not cohort.index.is_unique:
        raise ValueError("Expected one observation per stable customer ID.")
    labels = test["repeat"].to_numpy()
    predictions = fit_models(train, test)
    rng = np.random.default_rng(SEED)
    # Seeded neutral ordering breaks score ties without using the target.
    tie_breaker = rng.permutation(len(test))
    metrics_rows = []
    budget_rows = []
    for name, scores in {"Prevalence": None, **predictions}.items():
        order = None if scores is None else np.lexsort((tie_breaker, -scores))
        budgets = {capacity: budget_metrics(labels, capacity, order) for capacity in CAPACITIES}
        metrics_rows.append(
            {
                "model": name,
                "average_precision": labels.mean() if scores is None else average_precision_score(labels, scores),
                "roc_auc": 0.5 if scores is None else roc_auc_score(labels, scores),
                "precision_at_10pct": budgets[0.10]["precision"],
                "recall_at_10pct": budgets[0.10]["recall"],
                "lift_at_10pct": budgets[0.10]["lift"],
            }
        )
        for capacity, values in budgets.items():
            budget_rows.append({"model": name, "capacity": capacity, **values})

    # Use a common resample across scores and the empirical segment baseline.
    uncertainty = {name: [] for name in predictions}
    for _ in range(bootstrap_samples):
        sample = rng.integers(len(test), size=len(test))
        sample_labels = labels[sample]
        if sample_labels.min() == sample_labels.max():
            continue
        segment_ap = average_precision_score(sample_labels, predictions["Segment rate"][sample])
        for name, scores in predictions.items():
            sample_scores = scores[sample]
            order = np.lexsort((tie_breaker[sample], -sample_scores))
            ap = average_precision_score(sample_labels, sample_scores)
            lift = budget_metrics(sample_labels, 0.10, order)["lift"]
            uncertainty[name].append([ap, lift, ap - segment_ap])
    intervals = []
    for name, draws in uncertainty.items():
        lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
        for metric, low, high in zip(
            ("average_precision", "lift_at_10pct", "ap_difference_vs_segment"), lower, upper
        ):
            intervals.append({"model": name, "metric": metric, "ci_low": low, "ci_high": high})

    pd.DataFrame(metrics_rows).to_csv(output_dir / "model_metrics.csv", index=False)
    pd.DataFrame(budget_rows).to_csv(output_dir / "model_budget.csv", index=False)
    pd.DataFrame(intervals).to_csv(output_dir / "model_intervals.csv", index=False)
    return {
        "train": describe_split(train),
        "holdout": describe_split(test),
        "rows_omitted_for_label_maturation": len(cohort) - len(train) - len(test),
        "bootstrap_resamples": len(uncertainty["Segment rate"]),
        "random_seed": SEED,
    }


def describe_split(split):
    return {
        "customers": len(split),
        "repeat_customers": int(split["repeat"].sum()),
        "rate": split["repeat"].mean(),
        "first_score_at": str(split["score_at"].min()),
        "last_score_at": str(split["score_at"].max()),
        "last_label_ready_at": str(split["label_ready_at"].max()),
    }
