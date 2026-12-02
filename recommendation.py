"""Benchmark next-order category rankings on chronologically held-out Olist buyers."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from analysis import (
    CUSTOMER, DELIVERY, FILES, FULFILLMENT_DAYS, PURCHASE, SNAPSHOT, TARGET_DAYS,
    TEST_START, add_order_features, build_cohort, mature, maturity_date, read_tables,
)
from modeling import CATEGORICAL, NUMERIC, SEED

CATEGORY = "product_category_name"
TOP_K = 5


def recommendation_data(tables):
    cohort, quality, _ = build_cohort(tables)
    cohort = add_order_features(cohort, tables, quality)
    cohort = cohort.loc[mature(cohort, TARGET_DAYS)].copy()
    cohort["label_ready_at"] = maturity_date(cohort, TARGET_DAYS)

    orders = tables["orders"].merge(
        tables["customers"][["customer_id", CUSTOMER]], on="customer_id", validate="one_to_one",
    )
    orders[[PURCHASE, DELIVERY]] = orders[[PURCHASE, DELIVERY]].apply(pd.to_datetime)
    valid = orders["order_status"].eq("delivered") & orders[DELIVERY].ge(orders[PURCHASE])
    historic = orders.loc[valid & orders[DELIVERY].lt(TEST_START), ["order_id", DELIVERY]]
    order_items = tables["items"][["order_id", "product_id"]].merge(
        tables["products"][["product_id", CATEGORY]], on="product_id", how="left", validate="many_to_one"
    )
    category_history = historic.merge(
        order_items[["order_id", CATEGORY]].dropna().drop_duplicates(),
        on="order_id", validate="one_to_many",
    )
    categories = pd.Index(sorted(category_history[CATEGORY].unique()), name=CATEGORY)
    recent = category_history[category_history[DELIVERY].ge(TEST_START - pd.Timedelta(days=90))]
    # Small smoothing also ranks categories with older sales and no recent history.
    recent_orders = recent[CATEGORY].value_counts().reindex(categories, fill_value=0)
    popularity = (recent_orders + 1) / (recent_orders + 1).sum()
    known_items = order_items.loc[order_items["order_id"].isin(historic["order_id"])]
    catalog = pd.DataFrame({
        "recent_orders": recent_orders,
        "historical_products": known_items.groupby(CATEGORY)["product_id"].nunique().reindex(categories, fill_value=0),
    }).sort_values("recent_orders", ascending=False, kind="stable")

    subsequent = orders.loc[
        valid
        & orders[DELIVERY].lt(SNAPSHOT)
        & (orders[DELIVERY] - orders[PURCHASE]).le(pd.Timedelta(days=FULFILLMENT_DAYS)),
        [CUSTOMER, "order_id", PURCHASE],
    ].join(cohort[["score_at"]], on=CUSTOMER, how="inner", validate="many_to_one")
    delay = subsequent[PURCHASE] - subsequent["score_at"]
    next_orders = subsequent.loc[delay.gt(pd.Timedelta(0)) & delay.le(pd.Timedelta(days=TARGET_DAYS))]
    next_orders = (
        next_orders.sort_values([PURCHASE, "order_id"]).drop_duplicates(CUSTOMER).set_index(CUSTOMER)
    )
    repeated = cohort["days_to_repeat"].le(TARGET_DAYS)
    if set(next_orders.index) != set(cohort.index[repeated]):
        raise ValueError("Recommendation targets must agree with the retention cohort.")

    category_sets = order_items.dropna(subset=[CATEGORY]).groupby("order_id")[CATEGORY].agg(frozenset)
    sku_sets = order_items.groupby("order_id")["product_id"].agg(frozenset)
    cohort["next_categories"] = next_orders["order_id"].map(category_sets)
    cohort["next_products"] = next_orders["order_id"].map(sku_sets)
    cohort["first_products"] = cohort["order_id"].map(sku_sets)
    return cohort, quality, categories, popularity, set(known_items["product_id"]), catalog


def candidate_pairs(customers, categories):
    pairs = customers[NUMERIC + CATEGORICAL].merge(
        categories.to_frame(index=False).rename(columns={CATEGORY: "candidate_category"}), how="cross",
    )
    pairs["same_category"] = pairs["main_category"].eq(pairs["candidate_category"]).astype(int)
    return pairs


def rank_scores(train, test, categories, popularity):
    if train.empty or test.empty or len(categories) < TOP_K:
        raise ValueError("Need labeled buyers in both chronological periods and enough categories.")
    pair_features = NUMERIC + ["same_category"]
    pair_categories = CATEGORICAL + ["candidate_category"]
    preprocessing = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), pair_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), pair_categories),
        ]
    )
    forest = make_pipeline(
        preprocessing,
        RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=12, random_state=SEED, n_jobs=1,
        ),
    )
    train_pairs = candidate_pairs(train, categories)
    train_targets = np.asarray([[category in truth for category in categories] for truth in train["next_categories"]])
    forest.fit(train_pairs, train_targets.ravel())
    test_pairs = candidate_pairs(test, categories)
    forest_scores = forest.predict_proba(test_pairs)[:, 1].reshape(len(test), len(categories))

    # Smoothed transitions between the first order's main category and next-order categories.
    transitions = train_targets.astype(int)
    transition_counts = pd.DataFrame(transitions, index=train.index, columns=categories)
    transition_counts = transition_counts.groupby(train["main_category"]).sum()
    personalized_counts = transition_counts.reindex(test["main_category"], fill_value=0).to_numpy()
    global_scores = np.broadcast_to(popularity.to_numpy(), forest_scores.shape)
    affinity = personalized_counts + 20 * global_scores
    return {
        "Recent popularity": global_scores,
        "Same category then popularity": global_scores + test_pairs["same_category"].to_numpy().reshape(forest_scores.shape),
        "Smoothed category affinity": affinity,
        "Random forest ranker": forest_scores,
    }


def metrics(ranking, truths, categories):
    discounts = 1 / np.log2(np.arange(2, TOP_K + 2))
    recommended = categories.to_numpy()[ranking]
    relevance = np.asarray(
        [[category in truth for category in row] for row, truth in zip(recommended, truths, strict=True)]
    )
    hits = relevance.sum(axis=1)
    ideal = np.asarray([discounts[:min(len(truth), TOP_K)].sum() for truth in truths])
    return np.column_stack([hits > 0,
                            hits / np.asarray([len(truth) for truth in truths]),
                            (relevance @ discounts) / ideal])


def evaluate(train, test, categories, popularity):
    scores = rank_scores(train, test, categories, popularity)
    rng = np.random.default_rng(SEED)
    bootstrap = rng.integers(len(test), size=(2000, len(test)))
    per_buyer = {}
    for name, score in scores.items():
        # Ties use past popularity followed by alphabetical category order.
        order = np.lexsort((np.broadcast_to(-popularity.to_numpy(), score.shape), -score), axis=1)
        per_buyer[name] = metrics(order[:, :TOP_K], test["next_categories"], categories)
    comparisons = {
        "popularity": per_buyer["Recent popularity"][:, 2],
        "same_category": per_buyer["Same category then popularity"][:, 2],
    }
    summary = []
    for name, values in per_buyer.items():
        averages = values.mean(axis=0)
        row = {
            "method": name,
            "buyers_with_hit": int(values[:, 0].sum()),
            "hit_rate_at_5": averages[0],
            "recall_at_5": averages[1],
            "ndcg_at_5": averages[2],
        }
        for baseline_name, baseline_scores in comparisons.items():
            difference = values[:, 2] - baseline_scores
            low, high = np.quantile(difference[bootstrap].mean(axis=1), [0.025, 0.975])
            row[f"ndcg_delta_vs_{baseline_name}"] = difference.mean()
            row[f"ndcg_delta_vs_{baseline_name}_ci_low"] = low
            row[f"ndcg_delta_vs_{baseline_name}_ci_high"] = high
        summary.append(row)
    return pd.DataFrame(summary)


CATEGORY_LABELS = {
    "agro_industria_e_comercio": "Agricultural and industrial supplies",
    "alimentos_bebidas": "Food and drinks",
    "artigos_de_natal": "Christmas supplies",
    "artigos_de_festas": "Party supplies",
    "artes_e_artesanato": "Arts and crafts",
    "automotivo": "Automotive",
    "bebes": "Baby products",
    "beleza_saude": "Health and beauty",
    "cama_mesa_banho": "Bedding and bath",
    "cds_dvds_musicais": "Music CDs and DVDs",
    "cine_foto": "Cameras and photography",
    "consoles_games": "Consoles and games",
    "casa_conforto": "Home comfort",
    "casa_conforto_2": "Home comfort (second group)",
    "construcao_ferramentas_construcao": "Construction tools",
    "construcao_ferramentas_ferramentas": "Hand tools",
    "construcao_ferramentas_iluminacao": "Construction lighting",
    "construcao_ferramentas_jardim": "Garden and landscaping tools",
    "construcao_ferramentas_seguranca": "Safety equipment",
    "cool_stuff": "Gadgets and novelty items",
    "dvds_blu_ray": "DVDs and Blu-ray",
    "eletronicos": "Electronics",
    "eletrodomesticos_2": "Home appliances (second group)",
    "esporte_lazer": "Sports and leisure",
    "fashion_bolsas_e_acessorios": "Bags and fashion accessories",
    "fashion_calcados": "Footwear",
    "fashion_esporte": "Sportswear",
    "fashion_roupa_feminina": "Women's clothing",
    "fashion_roupa_infanto_juvenil": "Children's clothing",
    "fashion_roupa_masculina": "Men's clothing",
    "fashion_underwear_e_moda_praia": "Underwear and swimwear",
    "fraldas_higiene": "Diapers and hygiene",
    "informatica_acessorios": "Computers and accessories",
    "industria_comercio_e_negocios": "Business and industrial supplies",
    "livros_importados": "Imported books",
    "livros_interesse_geral": "General-interest books",
    "livros_tecnicos": "Technical books",
    "malas_acessorios": "Luggage and accessories",
    "market_place": "Marketplace services",
    "moveis_colchao_e_estofado": "Mattresses and upholstery",
    "moveis_cozinha_area_de_servico_jantar_e_jardim": "Kitchen, dining and outdoor furniture",
    "moveis_decoracao": "Furniture and decor",
    "moveis_escritorio": "Office furniture",
    "moveis_quarto": "Bedroom furniture",
    "moveis_sala": "Living room furniture",
    "pc_gamer": "Gaming PCs",
    "pcs": "Desktop computers",
    "perfumaria": "Fragrance",
    "pet_shop": "Pet supplies",
    "portateis_casa_forno_e_cafe": "Small kitchen appliances",
    "portateis_cozinha_e_preparadores_de_alimentos": "Food prep appliances",
    "relogios_presentes": "Watches and gifts",
    "seguros_e_servicos": "Insurance and services",
    "sinalizacao_e_seguranca": "Signage and safety",
    "tablets_impressao_imagem": "Tablets, printing and imaging",
    "telefonia": "Phones and accessories",
    "telefonia_fixa": "Landline phones",
    "utilidades_domesticas": "Household goods",
}


def export_catalog(catalog, data_dir, output_dir, portfolio_output):
    translations = pd.read_csv(data_dir / "product_category_name_translation.csv").set_index(CATEGORY)
    catalog = catalog.join(translations, validate="one_to_one")
    catalog["label"] = [
        CATEGORY_LABELS.get(category, str(translation).replace("_", " ").capitalize())
        for category, translation in catalog["product_category_name_english"].fillna(catalog.index.to_series()).items()
    ]
    rows = catalog[["label", "recent_orders", "historical_products"]].reset_index()
    rows.to_csv(output_dir / "catalog.csv", index=False)
    if portfolio_output:
        payload = rows.rename(columns={CATEGORY: "id", "recent_orders": "orders", "historical_products": "products"})
        portfolio_output.write_text(
            "// Generated from the public Olist catalog by recommendation.py.\n"
            f"const olistCategoryCatalog = {payload.to_json(orient='records', force_ascii=False)};\n",
            encoding="utf-8",
        )


def run(data_dir, output_dir, portfolio_output=None):
    cohort, quality, categories, popularity, historical_skus, catalog = recommendation_data(read_tables(data_dir))
    labeled = cohort["next_categories"].notna()
    train = cohort.loc[labeled & cohort["label_ready_at"].lt(TEST_START)]
    test = cohort.loc[labeled & cohort["score_at"].ge(TEST_START)]
    test_cohort = cohort.loc[cohort["score_at"].ge(TEST_START)]
    report = evaluate(train, test, categories, popularity)
    repeating_test = test_cohort.loc[test_cohort["days_to_repeat"].le(TARGET_DAYS)]
    sku_test = repeating_test.dropna(subset=["first_products", "next_products"])
    candidates = set(categories)
    sku_baskets = zip(sku_test["first_products"], sku_test["next_products"], strict=True)
    same_sku = sum(bool(first & next_) for first, next_ in sku_baskets)
    same_category = sum(
        category in truth for category, truth in zip(test["main_category"], test["next_categories"], strict=True)
    )
    segments = (
        cohort.assign(repeat_90d=cohort["days_to_repeat"].le(TARGET_DAYS))
        .groupby("promise_status", as_index=False)
        .agg(customers=("repeat_90d", "size"), repeat_buyers=("repeat_90d", "sum"), repeat_rate=("repeat_90d", "mean"))
    )
    digests = {}
    for name in FILES.values():
        with (data_dir / name).open("rb") as source:
            digests[name] = file_digest(source, "sha256").hexdigest()
    summary = {
        "scope": {
            "horizon_days": TARGET_DAYS, "fulfillment_days": FULFILLMENT_DAYS,
            "holdout_start": str(TEST_START), "snapshot_exclusive": str(SNAPSHOT),
            "first_test_score_at": str(test_cohort["score_at"].min()), "last_test_score_at": str(test_cohort["score_at"].max()),
            "last_training_label_ready_at": str(train["label_ready_at"].max()),
            "top_k": TOP_K, "paired_buyer_bootstrap_samples": 2000,
            "source_sha256": digests,
        },
        "unique_observed_buyers": quality["unique_customers"],
        "buyers_with_more_than_one_recorded_order": quality["customers_with_multiple_recorded_orders"],
        "training_buyers_with_next_category": len(train),
        "test_buyers": len(test_cohort),
        "test_qualifying_repeat_buyers": len(repeating_test),
        "test_buyers_with_next_category": len(test),
        "category_candidates_known_before_holdout": len(categories),
        "historical_sku_candidates_known_before_holdout": len(historical_skus),
        "test_buyers_with_any_next_category_in_candidates": sum(bool(truth & candidates) for truth in test["next_categories"]),
        "test_buyers_buying_first_main_category_again": same_category,
        "test_repeat_buyers_with_both_sku_baskets": len(sku_test),
        "test_repeat_buyers_buying_a_previous_sku": same_sku,
        "test_repeat_buyers_with_any_next_sku_in_historical_candidates": sum(bool(truth & historical_skus) for truth in sku_test["next_products"]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_dir / "ranking.csv", index=False)
    segments.to_csv(output_dir / "repeat_by_first_delivery.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    export_catalog(catalog, data_dir, output_dir, portfolio_output)
    print(report.to_string(index=False))
    print(segments.to_string(index=False))
    print(f"Saved aggregated results to {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/recommendation"))
    parser.add_argument("--portfolio-output", type=Path, help="Write the browser catalog asset.")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.portfolio_output)
