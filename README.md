# Olist marketplace analytics

## Executive summary

I used a public dataset of 99,441 Brazilian marketplace orders to test early delivery triage, forecast daily demand, and analyze reviews and repeat purchase. I would start with a controlled delivery pilot. In a historical replay of **July 2018**, the carrier checkpoint flagged **31 deliveries with a recorded late arrival**, compared with **23** for the historical route rule. Each policy reviewed **260 orders** under the same **5% daily limit**.

The replay covers one month and measures which orders the policies flagged. A randomized pilot would measure how many delays the team can prevent and the incremental cost per delay prevented. [Try the simulator](https://marcosrampaso.github.io/projects/brazilian_ecommerce.html#delivery-impact) · [Queue results](results/delivery-workflow/queue.csv)

- **Delivery quality.** Among rated orders, **64.2%** of late deliveries received 1–2 stars, compared with **9.5%** of deliveries that met their promise.
- **Demand planning.** Mean absolute forecast error fell from **36.5 to 25.6 orders per day** compared with the previous-day baseline.
- **Retention.** **1.12%** bought again within 90 days. Logistic regression found 16 eventual repeat buyers in 1,118 contact slots, compared with 15 using a simple segment rule.

## Carrier checkpoint and potential impact

The extended workflow gives operations a second risk score at the first 8 a.m. scan at least 48 hours after approval. The order must still be undelivered and have at least 24 hours left before the deadline. I added hours remaining, whether the handoff was observed by the scan, and elapsed time since a confirmed handoff. The export has event timestamps and lacks ingestion timestamps or the historical time of cancellation. The replay uses the event timestamps and cannot reconstruct what cancellations a team would already have known about.

I evaluated **5,451 eligible orders** in July 2018. Of those, **274** missed the deadline, including **146** with a recorded delivery after their promised date and before the September cutoff. Miss rates were **7.1%** without a confirmed handoff at the scan and **3.3%** with one. The original model kept its April training boundary. I updated the route rule and trained two new models using the same 76,556 historical checkpoint orders with deadlines elapsed before July. Both new models used the same gradient-boosting settings. Only one added the checkpoint features.

### Additional comparison at the 10% daily limit

| Policy | Average precision | Missed deadlines flagged | Recorded late arrivals flagged |
| --- | ---: | ---: | ---: |
| Historical route rule | 15.1% | 55 | 33 |
| Original approval model | 12.4% | 54 | 26 |
| Updated approval features | 16.6% | 61 | 35 |
| Carrier checkpoint model | **18.7%** | **74** | **42** |

Each policy could fill up to 10% of eligible orders per day, for **530 reviews**. The checkpoint flagged 37% more missed deadlines than the original model. The paired 95% interval for the gain in recorded late arrivals, from resampling seven-day blocks in July, ranged from **−3 to +40** versus the original model and approximately **−1 to +22** versus the route rule. The one-month holdout provides limited evidence about the size of the improvement. [Review limits of 5%, 10%, and 20%](results/delivery-workflow/queue.csv) · [Split and uncertainty details](results/delivery-workflow/summary.json)

![Missed deadlines flagged in the July replay with the same review limit](results/delivery-workflow/checkpoint-queue.png)

### Exploratory impact at 10% daily capacity

I applied prevention rates of 10%, 25%, and 40% to the recorded late arrivals flagged by each queue. Excluding cases without a recorded arrival by the snapshot avoids assigning them the same probability of recovery. The prevention rates are scenarios. Olist's public data does not measure whether or how an operations team intervened.

| Prevention rate | Original model | Route rule | Carrier checkpoint |
| --- | ---: | ---: | ---: |
| 10% | 2.6 | 3.3 | 4.2 |
| 25% | 6.5 | 8.25 | **10.5** |
| 40% | 10.4 | 13.2 | 16.8 |

The table gives expected delays prevented in the July replay at 530 reviews. At 25% effectiveness, the checkpoint yields **4.0 additional delays prevented** versus the original model, or **2.25** versus the route rule. At that effectiveness, the full checkpoint queue would break even before model costs if the cost of reviewing one order stayed below **1.98%** of the value of preventing one late delivery. The full net-value calculation is `avoided delays × value per avoided delay − reviews × cost per review − model operating cost`. A randomized pilot could estimate the prevention rate and measure actual handling costs. [Scenario calculations](results/delivery-workflow/impact.csv)

The [simulator](https://marcosrampaso.github.io/projects/brazilian_ecommerce.html#delivery-impact) starts at the 5% daily limit and lets readers compare both policies under the same review capacity and prevention assumptions.

## Delivery risk at order approval

I built a daily review queue to test whether an operations team could prioritize orders likely to miss their promised date. The target is an order still undelivered at the end of that calendar day, including orders with no delivery recorded by the snapshot. Features use data expected to be available at approval: seller and customer states, days until the promised date, approval lag, order value, freight share, item and distinct seller counts, and approval weekday. Each approved order contributes once. Multi-seller orders have their own origin group. The historical export supplies one version of order and seller fields.

Training uses **60,149 orders** with fully elapsed deadlines before April 2018. The test covers **19,989 orders** approved in April–June 2018 with their deadline before September 1. Of those, **1,163 (5.8%)** missed their deadline. The historical baseline estimates risk from the combination of route and lead-time band, shrunk toward the route and overall rate. The compared models were fixed before evaluation.

| Ranking | Average precision | Misses flagged with 1,956 reviews | Share of misses flagged |
| --- | ---: | ---: | ---: |
| Random ranking | 5.8% | — | — |
| Historical route and lead time | 15.8% | 298 | 25.6% |
| Logistic regression | 16.2% | 292 | 25.1% |
| Gradient boosting | 18.0% | 313 | 26.9% |

At a limit of 10% per approval day, gradient boosting identified **15 more** eventual missed deadlines than the route rule. The paired 95% bootstrap interval, resampling approval days, ranged from **−9 to +37** additional misses flagged with the models held fixed. This estimates ranking performance in a historical replay. The effect of intervening on an order would require a prospective trial. [All three review budgets](results/delivery-risk/queue.csv) · [Ranking scores](results/delivery-risk/ranking.csv) · [Split and quality counts](results/delivery-risk/summary.json)

![Comparison of missed deadlines flagged with a 10% daily review budget](results/delivery-risk/delivery-risk-queue.png)

## Repeat purchase

At the delivery of a customer's first recorded order, can a marketplace use information it already has to rank customers by their likelihood of placing another order within 90 days? I audited the public Olist data, built time-bounded cohorts, and compared two classifiers with a simple segment rule on later customers.

## Results

Among **41,741 customers** with complete follow-up for all three horizons:

| Days after first delivery | Customers with a qualifying repeat order | Repeat rate |
| ---: | ---: | ---: |
| 30 | 243 | 0.58% |
| 90 | 469 | 1.12% |
| 180 | 749 | 1.79% |

Ignoring repeat orders placed in the first 24 hours yields 445 repeat buyers at 90 days (1.07%). In the wider 90-day observation group, 675 of 61,435 customers placed another order, and 655 placed one that met the delivery requirement. The monthly view uses complete first-delivery months and Wilson 95% intervals.

![Repeat purchase at 30, 90, and 180 days using a common cohort](results/repurchase-horizons.png)

![Monthly 90-day repeat-purchase rates with Wilson 95% intervals](results/repurchase-cohorts.png)

## Dataset and target

- **Source.** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The snapshot contains 99,441 order records and 96,096 distinct buyers. The four input file hashes and quality counts are in [summary.json](results/summary.json).
- **Unit of analysis.** One row per `customer_unique_id`. I identify the first recorded order across all statuses and evaluate a customer when that order is validly delivered. Another order already placed by delivery time removes the customer from eligibility, regardless of its later status.
- **Observable dates.** First orders were placed on or after February 1, 2017, after the sparse months at the start of the dataset. I used September 1, 2018 as the exclusive snapshot cutoff. The source has 6,512 purchases in August and only 16 in September. The full calendar counts are in [calendar_coverage.csv](results/calendar_coverage.csv).
- **Positive outcome.** A new order placed strictly after first delivery and within the chosen horizon, with a valid delivery within 45 days of its own purchase and before the cutoff. A customer contributes only if the horizon plus 45 days finishes before the cutoff. Eight orders marked delivered lack a delivery timestamp, and 1,092 valid deliveries take more than 45 days. For missing first-order categories, the model uses an explicit unknown group.
- **Limits.** This is time-bounded, within-dataset repeat purchase. Purchases before the dataset, later purchases, and transactions outside the observed marketplaces are unobserved. The 45-day fulfillment limit trades outcome coverage for consistent label availability.

## Temporal evaluation

The models use information available by first delivery: destination state, category of the most expensive item, item and seller counts, total item price and freight, and promised and observed delivery timing. Delivery against promise is measured by calendar day. Reviews, subsequent orders, and identifiers are excluded from the feature matrix. The source is a historical export, so it cannot verify point-in-time versions of product metadata.

Training has **24,747 customers** and **291 repeaters**. Holdout covers March 1 to April 18, 2018, with **11,188 customers** and **103 repeaters**. Only training customers whose 90-day label plus 45-day fulfillment window finished strictly before March 1 were used. This leaves 25,500 eligible 90-day customers in the gap. Encoding and imputation are fit on training alone. The candidates and parameters were fixed for the comparison. The segment rule shrinks first-order category × delivery-promise status rates toward training prevalence.

| Holdout ranking | Average precision | Precision at 10% | Recall at 10% | Lift at 10% |
| --- | ---: | ---: | ---: | ---: |
| Random selection | 0.92% | 0.92% | 9.99% | 1.00× |
| Smoothed segment rate | 1.05% | 1.34% | 14.56% | 1.46× |
| Logistic regression | 1.17% | 1.43% | 15.53% | 1.55× |
| Gradient boosting | 0.96% | 0.63% | 6.80% | 0.68× |

At 1,118 contact slots, the logistic ranking contained 16 buyers who eventually returned, the segment ranking contained 15, and random selection would contain 10.29 on average. The 95% interval for logistic regression's AP difference versus the segment rule is −0.18 to +0.52 percentage points. Its top-10% lift interval is 0.90× to 2.20×.

![Average precision and top-10% precision on the later holdout](results/model-comparison.png)

Average precision is compared with the repeat rate in the holdout. Lift compares precision in the highest-scored 10% with the same rate. The prevalence row represents the expected result from picking customers at random. The two models and the segment baseline use the same customers in each of 400 paired bootstrap resamples. The intervals describe holdout sampling uncertainty conditional on the trained models. [All metrics](results/model_metrics.csv) · [Intervals](results/model_intervals.csv) · [5%, 10%, and 20% capacity scenarios](results/model_budget.csv)

## Retention decision

The results offer too little evidence to use the model for outreach. The comparison counts customers who returned in historical data, where the incremental effect and cost of a campaign are unknown. A team with consent and campaign exposure data could test an offer randomly and measure incremental repeat purchases and net value.

## Retention and next-order recommendations

The observed outcome is a qualifying repurchase within 90 days of delivery. The dataset follows orders from multiple marketplaces and does not expose account closures or the customer's purchases outside the snapshot. The wider cohort had 655 repeat buyers among 61,435 customers with enough follow-up. After a late first delivery, 30 of 4,342 customers bought again (0.69%), compared with 625 of 57,093 after on-time delivery (1.09%). The difference is descriptive and may also reflect product, region, or customer differences. [Cohort counts](results/recommendation/repeat_by_first_delivery.csv)

The existing delivery-time models show limited value for deciding whom to contact. At the 10% shortlist limit, logistic regression identified 16 later repeat buyers, the segment rule 15, and gradient boosting 7, all in 1,118 slots. A propensity model estimates who is likely to return under historical conditions. An uplift model would require campaign exposure and outcomes, preferably from random assignment, to estimate who is more likely to return because of outreach. [Shortlist metrics](results/model_budget.csv) · [Paired intervals](results/model_intervals.csv)

### Predicting categories in the next purchase

I ranked all 72 categories with a recorded delivery before March 1, 2018. I trained the Random Forest on buyer–category pairs for 287 repeat buyers with known categories and outcomes that had fully matured before that date. It uses category, state, first-order value, freight, and delivery features available when the first order arrives. The targets are all known categories in the first qualifying repeat order. I scored buyers whose first order arrived from March 1 through April 18, with enough follow-up to verify the same repeat-purchase definition. Of 11,188 test buyers, 103 made a qualifying repeat purchase. All 103 had a known category in that next order.

| Method | Buyers with a hit in the top 5 | Recall@5 | NDCG@5 |
| --- | ---: | ---: | ---: |
| Recent popularity | 44/103 (42.7%) | 0.417 | 0.252 |
| First order’s main category, then popularity | **68/103 (66.0%)** | **0.655** | **0.590** |
| Smoothed transitions between categories | 61/103 (59.2%) | 0.587 | 0.515 |
| Random Forest ranker | **68/103 (66.0%)** | **0.655** | 0.585 |

A hit measures whether at least one recommended category appeared in the next order. Recall measures the fraction of next-order categories surfaced, and NDCG gives more credit to relevant categories near the top. The simple rule and Random Forest tied on hits and recall. For Random Forest minus the simple rule, the paired 95% NDCG difference interval was −0.039 to +0.028. The first order’s main category reappeared in 54 of the 103 next orders. Only 23 buyers bought any SKU from their first order again. Even with 19,693 known SKUs before the cutoff, just 55 buyers purchased at least one SKU from that frozen list. Historical sales are a proxy for a catalog and cannot establish what was in stock or visible on the day. [Ranking metrics and paired intervals](results/recommendation/ranking.csv) · [Scope and dataset hashes](results/recommendation/summary.json)

The benchmark is conditional on the buyer coming back. The public dataset lacks exposure logs, clicks, campaign assignments, and live stock. The top-5 results estimate agreement with later purchases. They do not estimate incremental sales. [Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) · [Temporal evaluation](https://arxiv.org/abs/2010.11060)

### What to pilot

1. **Recover the first delivery experience.** Among customers with late first orders, randomly assign proactive communication and recovery support versus the existing support flow. Compare incremental 90-day repurchase, support contacts, and contribution margin after costs.
2. **Test category recommendations.** Compare the same-category ranking with a popular-category list and a group without recommendations. Hold message timing and eligibility constant. Fill categories with in-stock products where the channel supports it. Track views, clicks, conversion, 90-day repurchase, and incremental margin.
3. **Expand the model after collecting interaction data.** With product impressions, clicks, and significantly more interactions per customer, compare item similarity or implicit-feedback matrix factorization for retrieving candidates, and compare tree-based rankers on the same candidate list. [Implicit-feedback factorization](https://doi.org/10.1109/ICDM.2008.22)

Reproduce the offline benchmark with `python recommendation.py --data-dir data/raw`. It writes aggregated outputs under `results/recommendation/`. The [category catalog](results/recommendation/catalog.csv) counts distinct historical products and deliveries in the 90 days before the test cutoff. The browser demo runs the same category-first rule and can show the popularity-only ranking for comparison.

To regenerate the browser asset with the portfolio as a sibling checkout, add `--portfolio-output ../portfolio/assets/data/olist-category-catalog.js`. The output contains category labels and aggregate counts.

## Six marketplace questions

I also analyzed 82,941 delivered orders placed from February 2017 through June 2018, using deliveries and review answers recorded before September 2018. The analysis aggregates the item table to one row per order and counts distinct sellers. When multiple reviews appear for an order, it keeps the most recent answer before the snapshot cutoff. The sales forecast uses a separate window and includes every order placed, regardless of its eventual status. [Data hashes and evaluation counts](results/marketplace/marketplace_summary.json)

| Question | Result |
| --- | --- |
| **NLP. What appears in written reviews?** | A TF-IDF logistic classifier reached **0.910 average precision** on 7,060 later comments with 1–2 or 4–5 stars. The low-score base rate was 23.2%. A separate Portuguese keyword analysis found late or missing delivery in 20.6% of low-rated comments and 1.1% of high-rated comments. Fast delivery appeared in 27.1% of high-rated comments. [Themes](results/marketplace/review_topics.csv) |
| **Clustering. What can we learn from orders without text?** | I fit four K-means groups using scaled fulfillment and order features, leaving ratings and comments out of the clustering. Of 48,724 orders with a rating and no written comment, 22.0% in the cluster with a median of two sellers scored 1–2 stars (369 ratings). The fastest cluster had 3.1% low ratings (23,210 ratings). Individual reasons and the sentiment of 605 unrated customers are unobserved. [Segment profiles](results/marketplace/experience_segments.csv) |
| **Sales prediction. Can we forecast next-day demand?** | A Ridge model using weekday and past daily counts averaged **25.6 orders of absolute error per day** on 61 consecutive days in June and July 2018, versus 36.5 for the previous-day baseline, the best of three simple rules. The model was fitted before June and received each day's actual count only for later predictions. The target is orders placed. [Forecast scores](results/marketplace/forecast_metrics.csv) · [Daily forecasts](results/marketplace/forecast_daily.csv) |
| **Delivery. Where would I start investigating?** | **64.2%** of rated late orders received 1–2 stars (5,764 ratings), versus **9.5%** of rated on-time orders (76,572 ratings). Among orders with valid stage timestamps, median carrier transit was 27.4 days for late orders and 7.1 for on-time orders. São Paulo → Rio de Janeiro accounted for the most late orders among single-seller routes with at least 200 orders, at 1,117 of 7,143. [Timing and ratings](results/marketplace/delivery_ratings.csv) · [Routes](results/marketplace/delivery_routes.csv) |
| **Product quality. Where does dissatisfaction persist on time?** | Office furniture had 17.7% low ratings out of 1,042, followed by audio at 14.6% out of 253. The comparison uses on-time orders with a single known category and at least 200 ratings per category. Order ratings can identify categories to investigate for product, packaging, and fulfillment issues. [Category ratings](results/marketplace/category_ratings.csv) |
| **Feature engineering. What can a model know at scoring time?** | Item and distinct seller counts, item value, freight share, and the promised delivery date are known at order time. State-to-state routes use single-seller orders. Actual arrival and a late-delivery flag first become available after delivery, and reviews arrive later. Forecast lags and rolling means end before the day being predicted. |

The review model measures how well the written comments reflect the accompanying rating. Training uses reviews answered before April 1, 2018, and testing uses purchases from April through June 2018. The keyword rules capture explicit mentions and may miss negations, paraphrases, and spelling variants. The clusters and rating comparisons are descriptive. [Review themes chart](results/marketplace/review-themes.png) · [Delivery chart](results/marketplace/delivery-and-ratings.png) · [Forecast chart](results/marketplace/order-forecast.png)

## Ranked business opportunities

I ranked the opportunities by strength of evidence, operational reach, and how directly a team could test the proposed action. The order reflects those criteria and the historical results.

| Priority | Action and evidence | Success metric |
| ---: | --- | --- |
| 1 | **Pilot earlier delivery triage.** Compare the checkpoint and route rule at equal review capacity. In the July 2018 replay they flagged 31 and 23 recorded late arrivals, respectively, with 260 reviews each. [Queue results](results/delivery-workflow/queue.csv) | On-time delivery rate among eligible orders and review time per delay prevented. |
| 2 | **Investigate São Paulo → Rio de Janeiro.** Separate handoff and transit delays by seller and carrier. It recorded 1,117 late deliveries out of 7,143 single-seller deliveries. [Routes](results/marketplace/delivery_routes.csv) | Late delivery rate and 90th-percentile transit time on the route. |
| 3 | **Test forecast-informed staffing.** Compare the forecast with actual team workload. Daily order volume error was about 30% lower than the previous-day baseline on 61 test days. [Forecast scores](results/marketplace/forecast_metrics.csv) | End-of-day backlog and overtime. |
| 4 | **Investigate low ratings after on-time delivery.** Review complaints and returns for office furniture and audio, where 17.7% and 14.6% of rated, on-time, single-category orders received 1–2 stars. [Category ratings](results/marketplace/category_ratings.csv) | Low-rating share and return rate by category. |
| 5 | **Test a small retention campaign.** Use the segment rule in a randomized offer test. In the historical shortlist, the model found one more returning buyer in 1,118 slots. [Outreach scenarios](results/model_budget.csv) | Incremental repeat purchase and contribution margin after campaign costs. |

## Run locally

Use Python 3.14. Download the [public Kaggle dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and extract it to `data/raw/`. If you have the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md) configured, run `kaggle datasets download olistbr/brazilian-ecommerce --unzip -p data/raw`. The analyses read orders, customers, order items, and products. The delivery models also read sellers. The marketplace analysis uses those five tables plus reviews and category translations. Raw files stay local.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python analysis.py --data-dir data/raw --output-dir results
python marketplace.py --data-dir data/raw --output-dir results/marketplace
python delivery_risk.py --data-dir data/raw --output-dir results/delivery-risk
python delivery_workflow.py --data-dir data/raw --output-dir results/delivery-workflow
```

The commands regenerate the charts, coverage and cohort tables, data-quality audit, model metrics, and marketplace aggregates. The [initial notebook](notebooks/01_exploratory_analysis.ipynb) records an earlier RFM exploration. The pipeline above replaces its recency-based label and corrects the customer and item aggregation.

To redraw the Olist route map, run `python logistics_cover.py --boundaries ../portfolio/assets/maps/south-america-basemap.geojson --output logistics-routes.png` with the portfolio checkout as a sibling directory. It reads the aggregate interstate routes from `results/marketplace/delivery_routes.csv` and draws schematic connections on [IBGE state boundaries](https://www.ibge.gov.br/geociencias/organizacao-do-territorio/malhas-territoriais/15774-malhas.html).

After regenerating the analysis outputs, run `python export_portfolio_data.py --output ../portfolio/assets/olist-data.js` to update the portfolio charts and simulator. The script exports only aggregate results and lets the case run from a local file.

[Recruiter summary and demo script (Portuguese)](DEMO.md)

**Marcos Bezner** · Computer Science, Federal University of Technology – Paraná (UTFPR)
