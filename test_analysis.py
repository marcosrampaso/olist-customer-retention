"""Regression checks for the repeat-event and temporal eligibility rules."""

import unittest

import pandas as pd

from analysis import CUSTOMER, DELIVERY, PROMISE, PURCHASE, build_cohort, mature


class RepeatEventTests(unittest.TestCase):
    def test_eligibility_and_repeat_require_timestamps_available_at_each_boundary(self):
        records = [
            ("repeat", "2017-05-01", "2017-05-10", "delivered"),
            ("repeat", "2017-08-08", "2017-09-22", "delivered"),  # day 90, fulfilled in 45
            ("fast", "2017-05-01", "2017-05-10", "delivered"),
            ("fast", "2017-05-11", "2017-05-12", "delivered"),
            ("fast", "2017-05-13", "2017-05-14", "delivered"),
            ("late", "2017-05-01", "2017-05-10", "delivered"),
            ("late", "2017-05-15", "2017-07-01", "delivered"),  # 47-day fulfillment
            ("already", "2017-05-01", "2017-05-10", "delivered"),
            ("already", "2017-05-10", None, "canceled"),
            ("cancel", "2017-05-01", None, "canceled"),
            ("cancel", "2017-05-14", "2017-05-20", "delivered"),
            ("invalid", "2017-05-01", "2017-04-30", "delivered"),
            ("immature", "2018-04-18", "2018-04-19", "delivered"),  # 135 days at snapshot
        ]
        orders = []
        customers = []
        for key, (customer, purchase, delivery, status) in enumerate(records):
            orders.append({
                "order_id": key, "customer_id": key, "order_status": status,
                PURCHASE: purchase + " 00:00:00",
                DELIVERY: delivery + " 00:00:00" if delivery else None,
                PROMISE: "2018-05-01 00:00:00",
            })
            customers.append({"customer_id": key, CUSTOMER: customer, "customer_state": "SP"})

        cohort, quality, _ = build_cohort({
            "orders": pd.DataFrame(orders), "customers": pd.DataFrame(customers),
        })
        self.assertEqual(set(cohort.index), {"repeat", "fast", "late", "immature"})
        self.assertEqual(cohort.loc["repeat", "days_to_repeat"], 90)
        self.assertEqual(cohort.loc["fast", "days_to_repeat"], 1)
        self.assertEqual(cohort.loc["fast", "days_to_repeat_after_24h"], 3)
        self.assertTrue(pd.isna(cohort.loc["late", "days_to_repeat"]))
        self.assertFalse(mature(cohort, 90).loc["immature"])
        self.assertEqual(quality["excluded_already_reordered_at_delivery"], 1)
        self.assertEqual(quality["delivered_status_timestamp_before_purchase"], 1)


if __name__ == "__main__":
    unittest.main()
