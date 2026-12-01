import unittest

import pandas as pd

from analysis import DELIVERY
from delivery_risk import TARGET
from delivery_workflow import build_checkpoints
from marketplace import APPROVED


class CarrierCheckpointTests(unittest.TestCase):
    def test_scan_uses_only_available_events_and_keeps_actionable_orders(self):
        order_ids = ["confirmed", "future", "invalid", "delivered", "urgent"]
        orders = pd.DataFrame({
            "order_id": order_ids,
            APPROVED: pd.to_datetime(["2018-07-01 08:00:00"] * 5),
            DELIVERY: pd.to_datetime([None, "2018-07-07 08:00:00", None, "2018-07-03 08:00:00", None]),
            "promised_day": pd.to_datetime(["2018-07-06"] * 4 + ["2018-07-03"]),
            TARGET: [True, True, True, False, True],
        })
        carrier_dates = pd.Series(pd.to_datetime([
            "2018-07-03 08:00:00", "2018-07-03 08:00:01", "2018-07-01 07:59:59", None, None,
        ]), index=order_ids)

        rows = build_checkpoints(orders, carrier_dates).set_index("order_id")
        self.assertEqual(rows.index.tolist(), ["confirmed", "future", "invalid"])
        self.assertTrue(rows["check_at"].eq(pd.Timestamp("2018-07-03 08:00:00")).all())
        self.assertEqual(rows["handoff_known"].tolist(), [1, 0, 0])
        self.assertEqual(rows["hours_since_handoff"].tolist(), [0, -1, -1])
        self.assertEqual(rows["recorded_late"].tolist(), [False, True, False])

    def test_approval_after_daily_cutoff_rolls_to_next_scan(self):
        orders = pd.DataFrame({
            "order_id": ["order"],
            APPROVED: pd.to_datetime(["2018-07-01 08:00:01"]),
            DELIVERY: pd.to_datetime([None]),
            "promised_day": pd.to_datetime(["2018-07-06"]),
            TARGET: [True],
        })
        carrier_dates = pd.Series(pd.to_datetime([None]), index=["order"])
        rows = build_checkpoints(orders, carrier_dates)
        self.assertEqual(rows.iloc[0]["check_at"], pd.Timestamp("2018-07-04 08:00:00"))
