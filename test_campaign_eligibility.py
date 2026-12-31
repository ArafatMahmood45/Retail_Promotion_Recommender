"""Regression checks for the synthetic campaign coverage benchmark."""
import unittest

import pandas as pd

from audit_campaign_eligibility import build, counts


class CampaignEligibility(unittest.TestCase):
    def setUp(self):
        # Deliberately out of order, with one overlapping launch and one gap.
        self.offers = pd.DataFrame([
            ("b", "A", "boots", 5, 6),
            ("c", "B", "boots", 1, 9),
            ("a", "A", "shoes", 1, 9),
            ("d", "A", "shoes", 9, 10),
        ], columns=["promotion_id", "store_id", "promotion_category",
                    "start_date", "end_date"])
        for field in ("start_date", "end_date"):
            self.offers[field] = pd.to_datetime(self.offers[field], unit="D")
        self.offers["is_synthetic"] = True

    def test_replacement_never_revives_an_old_offer_or_extends_a_gap(self):
        original = self.offers.copy()
        campaigns, _, _ = build(self.offers)
        pd.testing.assert_frame_equal(self.offers, original)
        for day, expected in [(4, {"a", "c"}), (5, {"b", "c"}),
                              (6, {"b", "c"}), (7, {"c"}), (9, {"c", "d"})]:
            date = pd.to_datetime(day, unit="D")
            active = campaigns[(campaigns.start_date <= date) & (date <= campaigns.end_date)]
            self.assertEqual(set(active.promotion_id), expected, day)

    def test_no_future_or_cross_store_categories(self):
        campaigns, products, links = build(self.offers)
        for key, category, expected in [("a", "boots", (0, 0, 0)),
                                        ("c", "shoes", (0, 0, 0)),
                                        ("b", "shoes", (0, 1, 2))]:
            rows = campaigns[campaigns.promotion_id == key].itertuples()
            self.assertEqual(counts(rows, {category}, products, links), expected)

    def test_ten_matching_styles_still_count_as_one_deal(self):
        campaigns, products, links = build(self.offers, styles=5)
        rows = campaigns[campaigns.promotion_id == "d"].itertuples()
        self.assertEqual(counts(rows, {"shoes", "boots"}, products, links), (1, 1, 10))

    def test_reject_mixed_sources_and_ambiguous_keys(self):
        for column, value in [("is_synthetic", False), ("promotion_id", "a"),
                              ("start_date", self.offers.loc[2, "start_date"])]:
            bad = self.offers.copy()
            bad.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                build(bad)
