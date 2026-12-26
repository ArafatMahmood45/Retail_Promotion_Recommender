"""Run python -m unittest test_catalog_depth from the repository root."""
import unittest
from unittest.mock import patch

import pandas as pd

import audit_catalog_depth as audit


def events(*rows):
    frame = pd.DataFrame(rows, columns=['interaction_timestamp', 'user_id', 'promotion_id'])
    frame['interaction_timestamp'] = pd.to_datetime(frame.interaction_timestamp)
    return frame


class CatalogDepthTest(unittest.TestCase):
    def setUp(self):
        self.users = pd.DataFrame({
            'user_id': [1, 2],
            'created_at': pd.to_datetime(['2026-01-01', '2026-01-05']),
            'primary_store_category': 'Sports',
            'secondary_store_category': 'Fashion',
            'preferred_product_categories': '["Shoes"]',
        })
        self.offers = pd.DataFrame({
            'promotion_id': range(1, 8),
            'store_id': [1, 1, 1, 1, 1, 2, 3],
            'store_category': 'Sports',
            'promotion_category': 'Shoes',
            'is_synthetic': True,
            'start_date': pd.to_datetime(['2026-01-01'] * 5 + ['2026-01-04', '2026-01-05']),
            'end_date': pd.to_datetime(['2026-01-10'] * 5 + ['2026-01-04', '2026-01-10']),
        })
        self.train = events(('2026-01-02', 1, 1))
        self.validation = events(('2026-01-05', 1, 3), ('2026-01-03', 1, 1),
                                 ('2026-01-04', 1, 2))
        self.test = events(('2026-01-06', 1, 4), ('2026-01-08', 1, 7))

    def replay(self):
        results = {}
        with patch.object(audit, 'read_data', return_value=(self.users, self.offers)), \
             patch.object(audit.pd, 'read_csv', side_effect=[self.train, self.validation, self.test]), \
             patch.object(audit, 'report', side_effect=lambda key, rows: results.update({key: dict(rows)})):
            audit.main()
        return results

    def test_midnight_cutoff_and_split_carryover(self):
        with patch.object(audit, 'depth', wraps=audit.depth) as measure:
            rows = self.replay()
        self.assertEqual([[p.promotion_id for p in call.args[0]]
                          for call in measure.call_args_list],
                         [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], [1, 2, 3, 4, 5, 7]])
        # Jan 4: one-day offer 6 counts, future offer 7 cannot count.
        # Offer 1 is already seen, but the midnight event for 2 must stay hidden.
        self.assertEqual(rows['validation'], {1: [(False, False, False, False, False, True)]})
        # Jan 7: shopper 2 is eligible even without visits. Shopper 1 has seen
        # 1-4 but the future interaction with 7 must not remove the second store.
        self.assertEqual(rows['test'][2], [(False, False, False, False, False, True)])
        self.assertEqual(rows['test'][1], [(True, True, False, True, False, True)])

    def test_validation_tail_counts_before_test(self):
        self.validation.loc[0, 'promotion_id'] = 7
        self.assertFalse(self.replay()['test'][1][0][-1])

    def test_same_store_and_different_products_do_not_create_alternatives(self):
        self.offers.loc[5, 'promotion_category'] = 'Bags'
        self.users['preferred_product_categories'] = '["Shoes", "Bags"]'
        self.assertFalse(self.replay()['validation'][1][0][-1])

    def test_overlapping_windows_are_rejected(self):
        self.test = events(('2026-01-04', 1, 7))
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            self.replay()

    def test_real_catalog_is_rejected(self):
        self.offers.loc[0, 'is_synthetic'] = False
        with self.assertRaisesRegex(ValueError, 'Synthetic'):
            self.replay()
