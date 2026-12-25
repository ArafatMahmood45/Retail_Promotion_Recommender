"""Run python audit_catalog_depth.py from the repository root (pandas, numpy).

Supply before ranking, one observation per registered shopper at the start
of each full evaluation day, including days without a visit. Use hidden
preferences for diagnostics only. Exact promotion categories are a narrow
proxy for relevance. Store IDs proxy retailers, not necessarily brands.
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from generate_interactions import BASE_DIR, parse_categories, read_data


def depth(active, seen, products, categories):
    unseen = [p for p in active if p.promotion_id not in seen]
    matches = [p for p in unseen if p.promotion_category in products]
    stores = defaultdict(set)
    for p in matches:
        stores[p.promotion_category].add(p.store_id)
    return (len(unseen) < 5,
            sum(p.store_category in categories for p in unseen) < 5,
            sum(p.promotion_category in products for p in active) < 5,
            len(matches) < 5,
            not matches,
            any(len(ids) >= 2 for ids in stores.values()))


def main():
    users, offers = read_data()
    if not offers.is_synthetic.eq(True).all():
        raise ValueError('Synthetic catalog required')
    profiles = {u.user_id: (u.created_at, parse_categories(u.preferred_product_categories),
                             {u.primary_store_category, u.secondary_store_category})
                for u in users.itertuples()}
    seen = defaultdict(set)
    previous_end = None
    for split in ('train', 'validation', 'test'):
        frame = pd.read_csv(BASE_DIR / 'prepared_data' / f'{split}.csv',
                            parse_dates=['interaction_timestamp'])
        events = iter(frame.sort_values('interaction_timestamp').itertuples())
        event = next(events)
        if previous_end is not None and event.interaction_timestamp < previous_end:
            raise ValueError('Overlapping time windows')
        previous_end = frame.interaction_timestamp.max()
        rows = defaultdict(list)
        if split != 'train':
            days = pd.date_range(event.interaction_timestamp.normalize(),
                                 previous_end.normalize(), freq='D')[1:-1]
            for day in days:
                while event and event.interaction_timestamp < day:
                    seen[event.user_id].add(event.promotion_id)
                    event = next(events, None)
                active = list(offers[(offers.start_date <= day) &
                                     (offers.end_date >= day)].itertuples())
                for uid, (created, products, categories) in profiles.items():
                    if created <= day:
                        rows[uid].append(depth(active, seen[uid], products, categories))
            report(split, rows)
        # Carry all remaining interactions into the next window.
        while event:
            seen[event.user_id].add(event.promotion_id)
            event = next(events, None)


def report(split, rows):
    if not rows:
        raise ValueError('No full shopper days')
    print(split, len(rows), 'shoppers', sum(map(len, rows.values())), 'shopper-days')
    values = np.array([np.mean(days, axis=0) for days in rows.values()])
    # Equal shopper weights. Resample whole shoppers, holding catalog and dates fixed.
    idx = np.random.default_rng(20261225).integers(len(values), size=(2000, len(values)))
    labels = ['<5 unseen overall', '<5 unseen primary/secondary store category',
              '<5 preferred product before exclusions', '<5 unseen preferred product',
              'zero unseen preferred product', 'same preferred product category across 2+ stores (unseen offers)']
    for label, rates in zip(labels, values.T):
        ci = np.percentile(rates[idx].mean(1), [2.5, 97.5])
        print(label, '% [estimate, 95% CI]', (100 * np.r_[rates.mean(), ci]).round(2))


if __name__ == '__main__':
    main()
