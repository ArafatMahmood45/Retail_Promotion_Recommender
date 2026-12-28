"""Offline assortment sensitivity. Run python audit_store_expansion.py.

Triple the number of synthetic stores by resampling full campaign
calendars with replacement. For the same sampled campaigns, compare putting
them at the source retailer versus separate hypothetical retailers. Count
one choice per (store, exact preferred category) to cap repeated promotions.
No shopper history exclusions: this is gross potential supply, not unseen
inventory, actual deals, click labels or a ranking metric. New stores reuse
the original category mix. No inference about real Square One retailers.
"""
from collections import Counter
from unittest.mock import patch

import numpy as np

import audit_catalog_depth as replay

SEEDS = tuple(range(10))
TARGET = 10


def choices(active, products, copies):
    pairs = {(p.store_id, p.promotion_category) for p in active
             if p.promotion_category in products}
    counts = Counter(store for store, _ in pairs)
    # Adding identical categories at their original stores creates no
    # additional distinct pairs. New retailers can offer the same categories.
    return [len(pairs)] + [
        len(pairs) + sum(n * weights[store] for store, n in counts.items())
        for weights in copies
    ]


def report(split, rows):
    if not rows:
        raise ValueError("No full evaluation days")
    # Average within shopper first. Resample shoppers holding the scenarios
    # fixed. Also show the range across simulated calendars separately.
    rates = np.array([(np.asarray(days) >= TARGET).mean(axis=0)
                      for days in rows.values()]) * 100
    baseline = rates[:, 0]
    expanded = rates[:, 1:].mean(axis=1)
    draws = np.random.default_rng(28).integers(len(rows), size=(2000, len(rows)))
    print(split, len(rows), "shoppers", sum(map(len, rows.values())), "shopper-days")
    for name, values in (("original / same-store %", baseline),
                         ("expanded %", expanded),
                         ("paired change pp", expanded - baseline)):
        ci = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
        print(name, np.round([values.mean(), *ci], 3), "(mean, 95% shopper CI)")
    by_seed = rates[:, 1:].mean(axis=0)
    print("expanded % seed range", np.round([by_seed.min(), by_seed.max()], 3))


def main():
    users, offers = replay.read_data()
    stores = sorted(offers.store_id.unique())
    # Draw once per seed, before looking at preferences. Keep each store's
    # original dates intact, including days when it has no active campaigns.
    copies = [Counter(np.random.default_rng(seed).choice(stores, 2 * len(stores)))
              for seed in SEEDS]
    print(len(stores), "original stores,", 3 * len(stores), "expanded")
    cache = {}

    def measure(active, seen, products, categories):
        key = (tuple(p.promotion_id for p in active), frozenset(products))
        if key not in cache:
            cache[key] = choices(active, products, copies)
        return cache[key]

    # Reuse the synthetic guard, registration checks and full-day boundaries.
    with patch.object(replay, "read_data", return_value=(users, offers)), \
         patch.object(replay, "depth", measure), patch.object(replay, "report", report):
        replay.main()


if __name__ == "__main__":
    main()
