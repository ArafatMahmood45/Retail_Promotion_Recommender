"""Run python audit_campaign_eligibility.py for a synthetic supply sensitivity check.

Keep original expiry dates and truncate at the next launch per store.
Compare advertised category alone against a hypothetical broad campaign
covering every category advertised at that store by launch. Two synthetic
styles per category illustrate duplicate inflation, not inventory estimates.
No claim of real eligibility. No history filtering or ranking: changed terms
invalidate historical responses. Preferences only score fixed scenarios.
"""
from collections import defaultdict
from unittest.mock import patch

import numpy as np
import pandas as pd

import audit_catalog_depth as replay


def build(offers, styles=2):
    if not offers.is_synthetic.eq(True).all() or styles < 1:
        raise ValueError("Synthetic offers and positive style count required")
    if offers.promotion_id.duplicated().any() or offers.duplicated(
            ["store_id", "start_date"]).any():
        raise ValueError("Ambiguous promotion or launch")
    campaigns = offers.sort_values(["store_id", "start_date"]).copy()
    next_start = campaigns.groupby("store_id").start_date.shift(-1)
    campaigns["end_date"] = campaigns.end_date.where(
        ~(next_start <= campaigns.end_date), next_start - pd.Timedelta(days=1))
    products = {}
    links = {}
    inventory = defaultdict(set)
    for row in campaigns.itertuples():
        for i in range(styles):
            sku = (row.store_id, row.promotion_category, i)
            products[sku] = row.promotion_category
            inventory[row.store_id].add(sku)
        # Snapshot eligibility so later launches cannot change previous terms.
        links[row.promotion_id] = frozenset(inventory[row.store_id])
    return campaigns, products, links


def counts(active, preferred, products, links):
    advertised = set()
    broad = set()
    items = set()
    for row in active:
        key = row.promotion_id
        if row.promotion_category in preferred:
            advertised.add(key)
        for sku in links[key]:
            if products[sku] in preferred:
                items.add((key, sku))
                broad.add(key)
    return len(advertised), len(broad), len(items)


def report(split, rows):
    if not rows:
        raise ValueError("No full days")
    draws = np.random.default_rng(30).integers(len(rows), size=(2000, len(rows)))
    print(split, len(rows), "shoppers", sum(map(len, rows.values())), "shopper-days")
    for metric, transform in [("mean", lambda x: x), ("coverage at 10 (%)", lambda x: 100 * (x >= 10))]:
        narrow, broad, items = np.array([
            transform(np.asarray(days)).mean(axis=0) for days in rows.values()
        ]).T
        for label, v in [("advertised", narrow), ("broad", broad),
                         ("paired gain", broad - narrow), ("item rows", items)]:
            ci = np.percentile(v[draws].mean(axis=1), [2.5, 97.5])
            print(metric, label, np.round([v.mean(), *ci], 3), "(95% shopper CI, fixed calendar)")


def main():
    users, offers = replay.read_data()
    campaigns, products, links = build(offers)

    def measure(active, seen, preferred, categories):
        return counts(active, preferred, products, links)

    with patch.object(replay, "read_data", return_value=(users, campaigns)), \
         patch.object(replay, "depth", measure), patch.object(replay, "report", report):
        replay.main()


if __name__ == "__main__":
    main()
