"""Offline top-10 supply benchmark. Run python audit_top10_supply.py.

Uses the same full-day windows and history exclusions as audit_catalog_depth.
Hidden preferences are diagnostic only. Broad matches are a sensitivity
check, not extra positives. No visits, labels or offers are generated.
Intervals resample shoppers with their entire histories, conditional on
this synthetic catalog and date range. They do not measure ranking quality.
"""
from unittest.mock import patch

import numpy as np

import audit_catalog_depth as replay

K = 10
LABELS = (
    "Any unseen offers >= 10",
    "Exact preferred product matches >= 10 before history exclusions",
    "Exact unseen matches >= 10",
    "Exact unseen matches >= 10 with at least two stores",
    "Unseen product OR primary/secondary store category matches >= 10",
    "Mean exact unseen matches (capped at 10)",
    "Mean distinct stores with exact unseen matches",
    "Mean missing slots due to catalog alone",
    "Mean additional missing slots due to history exclusions",
)


def measure(active, seen, products, categories):
    unseen = [p for p in active if p.promotion_id not in seen]
    exact = [p for p in unseen if p.promotion_category in products]
    stores = len({p.store_id for p in exact})
    before = sum(p.promotion_category in products for p in active)
    broad = sum(p.promotion_category in products or p.store_category in categories
                for p in unseen)
    filled = min(K, len(exact))
    available = min(K, before)
    return (len(unseen) >= K, before >= K, filled == K,
            filled == K and stores >= 2, broad >= K, filled, stores,
            K - available, available - filled)


def summarize(split, rows):
    if not rows:
        raise ValueError("No full shopper days")
    print(split, len(rows), "shoppers", sum(map(len, rows.values())), "shopper-days")
    values = np.array([np.mean(days, axis=0) for days in rows.values()])
    draws = np.random.default_rng(20261227).integers(len(values), size=(2000, len(values)))
    for index, (name, column) in enumerate(zip(LABELS, values.T)):
        unit = "%" if index < 5 else ""
        estimates = column * 100 if unit else column
        low, high = np.percentile(estimates[draws].mean(axis=1), [2.5, 97.5])
        print(f"{name}: {estimates.mean():.3f}{unit} (95% CI {low:.3f}, {high:.3f})")


def main():
    # Scope the alternate metrics to this standalone replay only.
    with patch.object(replay, "depth", measure), patch.object(replay, "report", summarize):
        replay.main()


if __name__ == "__main__":
    main()
