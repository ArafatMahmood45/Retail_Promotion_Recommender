"""Offline campaign duration sensitivity. Run python audit_campaign_duration.py.

Hold all synthetic launches, stores, categories and shopper profiles fixed.
Treat each promotion as one campaign. A new launch replaces the previous
campaign at that store permanently. This is a hypothetical policy, not a
claim about actual retailers. Use preferences only as a coverage diagnostic.
No history filtering: changing expiration also changes possible interactions.
The original launch calendar ends Oct 24, before the test window ends.
"""
from unittest.mock import patch

import numpy as np
import pandas as pd

import audit_catalog_depth as replay

DAYS = (14, 30, 90)


def calendar(offers, days):
    if days < 1 or offers.duplicated(["store_id", "start_date"]).any():
        raise ValueError("Require positive duration and unique store launch dates")
    out = offers.sort_values(["store_id", "start_date"]).copy()
    following = out.groupby("store_id").start_date.shift(-1)
    stop = out.start_date + pd.Timedelta(days=days)
    # Replay includes the end date. The next launch owns its start day.
    out["end_date"] = stop.where(following.isna() | (stop <= following),
                                 following) - pd.Timedelta(days=1)
    return out


def measure(active, seen, products, categories):
    if len(active) != len({p.store_id for p in active}):
        raise ValueError("Concurrent campaigns at one store")
    matches = sum(p.promotion_category in products for p in active)
    return len(active), matches, matches >= 10


def main():
    users, offers = replay.read_data()
    if not offers.is_synthetic.eq(True).all():
        raise ValueError("Synthetic catalog required")
    results = {}
    for duration in DAYS:
        rows = {}
        with patch.object(replay, "read_data", return_value=(users, calendar(offers, duration))), \
             patch.object(replay, "depth", measure), \
             patch.object(replay, "report", side_effect=lambda split, data: rows.update({split: data})):
            replay.main()
        results[duration] = rows

    for split in ("validation", "test"):
        reference = results[DAYS[0]][split]
        ids = sorted(reference)
        draws = np.random.default_rng(29).integers(len(ids), size=(2000, len(ids)))
        print(split, len(ids), "shoppers", sum(map(len, reference.values())), "shopper-days")
        print("days, active stores, mean matches [95% CI], ten matches %, paired gain in matches [95% CI]")
        for duration in DAYS:
            rows = results[duration][split]
            if rows.keys() != reference.keys() or any(len(rows[i]) != len(reference[i]) for i in ids):
                raise ValueError("Unpaired shoppers or dates")
            active, matches, ten = np.array([np.mean(rows[i], axis=0) for i in ids]).T
            if duration == DAYS[0]:
                baseline = matches

            def interval(values):
                # Resample entire shoppers, keeping the launch calendar fixed.
                ci = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
                return np.round([values.mean(), *ci], 3)

            print(duration, round(active.mean(), 2), interval(matches),
                  round(100 * ten.mean(), 3), interval(matches - baseline))


if __name__ == "__main__":
    main()
