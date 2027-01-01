"""Run python audit_seasonal_supply.py. Offline sensitivity, no live offers.

Replay the same synthetic store category mix and fixed shopper preferences
in two hypothetical years. Every store draws a potential summer and winter
campaign lasting 60 or 90 days. A winter offer spans Black Friday through
New Year, so holidays do not automatically create four different deals.
Participation is nested across scenarios. No off-season demand, visits,
history exclusions or model evaluation. Seed intervals describe simulation
variability conditional on this catalog, not uncertainty about real stores.
"""
from datetime import date, timedelta

import numpy as np

from generate_interactions import parse_categories, read_data

RATES = (0.5, 0.7, 0.9)
SEEDS = 100


def calendar(year, stores, rng):
    november = date(year, 11, 1)
    thanksgiving = november + timedelta(days=(3 - november.weekday()) % 7 + 21)
    for start in (date(year, 6, 15), thanksgiving + timedelta(days=1)):
        for store, pool in stores.items():
            duration = int(rng.choice([60, 90]))
            yield (store, start, start + timedelta(days=duration),
                   rng.choice(pool), rng.random())


def snapshot(rows, day, rate):
    active = {}
    for store, start, stop, category, draw in rows:
        if start <= day < stop and draw < rate:
            if store in active:
                raise ValueError("Overlapping campaigns at one store")
            active[store] = (start, category)
    return active


def simulate(year, stores, profiles, seed):
    rows = list(calendar(year, stores, np.random.default_rng([year, seed])))
    summer, friday = sorted({row[1] for row in rows})
    results = []
    for rate in RATES:
        winter = snapshot(rows, friday, rate)
        for day in (date(year, 12, 25), date(year, 12, 26), date(year + 1, 1, 1)):
            if snapshot(rows, day, rate) != winter:
                raise ValueError("Unexpected holiday turnover")
        # Equal weight per campaign wave, not per holiday.
        waves = []
        for active in (snapshot(rows, summer, rate), winter):
            hits = np.array([sum(category in prefs for _, category in active.values())
                             for prefs in profiles])
            waves.append([len(active), 100 * np.mean(hits >= 5), 100 * np.mean(hits >= 10)])
        results.append(np.mean(waves, axis=0))
    return results


def main():
    users, offers = read_data()
    if not offers.is_synthetic.eq(True).all():
        raise ValueError("Synthetic catalog required")
    stores = offers.groupby("store_id").promotion_category.apply(list).to_dict()
    profiles = [parse_categories(x) for x in users.preferred_product_categories]
    print(len(stores), "stores,", len(profiles), "fixed profiles")
    for year in (2027, 2028):
        values = np.array([simulate(year, stores, profiles, seed) for seed in range(SEEDS)])
        print(year, "active stores, % with 5+, % with 10+ preferred deals")
        for rate, runs in zip(RATES, values.transpose(1, 0, 2)):
            print(rate, "mean", runs.mean(axis=0).round(2),
                  "seed p5/p95", np.percentile(runs, [5, 95], axis=0).round(2))


if __name__ == "__main__":
    main()
