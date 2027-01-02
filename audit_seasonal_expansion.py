"""Run python audit_seasonal_expansion.py from the repository root.

Paired seasonal supply sensitivity at 90% participation. Preserve the original
calendar exactly and sample extra synthetic retailers with replacement.
Each extra retailer independently draws offers from its donor's category mix.
A preferred store category is a loose browsing proxy only. Never use these
hidden preferences as model inputs or treat extra matches as positive labels.
Intervals describe seed variation conditional on the same shoppers and catalog.
"""
import numpy as np

from audit_seasonal_supply import SEEDS, calendar, snapshot
from generate_interactions import parse_categories, read_data


def trial(year, seed, pools, departments, exact, related):
    original = list(calendar(year, pools, np.random.default_rng([year, seed])))
    rng = np.random.default_rng([year, seed, 1])
    n = len(pools)
    donors = dict(enumerate(rng.choice(list(pools), 2 * n)))
    extra = list(calendar(year, {i: pools[d] for i, d in donors.items()}, rng))
    waves = []
    for day in sorted({row[1] for row in original}):
        base = snapshot(original, day, 0.9)
        added = snapshot(extra, day, 0.9)
        # Separate namespaces keep repeated donor stores distinct.
        choices = [(store, cat) for store, (_, cat) in base.items()]
        choices.extend((donors[i], cat) for i, (_, cat) in added.items())
        if not choices:
            waves.append(np.zeros((2, 2)))
            continue
        narrow = np.stack([exact[c] for _, c in choices], axis=1)
        broad = narrow | np.stack([related[departments[s]] for s, _ in choices], axis=1)
        waves.append([[100 * (m[:, :limit].sum(axis=1) >= 10).mean()
                       for m in (narrow, broad)]
                      for limit in (len(base), len(choices))])
    return np.mean(waves, axis=0)


def main():
    users, offers = read_data()
    if not offers.is_synthetic.eq(True).all():
        raise ValueError("Synthetic offers required")
    grouped = offers.groupby("store_id")
    if not grouped.store_category.nunique().eq(1).all():
        raise ValueError("Expected one category per store")
    pools = grouped.promotion_category.apply(list).to_dict()
    departments = grouped.store_category.first().to_dict()
    profiles = users.preferred_product_categories.map(parse_categories)
    exact = {c: np.array([c in p for p in profiles])
             for c in offers.promotion_category.unique()}
    related = {c: (users.primary_store_category.eq(c) |
                   users.secondary_store_category.eq(c)).to_numpy()
               for c in set(departments.values())}
    for year in (2027, 2028):
        runs = np.array([trial(year, i, pools, departments, exact, related)
                         for i in range(SEEDS)])
        if (np.diff(runs, axis=1) < 0).any() or (np.diff(runs, axis=2) < 0).any():
            raise AssertionError("Nested scenarios lost coverage")
        print(year, "10+ coverage %, exact and broad")
        for label, values in [(len(pools), runs[:, 0]), (3 * len(pools), runs[:, 1]),
                              ("paired gain pp", runs[:, 1] - runs[:, 0])]:
            print(label, "mean", values.mean(axis=0).round(2),
                  "seed p5/p95", np.percentile(values, [5, 95], axis=0).round(2))


if __name__ == "__main__":
    main()
