"""Independent pairwise retail ranker. Run python retail_v2.py to benchmark.
Requires numpy, pandas, scikit-learn and the existing CPU torch environment.
Use Ranker.fit(train) then Ranker.recommend(user_id, timestamp, prior_events).
All history inputs must use load_data() format. Scores are relative utilities.
"""
from collections import Counter, defaultdict
from random import Random

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


class Ranker:
    def __init__(self, catalog):
        self.catalog = {r.promotion_id: r for r in catalog.itertuples()}
        self.keys = {i: (r.store_id, r.store_category, r.promotion_category,
                         r.promotion_type) for i, r in self.catalog.items()}
        self.base = Counter(k for keys in self.keys.values() for k in enumerate(keys))
        self.days = {}

    def active(self, when):
        day = when.normalize()
        if day not in self.days:
            self.days[day] = [i for i, r in self.catalog.items()
                              if r.start_date <= day <= r.end_date]
        return self.days[day]

    def features(self, i, profile):
        counts, positive = profile
        r = self.catalog[i]
        x = [float(r.discount_unit == 'percent') * r.discount_value / 100]
        for k in enumerate(self.keys[i]):
            prior = self.base[k] / len(self.catalog)
            for c in counts, positive:
                x.append(np.log((c[k] + 10 * prior) / ((c[None] + 10) * prior)))
        return np.array(x)

    def observe(self, profile, row):
        for counter in profile[:1 if row.interaction_type == 'view' else 2]:
            counter.update(enumerate(self.keys[row.promotion_id]))
            counter[None] += 1

    def fit(self, train, penalty=1.0):
        rng = Random(42)
        profiles = defaultdict(lambda: (Counter(), Counter()))
        seen = defaultdict(set)
        differences = []
        for r in train.sort_values(['interaction_timestamp', 'interaction_id']).itertuples():
            u, i = r.user_id, r.promotion_id
            if r.interaction_type != 'view' and i not in seen[u]:
                pool = [j for j in self.active(r.interaction_timestamp)
                        if j != i and j not in seen[u]]
                x = self.features(i, profiles[u])
                # Alternatives are unobserved, not confirmed dislikes.
                for j in rng.sample(pool, min(4, len(pool))):
                    differences.append(x - self.features(j, profiles[u]))
            self.observe(profiles[u], r)
            seen[u].add(i)
        d = np.array(differences)
        model = LogisticRegression(C=penalty, fit_intercept=False)
        model.fit(np.vstack([d, -d]), np.repeat([1, 0], len(d)))
        self.weights = model.coef_[0]
        return self

    def recommend(self, user, when, history, limit=10):
        profile = Counter(), Counter()
        seen = set()
        prior = history[(history.user_id == user) & (history.interaction_timestamp < when)]
        for r in prior.itertuples():
            self.observe(profile, r)
            seen.add(r.promotion_id)
        scores = {i: float(self.features(i, profile) @ self.weights)
                  for i in self.active(when) if i not in seen}
        return sorted(scores, key=scores.get, reverse=True)[:limit]


def compare():
    import torch
    from evaluate_adaptive_ranking import cases, load_data, PromotionRecommender
    from recommend import HISTORY_HALF_LIFE_DAYS as days, HISTORY_AFFINITY_WEIGHT as alpha

    torch.set_num_threads(1)
    (train, valid, test), catalog, *_ = load_data()
    v2 = Ranker(catalog).fit(train)
    old = PromotionRecommender()
    for history, split in [(train, valid), (pd.concat([train, valid]), test)]:
        grouped = split[split.interaction_type.isin(['click', 'save', 'purchase'])]
        references = iter(cases(old, history, split, catalog))
        results = []
        for u, group in grouped.groupby('user_id'):
            when = group.interaction_timestamp.min()
            ranked = v2.recommend(u, when, history, len(catalog))
            targets = set(group.promotion_id).intersection(ranked)
            if not targets:
                continue
            ids, labels, neural, affinities = next(references)
            assert set(ids) == set(ranked) and targets == labels
            scores = (1 - alpha) * neural + alpha * affinities[days]
            previous = ids[np.argsort(-scores, kind='stable')]
            results.append([[len(set(order[:k]) & labels) / len(labels)
                             for k in (5, 10)] for order in (previous, ranked)])
        assert next(references, None) is None
        values = np.array(results)
        print('validation' if split is valid else 'test', len(values),
              'rows V1 adaptive, V2. Columns recall@5, recall@10')
        print(values.mean(axis=0))
        delta = values[:, 1] - values[:, 0]
        indices = np.random.default_rng(42).integers(len(delta), size=(3000, len(delta)))
        print('paired shopper bootstrap 95% intervals for V2 minus V1')
        print(np.quantile(delta[indices].mean(axis=1), [.025, .975], axis=0))


if __name__ == '__main__':
    compare()
