"""Expected clicks captured in five slots per synthetic visit, including zeros.

Run python audit_preference_ceiling.py with the PR #1 setup documented in
audit_history_value.py. The oracle sees the generator's hidden preferences
only after scoring. It maximizes expected clicks under equal exposure by
selecting the five largest marginal probabilities. No labels are changed.
This diagnostic measures simulator headroom, not real-world lift or Recall@5.
"""
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from audit_sessions_v2 import checked, scores, sessions
from generate_interactions import choose_event, read_data
from recommend import PromotionRecommender
from retail_v2 import Ranker
from train_history_recommender import load_data


class ClickProbability:
    """Read the probability mass that creates a linked click in sessions()."""

    @staticmethod
    def choice(events, p):
        if set(events) != {'view', 'click', 'save', 'purchase'} or len(events) != len(p):
            raise ValueError('Unexpected response model')
        if not np.isclose(sum(p), 1) or min(p) < 0:
            raise ValueError('Invalid probabilities')
        return sum(prob for event, prob in zip(events, p) if event != 'view')


def expected(prob, orders):
    if len(prob) < 5:
        raise ValueError('Too few candidates')
    totals = []
    for order in orders:
        if len(order) != len(prob) or set(order) != set(prob):
            raise ValueError('Candidate mismatch')
        totals.append(sum(prob[i] for i in order[:5]))
    random = 5 * np.mean(list(prob.values()))
    oracle = sum(sorted(prob.values(), reverse=True)[:5])
    return [random, *totals, oracle]


def report(records):
    values = np.array([np.mean(rows, axis=0) for rows in records.values()])
    random, first, second, oracle = values.T
    print(len(records), 'shoppers', sum(map(len, records.values())), 'visits')
    print('Expected clicks per 100 visits: random V1 V2 oracle', (100 * values.mean(0)).round(3))
    # Paired shopper bootstrap conditional on fixed seeds and fitted models.
    idx = np.random.default_rng(20261224).integers(len(values), size=(4000, len(values)))
    for label, delta in [('oracle - random', oracle - random),
                         ('V2 - V1', second - first), ('oracle - V2', oracle - second)]:
        ci = np.percentile(delta[idx].mean(1), [2.5, 97.5])
        print(label, 'estimate and 95% CI', (100 * np.r_[delta.mean(), ci]).round(3))


def main():
    torch.set_num_threads(1)
    users, offers = read_data()
    if not offers.is_synthetic.all():
        raise ValueError('Expected synthetic offers')
    profiles = {u.user_id: u for u in users.itertuples()}
    promotions = {p.promotion_id: p for p in offers.itertuples()}
    dates = {o.promotion_id: (o.start_date, o.end_date) for o in offers.itertuples()}
    created = dict(zip(users.user_id, users.created_at))
    (train, valid, test), catalog, *_ = load_data()
    v1, v2 = PromotionRecommender(), Ranker(catalog).fit(train)
    for split, history, window in [('validation', train, valid),
                                   ('test', pd.concat([train, valid]), test)]:
        start = window.interaction_timestamp.min().normalize() + pd.Timedelta(days=1)
        stop = window.interaction_timestamp.max().normalize()
        if history.interaction_timestamp.max() >= start:
            raise ValueError('History overlaps evaluation')
        past = dict(tuple(history.groupby('user_id')))
        empty = history.iloc[:0]
        records = defaultdict(list)
        for seed in (503, 607, 709):
            rows = sessions(users, offers, history, start, stop, seed)
            groups = checked(rows, dates, history, created, start, stop)
            for uid, slate in groups.items():
                if len(slate) <= 5:
                    continue
                ids = sorted(slate)
                when = min(t for t, _ in slate.values())
                orders = scores(v1, v2, past.get(uid, empty), uid, ids, when)
                # Same expected number of views as the position-bias audit.
                exposure = np.mean([1 / i ** .35 for i in range(1, len(ids) + 1)])
                prob = {i: exposure * choose_event(profiles[uid], promotions[i], ClickProbability)
                        for i in ids}
                records[uid].append(expected(prob, orders))
        print(split)
        report(records)


if __name__ == '__main__':
    main()
