"""Diagnose position bias in simulated click labels on fresh slates.

Use audit_history_value.py's PR #1 setup, then run python audit_position_bias.py.
Recorded order is a diagnostic that sees the exposure positions used to generate
clicks. It is not a deployable ranker or a forecast of lift from reordering.
Intervals resample shoppers, conditional on these seeds and the fitted models.
"""
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from audit_history_value import recall
from audit_sessions_v2 import checked, scores, sessions
from generate_interactions import read_data
from recommend import PromotionRecommender
from retail_v2 import Ranker
from train_history_recommender import load_data


def summarize(records):
    # Each shopper gets one vote across all their eligible visits.
    means = np.array([np.mean(visits, axis=0) for visits in records.values()])
    v1, v2, displayed, random = means.T
    print(len(means), 'shoppers', sum(map(len, records.values())), 'clicked visits')
    print('Recall@5 V1 V2 displayed random', means.mean(0).round(5))
    rng = np.random.default_rng(20261222)
    idx = rng.integers(len(means), size=(4000, len(means)))
    for label, gap in [('displayed - random', displayed - random),
                       ('V2 - V1', v2 - v1), ('V2 - random', v2 - random)]:
        ci = np.percentile(gap[idx].mean(1), [2.5, 97.5])
        print(label, 'pp [estimate, paired 95% CI]', (100 * np.r_[gap.mean(), ci]).round(2))


def main():
    torch.set_num_threads(1)
    users, offers = read_data()
    if not offers.is_synthetic.all():
        raise ValueError('Expected synthetic offers')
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
        visits = 0
        for seed in (211, 307, 419):
            rows = sessions(users, offers, history, start, stop, seed)
            groups = checked(rows, dates, history, created, start, stop)
            for uid, slate in groups.items():
                if len(slate) <= 5:
                    continue
                visits += 1
                targets = {p for p, (_, clicked) in slate.items() if clicked}
                if not targets:
                    continue
                # checked inserts impressions in position order. Hide that
                # order from both rankers, including when scores tie.
                ids = sorted(slate)
                when = min(t for t, _ in slate.values())
                orders = scores(v1, v2, past.get(uid, empty), uid, ids, when)
                records[uid].append([recall(order, ids, targets)
                                     for order in (*orders, list(slate))] + [5 / len(ids)])
        print(split, visits, 'visits with >5 offers')
        summarize(records)


if __name__ == '__main__':
    main()
