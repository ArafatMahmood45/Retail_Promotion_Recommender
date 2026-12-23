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
from generate_interactions import choose_event, read_data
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


def equal_exposure(slate, user, catalog, seed):
    """Replay the same random draws with a constant view probability.

    Hold expected views per slate fixed. Reproduce every original click
    first so a simulator change cannot silently invalidate the pairing.
    """
    rates = [1 / pos ** .35 for pos in range(1, len(slate) + 1)]
    flat_rate = np.mean(rates)
    targets = set()
    for pos, (pid, (when, clicked)) in enumerate(slate.items(), 1):
        rng = np.random.default_rng([seed, user.user_id, when.toordinal(), pos])
        draw = rng.random()
        responds = choose_event(user, catalog[pid], rng) != 'view'
        if (responds and draw < rates[pos - 1]) != clicked:
            raise ValueError('Replay diverged from original click labels')
        if responds and draw < flat_rate:
            targets.add(pid)
    return targets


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
        flat = defaultdict(list)
        shared = defaultdict(list)
        visits = 0
        for seed in (211, 307, 419):
            rows = sessions(users, offers, history, start, stop, seed)
            groups = checked(rows, dates, history, created, start, stop)
            for uid, slate in groups.items():
                if len(slate) <= 5:
                    continue
                visits += 1
                targets = {p for p, (_, clicked) in slate.items() if clicked}
                neutral = equal_exposure(slate, profiles[uid], promotions, seed)
                if not targets and not neutral:
                    continue
                # checked inserts impressions in position order. Hide that
                # order from both rankers, including when scores tie.
                ids = sorted(slate)
                when = min(t for t, _ in slate.values())
                orders = scores(v1, v2, past.get(uid, empty), uid, ids, when)
                for hits, output in [(targets, records), (neutral, flat)]:
                    if hits:
                        output[uid].append([recall(order, ids, hits)
                                            for order in (*orders, list(slate))] + [5 / len(ids)])
                if targets and neutral:
                    a, b = records[uid][-1], flat[uid][-1]
                    shared[uid].append((b[1] - b[0]) - (a[1] - a[0]))
        print(split, visits, 'visits with >5 offers')
        for label, output in [('original', records), ('equal exposure', flat)]:
            print(label)
            summarize(output)
        # Isolate changes in the gap from changes in click eligibility.
        changes = np.array([np.mean(v) for v in shared.values()])
        boot = np.random.default_rng(20261223).choice(changes, (4000, len(changes)))
        ci = np.percentile(boot.mean(1), [2.5, 97.5])
        print('Clicked under both:', len(shared), 'shoppers', sum(map(len, shared.values())),
              'visits. Change in V2 - V1 (equal minus original), pp and 95% CI',
              (100 * np.r_[changes.mean(), ci]).round(2))


if __name__ == '__main__':
    main()
