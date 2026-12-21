"""Measure personalization on fixed synthetic impressions.

Run from main with the CPU model environment and scikit-learn:
    git fetch origin pull/1/head
    audit_dir=$(mktemp -d)
    git show FETCH_HEAD:retail_v2.py > "$audit_dir/retail_v2.py"
    PYTHONPATH="$audit_dir" python audit_history_value.py

Uses PR #1 (tested at b1d2b05). No files are written by this audit.
For every clicked visit, mask history at scoring time only. Exposure,
eligibility (including seen-item filtering), click labels, model weights
and tie order stay fixed. This isolates the effect of history on ranking.
It does not simulate acquisition of new shoppers. Average visits within
shopper before resampling to avoid treating repeated users as independent.
At 98ff4fa, 498 shoppers per window. V2 history lift in percentage
points was +0.50 (95% CI -2.24 to 3.34) on validation and +4.33
(1.46 to 7.26) on test. V2 vs V1 intervals included zero in both.
These estimates weight each eligible shopper equally across seeds.
Intervals are conditional on the three seeds and the synthetic click model.
"""
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from audit_sessions_v2 import SEEDS, checked, scores, sessions
from generate_interactions import read_data
from recommend import PromotionRecommender
from retail_v2 import Ranker
from train_history_recommender import load_data


def recall(order, ids, targets):
    if len(order) != len(ids) or set(order) != set(ids):
        raise ValueError("Candidate mismatch")
    return len(targets.intersection(order[:5])) / len(targets)


def summarize(records):
    values = np.array([np.mean(visits, axis=0) for visits in records.values()])
    own1, own2, blind1, blind2, random = values.T
    print("shoppers", len(values), "eligible visits", sum(map(len, records.values())))
    print("Recall@5 V1 V2 masked-V1 masked-V2 random", values.mean(0).round(5))
    rng = np.random.default_rng(20261221)
    samples = rng.integers(len(values), size=(4000, len(values)))
    for name, gap in [('V1 history', own1-blind1), ('V2 history', own2-blind2),
                      ('V2 vs V1', own2-own1)]:
        interval = np.percentile(gap[samples].mean(1), [2.5, 97.5])
        print(name, "difference and paired 95% CI (pp)",
              np.round(100 * np.r_[gap.mean(), interval], 2))


def main():
    torch.set_num_threads(1)
    users, offers = read_data()
    if not offers.is_synthetic.all():
        raise ValueError("Synthetic catalog required")
    dates = {r.promotion_id: (r.start_date, r.end_date) for r in offers.itertuples()}
    created = dict(zip(users.user_id, users.created_at))
    (train, valid, test), catalog, *_ = load_data()
    v1, v2 = PromotionRecommender(), Ranker(catalog).fit(train)
    for split, history, window in [('validation', train, valid),
                                   ('test', pd.concat([train, valid]), test)]:
        start = window.interaction_timestamp.min().normalize() + pd.Timedelta(days=1)
        stop = window.interaction_timestamp.max().normalize()
        if history.interaction_timestamp.max() >= start:
            raise ValueError("History overlaps evaluation")
        records = defaultdict(list)
        empty = history.iloc[:0]
        past = dict(tuple(history.groupby('user_id')))
        for seed in SEEDS:
            rows = sessions(users, offers, history, start, stop, seed)
            groups = checked(rows, dates, history, created, start, stop)
            for uid, slate in groups.items():
                targets = {p for p, (_, clicked) in slate.items() if clicked}
                if not targets or len(slate) <= 5:
                    continue
                when = min(t for t, _ in slate.values())
                ids = sorted(slate)
                own = scores(v1, v2, past.get(uid, empty), uid, ids, when)
                masked = scores(v1, v2, empty, uid, ids, when)
                records[uid].append([recall(order, ids, targets)
                                     for order in (*own, *masked)] + [5 / len(ids)])
        print(split)
        summarize(records)


if __name__ == '__main__':
    main()
