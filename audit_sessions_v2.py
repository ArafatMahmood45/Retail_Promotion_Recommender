"""Offline synthetic session audit. No outputs are written to the application.

Run python audit_sessions_v2.py for integrity checks, or add --compare with
retail_v2.py from PR #1 and scikit-learn installed. Both models retain original
training. Each shopper gets one new random slate per window, after the original
history cutoff. Only shared active unseen offers compete. The shuffled control
reassigns preferences across shoppers with identical slates and random draws.
At bd64f05 with PR #1 b1d2b05, unweighted three-seed mean Recall@5:
                       validation V1/V2      test V1/V2
assigned preferences    51.07% / 51.94%      50.31% / 52.70%
shuffled preferences    49.18% / 49.38%      48.60% / 50.15%
Random expectation was 50%. All per-seed paired 95% bootstrap intervals
included zero. Only visits with clicks and >5 offers enter recall. This is
a fixed-slate comparison, not a counterfactual estimate of changing exposure.
This measures transfer under hypothetical behavior, not production lift.
"""
import argparse
from collections import Counter
from random import Random

import numpy as np
import pandas as pd

from generate_interactions import read_data, choose_event

SEEDS = (13, 47, 101)


def sessions(users, offers, history, start, stop, seed, shuffle=False):
    """Draw the visit first. Preserve impressions even when nobody clicks."""
    profiles = list(users.sort_values('user_id').itertuples())
    assigned = profiles.copy()
    if shuffle:
        Random(seed).shuffle(assigned)
    seen = history.groupby('user_id').promotion_id.agg(set).to_dict()
    for user, pref in zip(profiles, assigned):
        uid = user.user_id
        first = max(start, user.created_at)
        if first >= stop:
            continue
        rng = Random(f'{seed}:{uid}:{start}')
        day = first + pd.Timedelta(days=rng.randrange((stop - first).days))
        when = day + pd.Timedelta(hours=rng.randrange(9, 20))
        active = offers[(offers.start_date <= day) & (offers.end_date >= day)
                        & ~offers.promotion_id.isin(seen.get(uid, set()))]
        slate = rng.sample(list(active.itertuples()), min(10, len(active)))
        sid = f'sim-v2-{seed}-{start.date()}-{uid}'
        for position, offer in enumerate(slate, 1):
            # Illustrative position decay. Reuse original response probabilities.
            events = ['impression']
            draw = np.random.default_rng([seed, uid, day.toordinal(), position])
            if draw.random() < 1 / position ** .35:
                events.append('view')
                outcome = choose_event(pref, offer, draw)
                if outcome != 'view':
                    events.append('click')
                if outcome in ('purchase', 'save'):
                    events.append(outcome)
            for step, action in enumerate(events):
                yield (sid, f'{sid}-{position}', uid, offer.promotion_id, position,
                       when + pd.Timedelta(seconds=step * 15 + position), action)


def checked(rows, catalog, history, created, start, stop):
    sessions_by_user = {}
    seen = set(zip(history.user_id, history.promotion_id))
    paths = {}
    for sid, key, uid, pid, pos, time, action in rows:
        day = time.normalize()
        a, b = catalog[pid]
        assert start <= day < stop and a <= day <= b and day >= created[uid]
        assert (uid, pid) not in seen and key == f'{sid}-{pos}'
        slate = sessions_by_user.setdefault(uid, {})
        if action == 'impression':
            assert pid not in slate and pos == len(slate) + 1 <= 10 and key not in paths
            slate[pid] = [time, False]
            paths[key] = (uid, pid, time, action)
        else:
            u, p, prev, kind = paths[key]
            assert (uid, pid) == (u, p) and prev < time
            assert action in {'impression': ['view'], 'view': ['click'],
                              'click': ['save', 'purchase']}.get(kind, [])
            paths[key] = (uid, pid, time, action)
            if action == 'click':
                slate[pid][1] = True
    return sessions_by_user


def scores(v1, v2, history, uid, ids, when):
    import torch
    from recommend import history_affinity, HISTORY_AFFINITY_WEIGHT as alpha
    from train_history_recommender import history_arrays

    past = history[history.user_id == uid].sort_values(['interaction_timestamp', 'interaction_id'])
    events = list(zip(past.promotion_id, past.interaction_type, past.interaction_timestamp))
    h, w = history_arrays([(p, t) for p, t, _ in events], v1.lookup)
    with torch.no_grad():
        neural = torch.sigmoid(v1.model(
            torch.tensor([v1.lookup[p] for p in ids]),
            torch.tensor(np.tile(h, (len(ids), 1))),
            torch.tensor(np.tile(w, (len(ids), 1))))).numpy().reshape(-1)
    old = (1 - alpha) * neural + alpha * history_affinity(
        events, np.array(ids), v1.lookup, v1.similarity, when)
    order = v2.recommend(uid, when, past, len(v2.catalog))
    new = [p for p in order if p in ids]
    assert set(new) == set(ids)
    return [ids[i] for i in np.argsort(-old, kind='stable')], new


def main(compare):
    from train_history_recommender import load_data
    users, offers = read_data()
    assert offers.is_synthetic.all()
    dates = {r.promotion_id: (r.start_date, r.end_date) for r in offers.itertuples()}
    created = dict(zip(users.user_id, users.created_at))
    (train, valid, test), catalog, *_ = load_data()
    if compare:
        import torch
        from recommend import PromotionRecommender
        from retail_v2 import Ranker
        torch.set_num_threads(1)
        v1, v2 = PromotionRecommender(), Ranker(catalog).fit(train)

    for name, history, window in [('validation', train, valid),
                                  ('test', pd.concat([train, valid]), test)]:
        # Exclude split boundary days to keep every visit within the window.
        start = window.interaction_timestamp.min().normalize() + pd.Timedelta(days=1)
        stop = window.interaction_timestamp.max().normalize()
        assert history.interaction_timestamp.max() < start
        for seed in SEEDS:
            args = users, offers, history, start, stop, seed
            normal = list(sessions(*args))
            assert normal == list(sessions(*args))
            controls = list(sessions(*args, shuffle=True))
            assert [r for r in normal if r[-1] == 'impression'] == [
                r for r in controls if r[-1] == 'impression']
            rankings = {}
            for label, rows in [('matched', normal), ('shuffled', controls)]:
                groups = checked(rows, dates, history, created, start, stop)
                counts = Counter(r[-1] for r in rows)
                assert counts['impression'] > counts['view'] > counts['click'] > 0
                print(name, seed, label, len(groups), dict(counts), flush=True)
                if not compare:
                    continue
                recalls = []
                for uid, slate in groups.items():
                    targets = {p for p, (_, hit) in slate.items() if hit}
                    if not targets or len(slate) <= 5:
                        continue
                    if uid not in rankings:
                        when = min(t for t, _ in slate.values())
                        rankings[uid] = scores(v1, v2, history, uid, sorted(slate), when)
                    recalls.append([len(targets.intersection(order[:5])) / len(targets)
                                    for order in rankings[uid]] + [5 / len(slate)])
                values = np.asarray(recalls)
                gaps = values[:, 1] - values[:, 0]
                boot = np.random.default_rng(seed).choice(gaps, (2000, len(gaps)))
                print('eligible', len(values), 'Recall@5 V1 V2 random', values.mean(0),
                      'paired shopper 95% CI', np.quantile(boot.mean(1), [.025, .975]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    main(parser.parse_args().compare)
