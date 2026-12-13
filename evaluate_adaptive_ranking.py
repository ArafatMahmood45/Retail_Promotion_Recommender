"""Reproduce the original and improved offline Top-K ranking results.

The validation split chooses the historical-affinity configuration.
The test split is used only for the final comparison. This does not measure
the separate current-session update policy; that requires session replay.
"""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from recommend import (
    PromotionRecommender, history_affinity,
    HISTORY_HALF_LIFE_DAYS, HISTORY_AFFINITY_WEIGHT,
)
from train_history_recommender import history_arrays, load_data


def cases(recommender, history, evaluation, promos):
    past = defaultdict(list)
    seen = defaultdict(set)
    for row in history.sort_values(["interaction_timestamp", "interaction_id"]).itertuples(index=False):
        p, u = int(row.promotion_id), int(row.user_id)
        past[u].append((p, row.interaction_type, row.interaction_timestamp))
        seen[u].add(p)

    positives = evaluation[evaluation.interaction_type.isin(["click", "save", "purchase"])]
    for u, group in positives.groupby("user_id"):
        when = group.interaction_timestamp.min()
        day = when.normalize()
        candidates = promos.loc[
            (promos.start_date <= day) & (promos.end_date >= day)
            & ~promos.promotion_id.isin(seen[u]), "promotion_id"
        ].to_numpy()
        relevant = set(group.promotion_id) & set(candidates)
        if not relevant:
            continue
        h, w = history_arrays([(p, t) for p, t, _ in past[u]], recommender.lookup)
        n = len(candidates)
        with torch.no_grad():
            neural = torch.sigmoid(recommender.model(
                torch.tensor([recommender.lookup[p] for p in candidates]),
                torch.tensor(np.tile(h, (n, 1))),
                torch.tensor(np.tile(w, (n, 1))),
            )).numpy()
        affinities = {
            hl: history_affinity(
                past[u], candidates, recommender.lookup, recommender.similarity,
                when, half_life=hl
            )
            for hl in (0, 14, 30, 60, 90)
        }
        yield candidates, relevant, neural, affinities


def metrics(cases_, half_life, alpha):
    values = {5: [], 10: []}
    for candidates, relevant, neural, affinities in cases_:
        scores = (1 - alpha) * neural + alpha * affinities[half_life]
        ranked = candidates[np.argsort(-scores, kind="stable")]
        for k in values:
            hits = len(set(ranked[:k]) & relevant)
            values[k].append((hits / k, hits / len(relevant), float(hits > 0)))
    result = {}
    for k, rows in values.items():
        result[f"users_evaluated@{k}"] = len(rows)
        for name, value in zip(("precision", "recall", "hit_rate"), np.mean(rows, axis=0)):
            result[f"{name}@{k}"] = float(value)
    return result


def main():
    torch.set_num_threads(1)
    r = PromotionRecommender()
    (train, valid, test), promos, *_ = load_data()
    validation = list(cases(r, train, valid, promos))
    options = []
    for hl in (0, 14, 30, 60, 90):
        for alpha in (0, .02, .05, .1, .15, .2, .3, .4, .6, .8, 1):
            options.append((hl, alpha, metrics(validation, hl, alpha)))
    selected = max(options, key=lambda x: (x[2]["recall@10"], x[2]["hit_rate@10"]))
    print("Validation-selected half-life and affinity weight:", selected[:2])
    print("Application half-life and affinity weight:", HISTORY_HALF_LIFE_DAYS, HISTORY_AFFINITY_WEIGHT)

    # The current deployment constants were frozen before this test comparison.
    final_cases = list(cases(r, pd.concat([train, valid], ignore_index=True), test, promos))
    original = metrics(final_cases, 0, 0)
    adaptive = metrics(final_cases, HISTORY_HALF_LIFE_DAYS, HISTORY_AFFINITY_WEIGHT)
    print("Held-out users:", original["users_evaluated@10"])
    print(f"{'Metric':<18}{'Original':>12}{'Adaptive':>12}")
    for k in (5, 10):
        for metric in ("precision", "recall", "hit_rate"):
            name = f"{metric}@{k}"
            print(f"{name:<18}{original[name]:>12.2%}{adaptive[name]:>12.2%}")
    result = {
        "evaluation": "chronological held-out test; active unseen promotions; no session events",
        "history_affinity_weight": HISTORY_AFFINITY_WEIGHT,
        "history_half_life_days": HISTORY_HALF_LIFE_DAYS,
        "original": {k: round(v, 4) for k, v in original.items()},
        "adaptive": {k: round(v, 4) for k, v in adaptive.items()},
    }
    path = Path(__file__).resolve().parent / "model_artifacts" / "test_metrics_adaptive.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved new evaluation results without overwriting the original metrics:", path)


if __name__ == "__main__":
    main()
