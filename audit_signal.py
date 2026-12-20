"""Run python audit_signal.py to measure preference signal in synthetic logs.

Within each shopper, compare each click/save/purchase to each view on
previously unseen offers. Freeze history at the split boundary. Count ties
as half a win and average AUC equally across shoppers with both outcomes.
Shuffled profiles control for shared catalog preferences. The generator's
private affinity score is a diagnostic only. Never serve it as a feature.
"""
from collections import Counter, defaultdict
from random import Random
from statistics import mean

from audit_ranking import rows
import json


def affinity(pref, offer):
    category = offer["store_category"]
    return (8 * (category == pref["primary_store_category"])
            + 4 * (category == pref["secondary_store_category"]
                   and category != pref["primary_store_category"])
            + 8 * (int(offer["store_id"]) in pref["preferred_store_ids"])
            + 5 * (offer["promotion_category"] in pref["preferred_product_categories"])
            + 3 * (offer["promotion_type"] == pref["preferred_promotion_type"]))


def auc(pairs, score):
    return mean((a > b) + .5 * (a == b)
                for x, y in pairs for a, b in [(score(x), score(y))])


def evaluate(history, events, prefs):
    seen = defaultdict(set)
    counts = defaultdict(Counter)
    for row in history:
        u = row["user_id"]
        seen[u].add(row["promotion_id"])
        counts[u][row["store_category"]] += 1
    outcomes = defaultdict(lambda: ([], []))
    for row in events:
        u = row["user_id"]
        if row["promotion_id"] not in seen[u]:
            outcomes[u][row["interaction_type"] == "view"].append(row)

    rng = Random(42)
    users = sorted(counts)
    results = []
    for u, (positive, negative) in outcomes.items():
        if not positive or not negative or u not in counts:
            continue
        pairs = [(p, n) for p in positive for n in negative]

        def historical(profile):
            return auc(pairs, lambda r: counts[profile][r["store_category"]])

        others = [user for user in users if user != u]
        results.append((historical(u), mean(map(historical, rng.choices(others, k=50))),
                        auc(pairs, lambda r: affinity(prefs[u], r))))
    if not results:
        raise ValueError("No comparable shoppers")
    gaps = [a - b for a, b, _ in results]
    boot = sorted(mean(rng.choices(gaps, k=len(gaps))) for _ in range(1000))
    print("shoppers", len(results), "own / unrelated / simulator AUC",
          [round(mean(x), 4) for x in zip(*results)],
          "paired gap 95% shopper bootstrap", round(boot[25], 4), round(boot[974], 4))


def main():
    prefs = {r["user_id"]: r for r in rows("synthetic_user_preferences.csv")}
    for pref in prefs.values():
        for field in ("preferred_store_ids", "preferred_product_categories"):
            pref[field] = json.loads(pref[field])
    history = []
    for split in ("train", "validation", "test"):
        events = list(rows(f"prepared_data/{split}.csv"))
        times = [r["interaction_timestamp"] for r in events]
        if history and min(times) <= max(r["interaction_timestamp"] for r in history):
            raise ValueError("Overlapping time windows")
        if any(not max(r["created_at"], r["start_date"]) <= r["interaction_timestamp"][:10]
               <= r["end_date"] for r in events):
            raise ValueError("Ineligible interaction")
        print(split, len(events), min(times), max(times))
        if history:
            evaluate(history, events, prefs)
        history.extend(events)
    raw = list(rows("interactions.csv"))
    index = {r["interaction_id"]: r for r in history}
    if (len(raw) != len(index) or len(history) != len(index)
            or len({r["interaction_id"] for r in raw}) != len(raw)
            or any(not r.items() <= index[r["interaction_id"]].items() for r in raw)):
        raise ValueError("Prepared splits differ from raw events")
    print(Counter(r["interaction_type"] for r in history))


if __name__ == "__main__":
    main()
