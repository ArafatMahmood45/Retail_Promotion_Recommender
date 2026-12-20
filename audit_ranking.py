"""Audit evaluate_adaptive_ranking.py eligibility and uniform random recall.

Run python audit_ranking.py from the checkout. Uses only the standard library.
Dates in the prepared files are ISO formatted. Each shopper gets one ranking
at their first positive event, with positives from the entire split as labels.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def audit(history, events, catalog):
    seen = defaultdict(set)
    for row in history:
        seen[row["user_id"]].add(row["promotion_id"])
    users = set()
    positives = defaultdict(list)
    for row in events:
        user = row["user_id"]
        users.add(user)
        if row["interaction_type"] in {"click", "save", "purchase"}:
            positives[user].append(row)

    offers = list(catalog)
    sizes = []
    for user, group in positives.items():
        day = min(row["interaction_timestamp"] for row in group)[:10]
        candidates = {
            row["promotion_id"] for row in offers
            if row["start_date"] <= day <= row["end_date"]
        } - seen[user]
        if any(row["promotion_id"] in candidates for row in group):
            sizes.append(len(candidates))

    report = {
        "users": len(users),
        "without_positive": len(users) - len(positives),
        "without_eligible_positive": len(positives) - len(sizes),
        "evaluated": len(sizes),
    }
    # Each eligible positive has the same inclusion probability under
    # uniform sampling without replacement. Average recall across users.
    for k in (5, 10):
        report[f"random_recall@{k}"] = (
            round(mean(min(k, n) / n for n in sizes), 6) if sizes else None
        )
    return report


if __name__ == "__main__":
    history = list(rows("prepared_data/train.csv"))
    for split in ("validation", "test"):
        events = list(rows(f"prepared_data/{split}.csv"))
        print(split, json.dumps(audit(history, events, rows("promotions_with_categories.csv"))))
        history.extend(events)
