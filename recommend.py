
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch

from train_history_recommender import (
    HistoryRecommender,
    ITEM_KEYS,
    MAX_HISTORY,
    WEIGHTS,
    history_arrays,
)

BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE / "model_artifacts"
PREPARED = BASE / "prepared_data"

EVENT_TYPES = {"view", "click", "save", "purchase"}

# Selected using chronological validation data (not the held-out test set).
HISTORY_AFFINITY_WEIGHT = 0.05
HISTORY_HALF_LIFE_DAYS = 90
# Session policy: current-day activity should be more responsive than historical
# behaviour. Each distinct interacted promotion contributes once.
SESSION_MAX_WEIGHT = 0.75
SESSION_CONFIDENCE_OFFSET = 2.0
SESSION_MAX_ITEMS = 8
SESSION_HALF_LIFE_ITEMS = 3.0

# The catalog uses several product category labels for footwear, including
# Running Shoes at sportswear stores. Group them across store categories.
FOOTWEAR_CATEGORIES = frozenset({
    "Boots", "Casual Shoes", "Dress Shoes", "Everyday Footwear", "Sandals",
    "Seasonal Footwear", "Shoe Care", "Sneakers", "Running Shoes",
})


def product_family(store_category, promotion_category):
    if promotion_category in FOOTWEAR_CATEGORIES:
        return "Footwear"
    return f"{store_category}:{promotion_category}"


def build_similarity(promotions):
    """Catalog-only similarity: no synthetic shopper preference profiles."""
    store_category = promotions["store_category"].to_numpy()
    store_id = promotions["store_id"].to_numpy()
    family = np.array([
        product_family(s, p)
        for s, p in zip(store_category, promotions["promotion_category"])
    ])
    return np.maximum.reduce([
        0.55 * (store_category[:, None] == store_category[None, :]),
        0.75 * (store_id[:, None] == store_id[None, :]),
        0.90 * (family[:, None] == family[None, :]),
        np.eye(len(promotions)),
    ])


def history_affinity(events, candidate_ids, lookup, similarity, when,
                     half_life=HISTORY_HALF_LIFE_DAYS):
    """Recency-weighted similarity to distinct previously engaged offers."""
    by_offer = {}
    for promotion_id, event_type, timestamp in events:
        p = int(promotion_id)
        weight = WEIGHTS.get(event_type, 0.0)
        if p not in lookup or not weight:
            continue
        age = max(0.0, (pd.Timestamp(when) - pd.Timestamp(timestamp)).total_seconds() / 86400)
        if half_life:
            weight *= 2 ** (-age / half_life)
        by_offer[p] = max(by_offer.get(p, 0.0), weight)
    return affinity_from_weights(by_offer, candidate_ids, lookup, similarity)


def affinity_from_weights(by_offer, candidate_ids, lookup, similarity):
    if not by_offer:
        return np.zeros(len(candidate_ids), dtype=float)
    candidates = np.array([lookup[int(p)] - 1 for p in candidate_ids], dtype=int)
    history = np.array([lookup[p] - 1 for p in by_offer], dtype=int)
    weights = np.array(list(by_offer.values()), dtype=float)
    if weights.sum() <= 0:
        return np.zeros(len(candidate_ids), dtype=float)
    return (similarity[candidates[:, None], history[None, :]] @ weights) / weights.sum()


def session_affinity(events, candidate_ids, lookup, similarity):
    """Use recent distinct click/save/purchase signals from the selected day."""
    by_offer = {}
    for promotion_id, event_type, _ in events:
        p = int(promotion_id)
        weight = WEIGHTS.get(event_type, 0.0)
        if p not in lookup or not weight:
            continue
        # Preserve strongest intent and move this offer to the newest position.
        by_offer[p] = max(by_offer.pop(p, 0.0), weight)
    recent = list(by_offer.items())[-SESSION_MAX_ITEMS:]
    if not recent:
        return np.zeros(len(candidate_ids), dtype=float), 0.0
    # The most recent distinct item receives full weight; older interests decay.
    weighted = {
        p: w * 2 ** (-(len(recent) - 1 - index) / SESSION_HALF_LIFE_ITEMS)
        for index, (p, w) in enumerate(recent)
    }
    strength = sum(weighted.values())
    blend_weight = SESSION_MAX_WEIGHT * strength / (strength + SESSION_CONFIDENCE_OFFSET)
    return affinity_from_weights(weighted, candidate_ids, lookup, similarity), blend_weight


def event_tuples(frame):
    return list(frame[["promotion_id", "interaction_type", "interaction_timestamp"]]
                .itertuples(index=False, name=None))


class PromotionRecommender:
    def __init__(self):
        metadata = json.loads(
            (PREPARED / "feature_mappings.json").read_text(
                encoding="utf-8"
            )
        )
        self.maps = metadata["categorical_vocabularies"]

        self.users = pd.read_csv(BASE / "users.csv")
        self.stores = pd.read_csv(BASE / "stores.csv")
        self.promotions = pd.read_csv(
            BASE / "promotions_with_categories.csv",
            parse_dates=["start_date", "end_date"],
        )
        self.interactions = pd.read_csv(
            BASE / "interactions.csv",
            parse_dates=["interaction_timestamp"],
        )

        self.promotions = self.promotions.drop(
            columns=["store_category"],
            errors="ignore",
        ).merge(
            self.stores[
                ["store_id", "store_name", "category"]
            ].rename(
                columns={"category": "store_category"}
            ),
            on="store_id",
            validate="many_to_one",
        )

        self.promotions = self.promotions.sort_values(
            "promotion_id"
        ).reset_index(drop=True)

        self.promotions["item_idx"] = np.arange(
            1, len(self.promotions) + 1
        )

        self.lookup = dict(
            zip(
                self.promotions["promotion_id"].astype(int),
                self.promotions["item_idx"].astype(int),
            )
        )

        self.similarity = build_similarity(self.promotions)

        categorical = np.zeros(
            (len(self.promotions) + 1, len(ITEM_KEYS)),
            dtype=np.int64,
        )

        numeric = np.zeros(
            (len(self.promotions) + 1, 1),
            dtype=np.float32,
        )

        mean = metadata["discount_value_mean_train"]
        std = metadata["discount_value_std_train"]

        for record in self.promotions.itertuples(index=False):
            idx = int(record.item_idx)

            for j, key in enumerate(ITEM_KEYS):
                categorical[idx, j] = self.maps[key].get(
                    str(getattr(record, key)), 0
                )

            numeric[idx, 0] = (
                float(record.discount_value) - mean
            ) / std

        checkpoint = torch.load(
            ARTIFACTS / "history_recommender.pt",
            map_location="cpu",
            weights_only=True,
        )

        self.model = HistoryRecommender(
            checkpoint["embedding_sizes"],
            categorical,
            numeric,
        )

        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        self.max_history = checkpoint.get(
            "max_history", MAX_HISTORY
        )

        if self.max_history != MAX_HISTORY:
            raise ValueError(
                "MAX_HISTORY does not match training configuration."
            )

    def valid_user(self, user_id):
        return int(user_id) in set(self.users["user_id"])

    def valid_promotion(self, promotion_id, as_of):
        day = pd.Timestamp(as_of).normalize()

        matching = self.promotions.loc[
            (self.promotions["promotion_id"] == int(promotion_id))
            & (self.promotions["start_date"] <= day)
            & (self.promotions["end_date"] >= day)
        ]

        return not matching.empty

    def recommend(
        self,
        user_id,
        top_k=10,
        as_of=None,
        extra_interactions=None,
    ):
        user_id = int(user_id)

        if not self.valid_user(user_id):
            raise ValueError(f"User {user_id} does not exist.")

        day = (
            pd.Timestamp(as_of).normalize()
            if as_of
            else pd.Timestamp.today().normalize()
        )

        # Original synthetic history: strictly before demo date.
        previous = self.interactions.loc[
            (self.interactions["user_id"] == user_id)
            & (self.interactions["interaction_timestamp"] < day)
        ][
            [
                "promotion_id",
                "interaction_type",
                "interaction_timestamp",
            ]
        ].copy()

        historical = previous.copy()
        extra = previous.iloc[:0].copy()

        # New demo activity: include events recorded on demo date.
        if extra_interactions is not None and len(extra_interactions):
            extra = extra_interactions.copy()

            extra["interaction_timestamp"] = pd.to_datetime(
                extra["interaction_timestamp"]
            )

            cutoff = day + pd.Timedelta(days=1)

            extra = extra.loc[
                (extra["user_id"] == user_id)
                & (extra["interaction_timestamp"] < cutoff)
                & (extra["interaction_timestamp"] >= day)
            ]

            # API events have the same simulated timestamp. SQLite id
            # preserves the actual order in which the shopper acted.
            order = ["interaction_timestamp"]
            if "id" in extra.columns:
                order.append("id")
            extra = extra.sort_values(order, kind="stable")

            extra = extra[
                [
                    "promotion_id",
                    "interaction_type",
                    "interaction_timestamp",
                ]
            ]

            previous = pd.concat(
                [previous, extra],
                ignore_index=True,
            )

        previous = previous.sort_values(
            "interaction_timestamp",
            kind="stable",
        )

        eligible = self.promotions.loc[
            (self.promotions["start_date"] <= day)
            & (self.promotions["end_date"] >= day)
        ].copy()

        purchased = previous.loc[
            previous["interaction_type"] == "purchase",
            "promotion_id",
        ].unique()

        eligible = eligible.loc[
            ~eligible["promotion_id"].isin(purchased)
        ].copy()

        if eligible.empty:
            return eligible

        events = [
            (int(promotion_id), interaction_type)
            for promotion_id, interaction_type in zip(
                previous["promotion_id"],
                previous["interaction_type"],
            )
            if int(promotion_id) in self.lookup
            and interaction_type in EVENT_TYPES
        ]

        hist_ids, hist_weights = history_arrays(
            events, self.lookup
        )

        n = len(eligible)

        candidate_ids = torch.tensor(
            eligible["item_idx"].to_numpy(),
            dtype=torch.long,
        )

        history_ids = torch.tensor(
            np.tile(hist_ids, (n, 1)),
            dtype=torch.long,
        )

        history_weights = torch.tensor(
            np.tile(hist_weights, (n, 1)),
            dtype=torch.float32,
        )

        with torch.no_grad():
            logits = self.model(
                candidate_ids,
                history_ids,
                history_weights,
            )

            neural_scores = torch.sigmoid(logits).cpu().numpy()

        # Keep the trained neural prediction, then adjust the ranking using
        # actual interaction history and the shopper's latest session interest.
        promotion_ids = eligible["promotion_id"].to_numpy()
        affinity = history_affinity(
            event_tuples(historical), promotion_ids, self.lookup,
            self.similarity, day,
        )
        base_scores = (
            (1.0 - HISTORY_AFFINITY_WEIGHT) * neural_scores
            + HISTORY_AFFINITY_WEIGHT * affinity
        )
        current_affinity, session_weight = session_affinity(
            event_tuples(extra), promotion_ids, self.lookup, self.similarity,
        )
        eligible["recommendation_score"] = (
            (1.0 - session_weight) * base_scores
            + session_weight * current_affinity
        )

        eligible = eligible.sort_values(
            ["recommendation_score", "promotion_id"],
            ascending=[False, True],
        )

        return eligible[
            [
                "promotion_id",
                "store_name",
                "promotion_category",
                "promotion_type",
                "discount_unit",
                "discount_value",
                "start_date",
                "end_date",
                "recommendation_score",
            ]
        ].head(top_k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=int, default=1)
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--top", type=int, default=10)

    args = parser.parse_args()

    recommender = PromotionRecommender()

    results = recommender.recommend(
        user_id=args.user,
        top_k=args.top,
        as_of=args.date,
    )

    if results.empty:
        print("No active promotions found for the selected date.")
    else:
        print(results.to_string(index=False))
