"""Post-ranking controls: cold-start boost, bandit exploration, and MMR diversity re-ranking."""
from __future__ import annotations

import numpy as np

from src.candidates import CandidateRecord, HybridCandidateIndex
from src.dsa import mmr_rerank
from src.models import ExplorationStrategy
from src.store import EventStore


def apply_exploration_and_cold_start(
    scored_items: list[tuple[CandidateRecord, float, float, np.ndarray]],
    store: EventStore,
    exploration_strategy: ExplorationStrategy,
    exploration_rate: float,
    cold_start_boost: float,
    is_cold_user: bool,
    rng: np.random.Generator,
) -> list[tuple[CandidateRecord, float, float, float, float, float, bool, np.ndarray]]:
    """Adjust base scores with exploration bonuses and cold-start item boosts.

    Returns list of tuples:
      (rec, final_score, ml_score, heuristic_score, explore_bonus, cold_bonus, is_explore_flag, features)
    """
    adjusted = []
    # Cold users benefit from slightly wider discovery
    eff_explore_rate = min(1.0, exploration_rate + (0.12 if is_cold_user else 0.0))

    for rec, ml_score, heur_score, feat in scored_items:
        pid = rec.product_id
        is_cold_item = store.is_cold_item(pid)

        explore_bonus = 0.0
        is_explore = False
        if exploration_strategy == "epsilon_greedy":
            if eff_explore_rate > 0 and rng.random() < eff_explore_rate * 0.45:
                # Boost under-exposed items when epsilon triggers
                pulls = store.bandit.item_stats(pid)["pulls"]
                explore_bonus = 0.18 + 0.15 / (1.0 + 0.1 * pulls)
                is_explore = True
        elif exploration_strategy == "ucb1":
            raw_ucb = store.bandit.ucb1_bonus(pid, c=0.35)
            explore_bonus = eff_explore_rate * raw_ucb
            is_explore = explore_bonus >= 0.06
        elif exploration_strategy == "thompson":
            raw_ts = store.bandit.thompson_bonus(pid, rng)
            explore_bonus = eff_explore_rate * min(0.6, raw_ts * 1.15)
            is_explore = explore_bonus >= 0.055

        cold_bonus = 0.0
        if is_cold_item and cold_start_boost > 0:
            content_sim = rec.scores.get("content", 0.0)
            cold_bonus = cold_start_boost * (0.48 + 0.30 * content_sim)
            if cold_bonus >= 0.12 and "cold_explore" in rec.channels:
                is_explore = True

        final_score = ml_score + explore_bonus + cold_bonus
        adjusted.append((rec, final_score, ml_score, heur_score, explore_bonus, cold_bonus, is_explore, feat))

    adjusted.sort(key=lambda x: -x[1])
    return adjusted


def rerank_with_diversity(
    adjusted_items: list[tuple[CandidateRecord, float, float, float, float, float, bool, np.ndarray]],
    index: HybridCandidateIndex,
    store: EventStore,
    top_k: int,
    mmr_lambda: float,
    max_per_brand: int,
    max_per_category: int,
    is_cold_user: bool,
) -> list[tuple[CandidateRecord, float, float, float, float, float, bool, np.ndarray]]:
    """Run MMR greedy diversity selection with per-brand and per-category caps."""
    if not adjusted_items:
        return []

    lookup = {item[0].product_id: item for item in adjusted_items}
    pairs = [(item[0].product_id, item[1]) for item in adjusted_items]

    # Slightly increase diversity for cold users so we quickly probe preferences across categories
    eff_lambda = max(0.35, mmr_lambda - 0.12) if is_cold_user else mmr_lambda
    eff_max_cat = max(1, min(max_per_category, 2)) if (is_cold_user and top_k >= 6) else max_per_category

    selected = mmr_rerank(
        items=pairs,
        similarity_fn=index.content_similarity,
        top_k=top_k,
        mmr_lambda=eff_lambda,
        category_fn=lambda pid: store.products[pid].category,
        brand_fn=lambda pid: store.products[pid].brand,
        max_per_category=eff_max_cat,
        max_per_brand=max_per_brand,
    )
    return [lookup[pid] for pid, _ in selected if pid in lookup]


def compute_intra_list_diversity(item_ids: list[str], index: HybridCandidateIndex) -> float:
    """Average pairwise content dissimilarity (1 - cosine_sim) across recommended list."""
    n = len(item_ids)
    if n < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1.0 - index.content_similarity(item_ids[i], item_ids[j])
            pairs += 1
    return round(total / max(pairs, 1), 4)
