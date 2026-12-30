"""Offline temporal evaluation pipeline comparing baselines vs hybrid ML recommender."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from src.candidates import HybridCandidateIndex
from src.config import SURFACE_PROFILES
from src.dsa import CoOccurrenceGraph, mmr_rerank
from src.ranker import MLRanker
from src.reranker import compute_intra_list_diversity
from src.store import EventStore


def _ndcg_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for rank, pid in enumerate(recommended[:k], start=1):
        if pid in relevant:
            dcg += 1.0 / math.log2(rank + 1.0)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, ideal_hits + 1))
    return dcg / idcg


def _mrr(recommended: list[str], relevant: set[str]) -> float:
    for rank, pid in enumerate(recommended, start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_and_train(
    store: EventStore,
    top_k: int = 10,
    max_eval_users: int = 180,
) -> tuple[MLRanker, dict[str, Any]]:
    """Strict 3-way temporal split: Train (65%) | Ranker Label (17.5%) | Held-out Test (17.5%)."""
    events = sorted(store.events, key=lambda e: e.timestamp)
    n_total = len(events)
    if n_total < 100:
        raise ValueError("Not enough events to train and evaluate")

    t1 = int(n_total * 0.65)
    t2 = int(n_total * 0.825)
    train_events = events[:t1]
    val_events = events[t1:t2]
    test_events = events[t2:]

    # Build train-only co-occurrence graph & candidate index (zero leakage)
    train_graph = CoOccurrenceGraph()
    sess_seen: dict[str, list[str]] = {}
    for ev in train_events:
        for prev in sess_seen.get(ev.session_id, []):
            if prev != ev.product_id:
                train_graph.record_pair(prev, ev.product_id, weight=1.0)
        sess_seen.setdefault(ev.session_id, []).append(ev.product_id)

    train_index = HybridCandidateIndex()
    train_index.fit(store.products, train_events, copurchase_graph=train_graph)

    # Fit ML ranker strictly on train -> val future labels
    ranker = MLRanker()
    ranker_train_metrics = ranker.train_from_temporal_split(
        store=store,
        train_events=train_events,
        label_events=val_events,
        train_index=train_index,
    )

    # Build evaluation index on train + val for predicting held-out test window
    eval_events = events[:t2]
    eval_graph = CoOccurrenceGraph()
    sess_seen_eval: dict[str, list[str]] = {}
    for ev in eval_events:
        for prev in sess_seen_eval.get(ev.session_id, []):
            if prev != ev.product_id:
                eval_graph.record_pair(prev, ev.product_id, weight=1.0)
        sess_seen_eval.setdefault(ev.session_id, []).append(ev.product_id)

    eval_index = HybridCandidateIndex()
    eval_index.fit(store.products, eval_events, copurchase_graph=eval_graph)

    # Held-out positive ground truth per user
    test_gt: dict[str, set[str]] = {}
    for ev in test_events:
        if ev.event_type in ("click", "wishlist", "add_to_cart", "purchase"):
            test_gt.setdefault(ev.user_id, set()).add(ev.product_id)

    eval_users = [uid for uid in sorted(test_gt.keys()) if len(test_gt[uid]) >= 1][:max_eval_users]
    n_items_total = max(len(store.products), 1)
    pop_map = {
        pid: float(eval_index.popularity_scores[idx])
        for idx, pid in enumerate(eval_index.item_ids)
    }

    strategies = [
        ("Popularity", "popularity"),
        ("Content-Only (TF-IDF)", "content"),
        ("Collaborative (SVD + I2I)", "cf"),
        ("Hybrid Heuristic", "hybrid"),
        ("Hybrid + ML Ranker", "ml"),
        ("Hybrid + ML + MMR", "ml_mmr"),
    ]
    results: list[dict[str, Any]] = []
    weights = SURFACE_PROFILES["home_feed"]

    for label, key in strategies:
        precisions, recalls, ndcgs, hits, mrrs, ilds, novelties, latencies = [], [], [], [], [], [], [], []
        covered: set[str] = set()

        for uid in eval_users:
            rel = test_gt[uid]
            hist = eval_index.user_history.get(uid, {})
            recent_seeds = sorted(hist.items(), key=lambda kv: -kv[1])[:5]
            seed_ids = [s for s, _ in recent_seeds]
            seed_w = dict(recent_seeds)

            t0 = time.perf_counter()
            if key == "popularity":
                recs = [pid for pid, _ in eval_index.retrieve_popular(k=top_k)]
            elif key == "content":
                if seed_ids:
                    recs = [pid for pid, _ in eval_index.retrieve_content_similar(seed_ids, k=top_k)]
                else:
                    recs = [pid for pid, _ in eval_index.retrieve_trending(k=top_k)]
            elif key == "cf":
                u_cf = dict(eval_index.retrieve_user_cf(uid, k=40))
                i_cf = dict(eval_index.retrieve_item_cf(seed_ids, seed_weights=seed_w, k=40)) if seed_ids else {}
                merged = {}
                for pid in set(u_cf) | set(i_cf):
                    merged[pid] = 0.6 * u_cf.get(pid, 0.0) + 0.4 * i_cf.get(pid, 0.0)
                if merged:
                    recs = [pid for pid, _ in sorted(merged.items(), key=lambda kv: -kv[1])[:top_k]]
                else:
                    recs = [pid for pid, _ in eval_index.retrieve_popular(k=top_k)]
            else:
                pool, _ = eval_index.retrieve_hybrid(
                    surface="home_feed",
                    user_id=uid,
                    recent_user_items=recent_seeds,
                    candidate_pool=60,
                    in_stock_only=False,
                    include_cold_items=False,
                )
                cands = list(pool.values())
                if key == "hybrid":
                    scored = sorted(
                        [(r.product_id, eval_index.heuristic_score(r, weights)) for r in cands],
                        key=lambda x: -x[1],
                    )
                    recs = [pid for pid, _ in scored[:top_k]]
                elif key == "ml":
                    batch = ranker.score_batch(cands, "home_feed", uid, store, use_ml=True)
                    batch.sort(key=lambda x: -x[1])
                    recs = [r.product_id for r, _, _, _ in batch[:top_k]]
                else:  # ml_mmr
                    batch = ranker.score_batch(cands, "home_feed", uid, store, use_ml=True)
                    pairs = [(r.product_id, sc) for r, sc, _, _ in batch]
                    reranked = mmr_rerank(
                        pairs,
                        similarity_fn=eval_index.content_similarity,
                        top_k=top_k,
                        mmr_lambda=0.72,
                        category_fn=lambda pid: store.products[pid].category,
                        brand_fn=lambda pid: store.products[pid].brand,
                        max_per_category=4,
                        max_per_brand=2,
                    )
                    recs = [pid for pid, _ in reranked]
            latencies.append((time.perf_counter() - t0) * 1000.0)

            hit_count = sum(1 for pid in recs[:top_k] if pid in rel)
            precisions.append(hit_count / max(top_k, 1))
            recalls.append(hit_count / max(len(rel), 1))
            ndcgs.append(_ndcg_at_k(recs, rel, top_k))
            hits.append(1.0 if hit_count > 0 else 0.0)
            mrrs.append(_mrr(recs, rel))
            ilds.append(compute_intra_list_diversity(recs, eval_index))
            novelties.append(
                float(np.mean([-math.log2(max(pop_map.get(pid, 0.01), 0.01)) for pid in recs])) if recs else 0.0
            )
            covered.update(recs)

        results.append(
            {
                "strategy": label,
                "key": key,
                "precision_at_k": round(float(np.mean(precisions)), 4),
                "recall_at_k": round(float(np.mean(recalls)), 4),
                "ndcg_at_k": round(float(np.mean(ndcgs)), 4),
                "hit_rate_at_k": round(float(np.mean(hits)), 4),
                "mrr": round(float(np.mean(mrrs)), 4),
                "catalog_coverage": round(len(covered) / n_items_total, 4),
                "intra_list_diversity": round(float(np.mean(ilds)), 4),
                "novelty": round(float(np.mean(novelties)), 4),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
            }
        )

    report = {
        "k": top_k,
        "evaluated_users": len(eval_users),
        "split": {
            "train_events": len(train_events),
            "val_label_events": len(val_events),
            "test_events": len(test_events),
            "total_events": n_total,
        },
        "ranker": {
            "backend": ranker.backend_name,
            "training_metrics": ranker_train_metrics,
            "feature_importances": ranker.feature_importances,
        },
        "comparison": results,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return ranker, report
