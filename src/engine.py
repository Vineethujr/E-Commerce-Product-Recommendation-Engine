"""End-to-end real-time Recommendation Engine orchestrating all pipeline stages."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from typing import Any, Optional

import numpy as np

from src.candidates import CandidateRecord, HybridCandidateIndex
from src.config import (
    ARTIFACTS_DIR,
    CACHE_CAPACITY,
    CACHE_TTL_SECONDS,
    DATA_DIR,
    EVENT_WEIGHTS,
    METRICS_FILE,
    MODEL_FILE,
)
from src.dsa import LRUCache
from src.evaluator import evaluate_and_train
from src.models import (
    ChannelScores,
    EventIngestRequest,
    InteractionEvent,
    NewProductRequest,
    PipelineTelemetry,
    Product,
    RecommendationRequest,
    RecommendationResponse,
    RecommendedItem,
)
from src.ranker import MLRanker, features_to_dict
from src.reranker import (
    apply_exploration_and_cold_start,
    compute_intra_list_diversity,
    rerank_with_diversity,
)
from src.store import EventStore


def _build_reason(rec: CandidateRecord, is_cold_item: bool, is_explore: bool, surface: str) -> str:
    if is_cold_item and "cold_explore" in rec.channels:
        return "New arrival boosted for cold-start discovery"
    if surface == "cart_cross_sell" and rec.scores.get("copurchase", 0.0) >= 0.25:
        return "Frequently bought together with items in your cart"
    if surface == "pdp_similar":
        if rec.scores.get("i2i", 0.0) >= rec.scores.get("content", 0.0) and rec.scores.get("i2i", 0.0) > 0.15:
            return "Shoppers who viewed this also engaged with this item"
        if rec.scores.get("content", 0.0) > 0.15:
            return "Matches category, brand, and style attributes"
    top_ch = max(
        ("u2i", "i2i", "content", "copurchase", "trending"),
        key=lambda c: rec.scores.get(c, 0.0),
    )
    reasons = {
        "u2i": "Matches your browsing & purchase taste profile",
        "i2i": "Similar to products you recently interacted with",
        "content": "Closely matches attributes of items you like",
        "copurchase": "Popular companion purchase in similar sessions",
        "trending": "Trending now with strong recent engagement",
    }
    base = reasons.get(top_ch, "Recommended for you")
    if is_explore:
        return f"{base} (exploration slot)"
    return base


class RecommendationEngine:
    """Thread-safe online recommendation engine with live ingestion & telemetry."""

    def __init__(self, data_dir=DATA_DIR, artifacts_dir=ARTIFACTS_DIR, auto_train: bool = True) -> None:
        self.data_dir = data_dir
        self.artifacts_dir = artifacts_dir
        self.model_path = self.artifacts_dir / MODEL_FILE.name
        self.metrics_path = self.artifacts_dir / METRICS_FILE.name
        self._lock = threading.RLock()

        self.store = EventStore(data_dir=self.data_dir, auto_seed=True)
        self.index = HybridCandidateIndex()
        self.ranker = MLRanker()
        self.cache: LRUCache[RecommendationResponse] = LRUCache(
            capacity=CACHE_CAPACITY, ttl_seconds=CACHE_TTL_SECONDS
        )
        self.metrics_report: dict[str, Any] = {}
        self._dirty_events = 0
        self._request_latencies: list[float] = []
        self._total_requests = 0

        self.rebuild_index()
        loaded_model = self.ranker.load(self.model_path)
        if self.metrics_path.exists():
            try:
                self.metrics_report = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except Exception:
                self.metrics_report = {}

        if (not loaded_model or not self.metrics_report) and auto_train:
            self.train_and_evaluate()

    def rebuild_index(self) -> None:
        with self._lock:
            self.index.fit(
                products=self.store.products,
                events=self.store.events,
                copurchase_graph=self.store.copurchase_graph,
            )
            self.cache.invalidate_all()
            self._dirty_events = 0

    def train_and_evaluate(self, top_k: int = 10) -> dict[str, Any]:
        with self._lock:
            ranker, report = evaluate_and_train(self.store, top_k=top_k)
            self.ranker = ranker
            self.metrics_report = report
            self.ranker.save(self.model_path)
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            self.metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            self.cache.invalidate_all()
            return report

    def ingest_event(self, req: EventIngestRequest) -> dict[str, Any]:
        with self._lock:
            ev: InteractionEvent = self.store.ingest_event(
                user_id=req.user_id,
                product_id=req.product_id,
                event_type=req.event_type,
                session_id=req.session_id,
                surface=req.surface,
                timestamp=req.timestamp,
            )
            # Incrementally invalidate cache immediately so real-time recommendations react
            self.cache.invalidate_all()
            self._dirty_events += 1
            # Update user history in candidate index immediately for zero-lag I2I/content seeding
            w = EVENT_WEIGHTS.get(ev.event_type, 1.0)
            self.index.user_history.setdefault(ev.user_id, {})[ev.product_id] = (
                self.index.user_history.get(ev.user_id, {}).get(ev.product_id, 0.0) + w
            )
            self.index.item_event_counts[ev.product_id] = self.index.item_event_counts.get(ev.product_id, 0) + 1
            if self._dirty_events >= 15:
                self.rebuild_index()
            return {
                "event": ev.model_dump(),
                "is_cold_user": self.store.is_cold_user(ev.user_id),
                "user_event_count": len(self.store.user_events.get(ev.user_id, [])),
                "bandit_stats": self.store.bandit.item_stats(ev.product_id),
                "dirty_events_since_rebuild": self._dirty_events,
            }

    def add_cold_product(self, req: NewProductRequest) -> Product:
        with self._lock:
            product = self.store.add_product(req)
            self.rebuild_index()
            return product

    def _cache_key(self, req: RecommendationRequest) -> str:
        payload = req.model_dump()
        raw = json.dumps(payload, sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _recent_user_items(self, user_id: Optional[str]) -> list[tuple[str, float]]:
        if not user_id:
            return []
        evs = self.store.user_events.get(user_id, [])
        if not evs:
            return []
        scores: dict[str, float] = {}
        # Weight last 25 interactions strongly by event intent & recency position
        tail = evs[-25:]
        for pos, ev in enumerate(tail):
            recency_boost = 0.5 + 0.5 * ((pos + 1) / len(tail))
            scores[ev.product_id] = scores.get(ev.product_id, 0.0) + EVENT_WEIGHTS.get(ev.event_type, 1.0) * recency_boost
        return sorted(scores.items(), key=lambda kv: -kv[1])

    def recommend(self, req: RecommendationRequest) -> RecommendationResponse:
        t_start = time.perf_counter()
        self._total_requests += 1

        # Deterministic/cached serving only when exploration strategy is off (none)
        cacheable = req.exploration_strategy == "none"
        ckey = self._cache_key(req)
        if cacheable:
            cached = self.cache.get(ckey)
            if cached is not None:
                latency = (time.perf_counter() - t_start) * 1000.0
                self._request_latencies.append(latency)
                tel = cached.telemetry.model_copy(
                    update={"cache_hit": True, "latency_ms": round(latency, 2)}
                )
                return cached.model_copy(
                    update={"request_id": f"R-{uuid.uuid4().hex[:8]}", "telemetry": tel}
                )

        with self._lock:
            is_cold_u = self.store.is_cold_user(req.user_id)
            user_ev_count = len(self.store.user_events.get(req.user_id, [])) if req.user_id else 0
            recent_items = self._recent_user_items(req.user_id)

            exclude: set[str] = set()
            if req.exclude_seen and req.user_id:
                exclude |= self.store.user_seen_items.get(req.user_id, set())
            elif req.surface == "home_feed" and req.user_id:
                # Avoid repeatedly pushing items already purchased on Home Feed
                exclude |= self.store.user_purchased_items.get(req.user_id, set())

            cold_ids = [pid for pid in self.store.product_ids if self.store.is_cold_item(pid)]

            # Stage 1: Multi-channel Candidate Generation
            t_cand = time.perf_counter()
            pool, cand_counts = self.index.retrieve_hybrid(
                surface=req.surface,
                user_id=req.user_id,
                anchor_product_id=req.anchor_product_id,
                cart_product_ids=req.cart_product_ids,
                recent_user_items=recent_items,
                candidate_pool=req.candidate_pool,
                exclude=exclude,
                category_filter=req.category_filter,
                min_price=req.min_price,
                max_price=req.max_price,
                in_stock_only=req.in_stock_only,
                include_cold_items=req.cold_start_boost > 0 or req.exploration_strategy != "none",
                cold_item_ids=cold_ids,
            )
            cand_ms = (time.perf_counter() - t_cand) * 1000.0

            # Stage 2: ML Ranking
            t_rank = time.perf_counter()
            candidates = list(pool.values())
            scored = self.ranker.score_batch(
                candidates=candidates,
                surface=req.surface,
                user_id=req.user_id,
                store=self.store,
                use_ml=req.use_ml_ranker,
            )
            rank_ms = (time.perf_counter() - t_rank) * 1000.0

            # Stage 3: Cold-start & Exploration Bandit Adjustment
            t_exp = time.perf_counter()
            rng = np.random.default_rng()
            adjusted = apply_exploration_and_cold_start(
                scored_items=scored,
                store=self.store,
                exploration_strategy=req.exploration_strategy,
                exploration_rate=req.exploration_rate,
                cold_start_boost=req.cold_start_boost,
                is_cold_user=is_cold_u,
                rng=rng,
            )
            exp_ms = (time.perf_counter() - t_exp) * 1000.0

            # Stage 4: MMR Diversity Re-ranking + brand/category caps
            t_mmr = time.perf_counter()
            final_list = rerank_with_diversity(
                adjusted_items=adjusted,
                index=self.index,
                store=self.store,
                top_k=req.top_k,
                mmr_lambda=req.mmr_lambda,
                max_per_brand=req.max_per_brand,
                max_per_category=req.max_per_category,
                is_cold_user=is_cold_u,
            )
            mmr_ms = (time.perf_counter() - t_mmr) * 1000.0

            # Build response items
            items: list[RecommendedItem] = []
            cold_surfaced = 0
            explore_slots = 0
            cats: set[str] = set()
            brands: set[str] = set()

            for rank, (rec, final_sc, ml_sc, heur_sc, exp_b, cold_b, is_exp, feat) in enumerate(
                final_list, start=1
            ):
                p = self.store.products[rec.product_id]
                is_cold_it = self.store.is_cold_item(p.product_id)
                if is_cold_it:
                    cold_surfaced += 1
                if is_exp:
                    explore_slots += 1
                cats.add(p.category)
                brands.add(p.brand)

                items.append(
                    RecommendedItem(
                        rank=rank,
                        product=p,
                        score=round(final_sc, 4),
                        channels=sorted(rec.channels),
                        primary_reason=_build_reason(rec, is_cold_it, is_exp, req.surface),
                        is_exploration=is_exp,
                        is_cold_item=is_cold_it,
                        scores=ChannelScores(
                            u2i=round(rec.scores.get("u2i", 0.0), 4),
                            i2i=round(rec.scores.get("i2i", 0.0), 4),
                            content=round(rec.scores.get("content", 0.0), 4),
                            copurchase=round(rec.scores.get("copurchase", 0.0), 4),
                            trending=round(rec.scores.get("trending", 0.0), 4),
                            popularity=round(rec.scores.get("popularity", 0.0), 4),
                            heuristic_score=round(heur_sc, 4),
                            ml_score=round(ml_sc, 4),
                            exploration_bonus=round(exp_b, 4),
                            cold_start_bonus=round(cold_b, 4),
                            final_score=round(final_sc, 4),
                        ),
                        features=features_to_dict(feat),
                    )
                )

            ild = compute_intra_list_diversity([it.product.product_id for it in items], self.index)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            self._request_latencies.append(total_ms)
            if len(self._request_latencies) > 500:
                self._request_latencies = self._request_latencies[-500:]

            resp = RecommendationResponse(
                request_id=f"R-{uuid.uuid4().hex[:8]}",
                surface=req.surface,
                user_id=req.user_id,
                anchor_product_id=req.anchor_product_id,
                cart_product_ids=req.cart_product_ids,
                items=items,
                telemetry=PipelineTelemetry(
                    latency_ms=round(total_ms, 2),
                    stage_timings_ms={
                        "candidate_gen": round(cand_ms, 2),
                        "ml_ranking": round(rank_ms, 2),
                        "exploration": round(exp_ms, 2),
                        "mmr_rerank": round(mmr_ms, 2),
                    },
                    candidate_counts=cand_counts,
                    total_candidates=len(pool),
                    returned_count=len(items),
                    is_cold_user=is_cold_u,
                    user_event_count=user_ev_count,
                    cold_items_surfaced=cold_surfaced,
                    exploration_slots=explore_slots,
                    cache_hit=False,
                    intra_list_diversity=ild,
                    unique_categories=len(cats),
                    unique_brands=len(brands),
                    ranker_backend=self.ranker.backend_name if req.use_ml_ranker else "HeuristicPrior",
                ),
            )
            if cacheable:
                self.cache.put(ckey, resp)
            return resp

    def health_summary(self) -> dict[str, Any]:
        lats = self._request_latencies
        p50 = round(float(np.percentile(lats, 50)), 2) if lats else 0.0
        p95 = round(float(np.percentile(lats, 95)), 2) if lats else 0.0
        return {
            "status": "ok",
            "store": self.store.stats(),
            "cache": self.cache.stats(),
            "serving": {
                "total_requests": self._total_requests,
                "p50_latency_ms": p50,
                "p95_latency_ms": p95,
                "ranker_loaded": self.ranker.is_trained,
                "ranker_backend": self.ranker.backend_name,
                "dirty_events": self._dirty_events,
            },
            "top_bandit_arms": [
                {
                    **row,
                    "title": self.store.products[row["product_id"]].title
                    if row["product_id"] in self.store.products
                    else row["product_id"],
                }
                for row in self.store.bandit.snapshot(top_n=8)
            ],
        }
