"""Hybrid multi-channel candidate generation engine.

Channels:
1. Content-based similarity (TF-IDF cosine over product metadata + category/brand/price fit)
2. Item-to-Item collaborative filtering (time-decayed weighted CSR interaction cosine)
3. User-to-Item collaborative filtering (TruncatedSVD latent factors + user profile dot product)
4. Co-purchase / session cross-sell graph (normalized adjacency-map multi-seed retrieval)
5. Popularity & Trending velocity (time-decayed engagement for cold-start fallback)
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import (
    EVENT_WEIGHTS,
    SVD_COMPONENTS,
    TIME_DECAY_HALF_LIFE_DAYS,
)
from src.dsa import CoOccurrenceGraph, TopKMinHeap
from src.models import InteractionEvent, Product


@dataclass
class CandidateRecord:
    product_id: str
    scores: dict[str, float] = field(default_factory=dict)
    channels: set[str] = field(default_factory=set)

    def add_score(self, channel: str, value: float) -> None:
        if value <= 0:
            return
        prev = self.scores.get(channel, 0.0)
        if value > prev:
            self.scores[channel] = float(value)
        self.channels.add(channel)


class HybridCandidateIndex:
    """In-memory sparse vector & latent-factor indices for sub-10ms candidate generation."""

    def __init__(self) -> None:
        self.item_ids: list[str] = []
        self.item_to_idx: dict[str, int] = {}
        self.user_ids: list[str] = []
        self.user_to_idx: dict[str, int] = {}

        self.products: dict[str, Product] = {}
        self.copurchase_graph: Optional[CoOccurrenceGraph] = None

        # Content index
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.content_matrix: Optional[csr_matrix] = None  # shape: (n_items, n_vocab), L2-normalized
        self.content_sim_matrix: Optional[np.ndarray] = None  # dense O(1) lookup for catalogs <= 4000 items

        # Collaborative indices
        self.ui_matrix: Optional[csr_matrix] = None       # shape: (n_users, n_items)
        self.item_norm_matrix: Optional[csr_matrix] = None  # shape: (n_items, n_users), L2-normalized
        self.item_sim_matrix: Optional[np.ndarray] = None   # dense O(1) item-item CF lookup for catalogs <= 4000 items
        self.user_factors: Optional[np.ndarray] = None    # shape: (n_users, d)
        self.item_factors: Optional[np.ndarray] = None    # shape: (n_items, d)

        # Global priors
        self.popularity_scores: np.ndarray = np.zeros(0, dtype=np.float32)
        self.trending_scores: np.ndarray = np.zeros(0, dtype=np.float32)
        self.item_event_counts: dict[str, int] = {}
        self.user_history: dict[str, dict[str, float]] = {}

        # Reference timestamp for time decay
        self.ref_ts: float = 0.0

    def fit(
        self,
        products: dict[str, Product],
        events: list[InteractionEvent],
        copurchase_graph: Optional[CoOccurrenceGraph] = None,
        n_svd_components: int = SVD_COMPONENTS,
        half_life_days: float = TIME_DECAY_HALF_LIFE_DAYS,
    ) -> None:
        self.products = dict(products)
        self.copurchase_graph = copurchase_graph
        self.item_ids = sorted(products.keys())
        self.item_to_idx = {pid: i for i, pid in enumerate(self.item_ids)}
        n_items = len(self.item_ids)

        if n_items == 0:
            return

        # 1. Content TF-IDF matrix (category/brand weighted higher via repetition)
        corpus: list[str] = []
        for pid in self.item_ids:
            p = products[pid]
            text = (
                f"{p.title} {p.category} {p.category} {p.subcategory} {p.subcategory} "
                f"{p.brand} {p.brand} {' '.join(p.tags)} {p.color} {p.description}"
            )
            corpus.append(text)
        self.tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, max_features=4000, sublinear_tf=True
        )
        raw_tfidf = self.tfidf_vectorizer.fit_transform(corpus)
        self.content_matrix = normalize(raw_tfidf, norm="l2", axis=1).tocsr()
        if n_items <= 4000:
            self.content_sim_matrix = (self.content_matrix @ self.content_matrix.T).toarray().astype(np.float32)
        else:
            self.content_sim_matrix = None

        # 2. Build time-decayed User-Item interaction CSR matrix
        self.ref_ts = max((ev.timestamp for ev in events), default=0.0)
        decay_lambda = math.log(2.0) / max(half_life_days, 1.0)

        user_set = sorted({ev.user_id for ev in events})
        self.user_ids = user_set
        self.user_to_idx = {uid: i for i, uid in enumerate(user_set)}
        n_users = len(user_set)

        ui_weights: dict[tuple[int, int], float] = defaultdict(float)
        pop_raw = np.zeros(n_items, dtype=np.float64)
        trend_raw = np.zeros(n_items, dtype=np.float64)
        item_counts: dict[str, int] = defaultdict(int)
        user_hist: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

        for ev in events:
            i_idx = self.item_to_idx.get(ev.product_id)
            u_idx = self.user_to_idx.get(ev.user_id)
            if i_idx is None or u_idx is None:
                continue
            base_w = EVENT_WEIGHTS.get(ev.event_type, 1.0)
            age_days = max(0.0, (self.ref_ts - ev.timestamp) / 86400.0)
            decay = math.exp(-decay_lambda * age_days)
            fast_decay = math.exp(-(math.log(2.0) / 5.0) * age_days)

            ui_weights[(u_idx, i_idx)] += base_w * (0.45 + 0.55 * decay)
            pop_raw[i_idx] += base_w
            trend_raw[i_idx] += base_w * fast_decay
            item_counts[ev.product_id] += 1
            user_hist[ev.user_id][ev.product_id] += base_w * (0.4 + 0.6 * decay)

        self.item_event_counts = dict(item_counts)
        self.user_history = {u: dict(h) for u, h in user_hist.items()}

        # Normalize popularity & trending to [0, 1] using log1p compression
        pop_log = np.log1p(pop_raw)
        trend_log = np.log1p(trend_raw)
        self.popularity_scores = (
            (pop_log / max(float(pop_log.max()), 1e-9)).astype(np.float32)
            if n_items
            else np.zeros(0, dtype=np.float32)
        )
        self.trending_scores = (
            (trend_log / max(float(trend_log.max()), 1e-9)).astype(np.float32)
            if n_items
            else np.zeros(0, dtype=np.float32)
        )

        if n_users > 0 and ui_weights:
            rows = np.fromiter((k[0] for k in ui_weights), dtype=np.int32, count=len(ui_weights))
            cols = np.fromiter((k[1] for k in ui_weights), dtype=np.int32, count=len(ui_weights))
            vals = np.fromiter(
                (math.log1p(v) for v in ui_weights.values()), dtype=np.float32, count=len(ui_weights)
            )
            self.ui_matrix = csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))
            self.item_norm_matrix = normalize(self.ui_matrix.T.tocsr(), norm="l2", axis=1).tocsr()
            if n_items <= 4000:
                self.item_sim_matrix = (self.item_norm_matrix @ self.item_norm_matrix.T).toarray().astype(np.float32)
            else:
                self.item_sim_matrix = None

            # 3. TruncatedSVD collaborative latent factors
            max_comp = min(n_svd_components, n_users - 1, n_items - 1)
            if max_comp >= 2:
                svd = TruncatedSVD(n_components=max_comp, random_state=42)
                u_f = svd.fit_transform(self.ui_matrix)
                i_f = svd.components_.T * np.sqrt(np.maximum(svd.singular_values_, 1e-9))
                self.user_factors = u_f.astype(np.float32)
                self.item_factors = i_f.astype(np.float32)
            else:
                self.user_factors = None
                self.item_factors = None
        else:
            self.ui_matrix = None
            self.item_norm_matrix = None
            self.user_factors = None
            self.item_factors = None

    def content_similarity(self, item_a: str, item_b: str) -> float:
        if item_a == item_b:
            return 1.0
        ia = self.item_to_idx.get(item_a)
        ib = self.item_to_idx.get(item_b)
        if ia is None or ib is None or self.content_matrix is None:
            pa = self.products.get(item_a)
            pb = self.products.get(item_b)
            if not pa or not pb:
                return 0.0
            sim = 0.0
            if pa.category == pb.category:
                sim += 0.5
            if pa.brand == pb.brand:
                sim += 0.25
            return sim
        if self.content_sim_matrix is not None:
            return float(np.clip(self.content_sim_matrix[ia, ib], 0.0, 1.0))
        dot = float(self.content_matrix[ia].multiply(self.content_matrix[ib]).sum())
        return max(0.0, min(1.0, dot))

    def _top_from_array(
        self,
        scores: np.ndarray,
        k: int,
        exclude: set[str],
    ) -> list[tuple[str, float]]:
        if scores.size == 0 or k <= 0:
            return []
        heap: TopKMinHeap[str] = TopKMinHeap(k)
        for idx, val in enumerate(scores):
            if val <= 0.0:
                continue
            pid = self.item_ids[idx]
            if pid in exclude:
                continue
            heap.push(float(val), pid)
        return [(pid, score) for score, pid in heap.top_k()]

    def retrieve_content_similar(
        self,
        seed_ids: Iterable[str],
        k: int = 30,
        exclude: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        if self.content_matrix is None:
            return []
        valid_indices = [self.item_to_idx[sid] for sid in seed_ids if sid in self.item_to_idx]
        if not valid_indices:
            return []
        blocked = set(exclude or set()) | set(seed_ids)
        if self.content_sim_matrix is not None:
            sims = self.content_sim_matrix[valid_indices].mean(axis=0)
        else:
            seed_vec = self.content_matrix[valid_indices].mean(axis=0)
            seed_arr = np.asarray(seed_vec, dtype=np.float32).ravel()
            sims = np.asarray(self.content_matrix.dot(seed_arr), dtype=np.float32).ravel()
        sims = np.clip(sims, 0.0, 1.0)
        return self._top_from_array(sims, k, blocked)

    def retrieve_item_cf(
        self,
        seed_ids: Iterable[str],
        seed_weights: Optional[dict[str, float]] = None,
        k: int = 30,
        exclude: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        if self.item_norm_matrix is None:
            return []
        valid = [sid for sid in seed_ids if sid in self.item_to_idx]
        if not valid:
            return []
        blocked = set(exclude or set()) | set(valid)
        n_items = len(self.item_ids)
        agg = np.zeros(n_items, dtype=np.float32)
        total_w = 0.0
        for sid in valid:
            idx = self.item_to_idx[sid]
            w = float(seed_weights.get(sid, 1.0)) if seed_weights else 1.0
            if w <= 0:
                continue
            if self.item_sim_matrix is not None:
                sims = self.item_sim_matrix[idx]
            else:
                vec = self.item_norm_matrix[idx]
                sims = np.asarray(self.item_norm_matrix.dot(vec.T).toarray(), dtype=np.float32).ravel()
            agg += sims * w
            total_w += w
        if total_w > 0:
            agg /= total_w
        agg = np.clip(agg, 0.0, 1.0)
        return self._top_from_array(agg, k, blocked)

    def retrieve_user_cf(
        self,
        user_id: Optional[str],
        k: int = 30,
        exclude: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        if not user_id or self.user_factors is None or self.item_factors is None:
            return []
        u_idx = self.user_to_idx.get(user_id)
        if u_idx is None:
            return []
        blocked = set(exclude or set())
        u_vec = self.user_factors[u_idx]
        raw = self.item_factors @ u_vec
        if raw.size == 0:
            return []
        # Min-max scale positive scores smoothly to [0, 1]
        r_max = float(raw.max())
        r_min = float(min(0.0, raw.min()))
        span = max(r_max - r_min, 1e-9)
        normed = np.clip((raw - r_min) / span, 0.0, 1.0)
        return self._top_from_array(normed, k, blocked)

    def retrieve_trending(
        self,
        k: int = 30,
        exclude: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        blocked = set(exclude or set())
        combined = 0.60 * self.trending_scores + 0.40 * self.popularity_scores
        return self._top_from_array(combined, k, blocked)

    def retrieve_popular(
        self,
        k: int = 30,
        exclude: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        return self._top_from_array(self.popularity_scores, k, set(exclude or set()))

    def retrieve_hybrid(
        self,
        surface: str,
        user_id: Optional[str] = None,
        anchor_product_id: Optional[str] = None,
        cart_product_ids: Optional[list[str]] = None,
        recent_user_items: Optional[list[tuple[str, float]]] = None,
        candidate_pool: int = 60,
        exclude: Optional[set[str]] = None,
        category_filter: Optional[str] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        in_stock_only: bool = True,
        include_cold_items: bool = True,
        cold_item_ids: Optional[list[str]] = None,
    ) -> tuple[dict[str, CandidateRecord], dict[str, int]]:
        """Run all relevant retrieval channels and merge into a unified candidate pool."""
        blocked = set(exclude or set())
        cart_ids = [pid for pid in (cart_product_ids or []) if pid in self.products]
        if anchor_product_id and anchor_product_id in self.products:
            blocked.add(anchor_product_id)
        for cid in cart_ids:
            blocked.add(cid)

        # Determine seeds per surface
        seed_weights: dict[str, float] = {}
        if surface == "pdp_similar" and anchor_product_id:
            seed_weights[anchor_product_id] = 1.0
        elif surface == "cart_cross_sell" and cart_ids:
            for cid in cart_ids:
                seed_weights[cid] = 1.0
        else:
            if recent_user_items:
                for pid, w in recent_user_items[:6]:
                    if pid in self.products:
                        seed_weights[pid] = max(seed_weights.get(pid, 0.0), w)
            if anchor_product_id and anchor_product_id in self.products:
                seed_weights[anchor_product_id] = seed_weights.get(anchor_product_id, 0.0) + 1.5

        seed_ids = list(seed_weights.keys())
        per_channel_k = max(25, candidate_pool // 2 + 12)
        pool: dict[str, CandidateRecord] = {}
        counts: dict[str, int] = {
            "u2i": 0,
            "i2i": 0,
            "content": 0,
            "copurchase": 0,
            "trending": 0,
            "cold_explore": 0,
        }

        def record(channel: str, results: list[tuple[str, float]]) -> None:
            valid_c = 0
            for pid, sc in results:
                p = self.products.get(pid)
                if p is None:
                    continue
                if in_stock_only and p.stock <= 0:
                    continue
                if category_filter and category_filter.lower() != "all" and p.category.lower() != category_filter.lower():
                    continue
                if min_price is not None and p.price < min_price:
                    continue
                if max_price is not None and p.price > max_price:
                    continue
                rec = pool.get(pid)
                if rec is None:
                    rec = CandidateRecord(product_id=pid)
                    pool[pid] = rec
                rec.add_score(channel, sc)
                valid_c += 1
            counts[channel] = valid_c

        # 1. User-to-Item collaborative filtering
        if user_id and surface != "pdp_similar":
            record("u2i", self.retrieve_user_cf(user_id, k=per_channel_k, exclude=blocked))

        # 2. Item-to-Item collaborative filtering
        if seed_ids:
            record(
                "i2i",
                self.retrieve_item_cf(seed_ids, seed_weights=seed_weights, k=per_channel_k, exclude=blocked),
            )

        # 3. Content-based similarity
        if seed_ids:
            record("content", self.retrieve_content_similar(seed_ids, k=per_channel_k, exclude=blocked))

        # 4. Co-purchase / session graph
        if self.copurchase_graph is not None and seed_ids:
            raw_co = self.copurchase_graph.multi_seed_neighbors(seed_ids, k=per_channel_k, exclude=blocked)
            if raw_co:
                max_co = max(sc for _, sc in raw_co) or 1.0
                norm_co = [(pid, sc / max_co) for pid, sc in raw_co]
                record("copurchase", norm_co)

        # 5. Trending / popularity fallback (always included for cold-start safety)
        record("trending", self.retrieve_trending(k=per_channel_k, exclude=blocked))

        # 6. Inject eligible cold-start items so they have a chance to be explored
        if include_cold_items and cold_item_ids:
            cold_cands: list[tuple[str, float]] = []
            for pid in cold_item_ids:
                if pid in blocked or pid in pool:
                    continue
                p = self.products.get(pid)
                if p is None:
                    continue
                if in_stock_only and p.stock <= 0:
                    continue
                if category_filter and category_filter.lower() != "all" and p.category.lower() != category_filter.lower():
                    continue
                if min_price is not None and p.price < min_price:
                    continue
                if max_price is not None and p.price > max_price:
                    continue
                sim = 0.0
                if seed_ids:
                    sim = max(self.content_similarity(pid, sid) for sid in seed_ids[:3])
                cold_cands.append((pid, 0.25 + 0.75 * sim))
            cold_cands.sort(key=lambda x: -x[1])
            record("cold_explore", cold_cands[:12])

        # Populate popularity & trending priors on every candidate for ranker features
        for pid, rec in pool.items():
            idx = self.item_to_idx.get(pid)
            if idx is not None:
                rec.scores.setdefault("popularity", float(self.popularity_scores[idx]))
                rec.scores.setdefault("trending", float(self.trending_scores[idx]))
                # Backfill content similarity to strongest seed if missing
                if "content" not in rec.scores and seed_ids:
                    best_sim = max(self.content_similarity(pid, sid) for sid in seed_ids[:2])
                    rec.scores["content"] = best_sim

        return pool, counts

    def heuristic_score(self, rec: CandidateRecord, weights: dict[str, float]) -> float:
        return sum(weights.get(ch, 0.0) * rec.scores.get(ch, 0.0) for ch in ("u2i", "i2i", "content", "copurchase", "trending"))
