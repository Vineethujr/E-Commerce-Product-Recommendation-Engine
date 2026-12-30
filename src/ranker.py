"""Feature engineering and ML Ranker (HistGradientBoostingClassifier + LogisticRegression benchmark)."""
from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.candidates import CandidateRecord, HybridCandidateIndex
from src.config import MODEL_FILE, SURFACE_PROFILES
from src.models import InteractionEvent, Product
from src.store import EventStore

FEATURE_NAMES: list[str] = [
    "u2i_score",
    "i2i_score",
    "content_score",
    "copurchase_score",
    "trending_score",
    "popularity_score",
    "channel_count",
    "user_cat_affinity",
    "user_brand_affinity",
    "price_ratio_log",
    "discount_pct",
    "rating_norm",
    "log_reviews",
    "stock_norm",
    "is_cold_item",
    "user_maturity_log",
]


def extract_features(
    rec: CandidateRecord,
    product: Product,
    user_id: Optional[str],
    store: EventStore,
) -> np.ndarray:
    """Build the dense ML feature vector for a (user, candidate_item) pair."""
    avg_price = max(store.user_avg_price(user_id), 500.0)
    price_ratio = max(0.1, min(10.0, product.price / avg_price))
    user_events_cnt = len(store.user_events.get(user_id, [])) if user_id else 0
    is_cold = 1.0 if store.is_cold_item(product.product_id) else 0.0

    return np.array(
        [
            rec.scores.get("u2i", 0.0),
            rec.scores.get("i2i", 0.0),
            rec.scores.get("content", 0.0),
            rec.scores.get("copurchase", 0.0),
            rec.scores.get("trending", 0.0),
            rec.scores.get("popularity", 0.0),
            float(len(rec.channels)),
            store.user_category_affinity(user_id, product.category),
            store.user_brand_affinity(user_id, product.brand),
            math.log(price_ratio),
            product.discount_pct / 100.0,
            (product.rating - 3.0) / 2.0,
            math.log1p(product.review_count) / 7.5,
            min(1.0, product.stock / 100.0),
            is_cold,
            math.log1p(user_events_cnt) / 5.0,
        ],
        dtype=np.float32,
    )


def features_to_dict(vec: np.ndarray) -> dict[str, float]:
    return {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, vec)}


class MLRanker:
    """Supervised learning-to-rank scorer predicting P(engage | user, item, context)."""

    def __init__(self) -> None:
        self.model: Optional[HistGradientBoostingClassifier] = None
        self.baseline_lr: Optional[object] = None
        self.backend_name: str = "heuristic_fallback"
        self.training_metrics: dict[str, float] = {}
        self.feature_importances: dict[str, float] = {}

    @property
    def is_trained(self) -> bool:
        return self.model is not None

    def train_from_temporal_split(
        self,
        store: EventStore,
        train_events: list[InteractionEvent],
        label_events: list[InteractionEvent],
        train_index: HybridCandidateIndex,
        negatives_per_positive: int = 3,
        seed: int = 42,
    ) -> dict[str, float]:
        """Train ranker on candidate pairs scored strictly using past (train) signals.

        Labels come from future (label_events) positive interactions (click/wishlist/ATC/purchase).
        """
        rng = np.random.default_rng(seed)

        # Build lightweight affinity maps strictly from train_events to avoid leakage
        train_cat_counts: dict[str, dict[str, float]] = {}
        train_brand_counts: dict[str, dict[str, float]] = {}
        train_price_sum: dict[str, float] = {}
        train_price_cnt: dict[str, int] = {}
        train_user_cnt: dict[str, int] = {}
        train_item_cnt: dict[str, int] = {}
        for ev in train_events:
            p = store.products.get(ev.product_id)
            if p is None:
                continue
            train_user_cnt[ev.user_id] = train_user_cnt.get(ev.user_id, 0) + 1
            train_item_cnt[ev.product_id] = train_item_cnt.get(ev.product_id, 0) + 1
            w = 1.0 if ev.event_type == "view" else (2.5 if ev.event_type == "click" else 4.5)
            train_cat_counts.setdefault(ev.user_id, {})[p.category] = (
                train_cat_counts.get(ev.user_id, {}).get(p.category, 0.0) + w
            )
            train_brand_counts.setdefault(ev.user_id, {})[p.brand] = (
                train_brand_counts.get(ev.user_id, {}).get(p.brand, 0.0) + w
            )
            train_price_sum[ev.user_id] = train_price_sum.get(ev.user_id, 0.0) + p.price * w
            train_price_cnt[ev.user_id] = train_price_cnt.get(ev.user_id, 0) + int(w)

        def build_vec(rec: CandidateRecord, p: Product, uid: str) -> np.ndarray:
            avg_p = max(train_price_sum.get(uid, 10000.0) / max(train_price_cnt.get(uid, 1), 1), 500.0)
            pr = max(0.1, min(10.0, p.price / avg_p))
            cc = train_cat_counts.get(uid, {})
            bc = train_brand_counts.get(uid, {})
            c_tot = sum(cc.values()) or 1.0
            b_tot = sum(bc.values()) or 1.0
            is_cold = 1.0 if train_item_cnt.get(p.product_id, 0) <= 8 else 0.0
            return np.array(
                [
                    rec.scores.get("u2i", 0.0),
                    rec.scores.get("i2i", 0.0),
                    rec.scores.get("content", 0.0),
                    rec.scores.get("copurchase", 0.0),
                    rec.scores.get("trending", 0.0),
                    rec.scores.get("popularity", 0.0),
                    float(len(rec.channels)),
                    cc.get(p.category, 0.0) / c_tot,
                    bc.get(p.brand, 0.0) / b_tot,
                    math.log(pr),
                    p.discount_pct / 100.0,
                    (p.rating - 3.0) / 2.0,
                    math.log1p(p.review_count) / 7.5,
                    min(1.0, p.stock / 100.0),
                    is_cold,
                    math.log1p(train_user_cnt.get(uid, 0)) / 5.0,
                ],
                dtype=np.float32,
            )

        positives_by_user: dict[str, set[str]] = {}
        for ev in label_events:
            if ev.event_type in ("click", "wishlist", "add_to_cart", "purchase"):
                positives_by_user.setdefault(ev.user_id, set()).add(ev.product_id)

        X_rows: list[np.ndarray] = []
        y_rows: list[int] = []
        all_ids = train_index.item_ids

        for uid, pos_items in positives_by_user.items():
            # Use user's strongest past interactions as context seeds
            hist = train_index.user_history.get(uid, {})
            recent_seeds = sorted(hist.items(), key=lambda kv: -kv[1])[:5]
            pool, _ = train_index.retrieve_hybrid(
                surface="home_feed",
                user_id=uid,
                recent_user_items=recent_seeds,
                candidate_pool=50,
                in_stock_only=False,
                include_cold_items=False,
            )

            # Positives
            for pid in pos_items:
                p = store.products.get(pid)
                if p is None:
                    continue
                rec = pool.get(pid)
                if rec is None:
                    idx = train_index.item_to_idx.get(pid)
                    rec = CandidateRecord(product_id=pid)
                    if idx is not None:
                        rec.scores["trending"] = float(train_index.trending_scores[idx])
                        rec.scores["popularity"] = float(train_index.popularity_scores[idx])
                    if recent_seeds:
                        rec.scores["content"] = max(
                            train_index.content_similarity(pid, sid) for sid, _ in recent_seeds[:2]
                        )
                X_rows.append(build_vec(rec, p, uid))
                y_rows.append(1)

            # Mix of hard negatives (from retrieved pool) + random negatives
            pool_negs = [pid for pid in pool.keys() if pid not in pos_items]
            n_target_neg = max(2, len(pos_items) * negatives_per_positive)
            rng.shuffle(pool_negs)
            chosen_negs = pool_negs[: n_target_neg // 2]
            while len(chosen_negs) < n_target_neg and all_ids:
                cand = all_ids[int(rng.integers(0, len(all_ids)))]
                if cand not in pos_items and cand not in chosen_negs:
                    chosen_negs.append(cand)
            for pid in chosen_negs:
                p = store.products.get(pid)
                if p is None:
                    continue
                rec = pool.get(pid)
                if rec is None:
                    idx = train_index.item_to_idx.get(pid)
                    rec = CandidateRecord(product_id=pid)
                    if idx is not None:
                        rec.scores["trending"] = float(train_index.trending_scores[idx])
                        rec.scores["popularity"] = float(train_index.popularity_scores[idx])
                X_rows.append(build_vec(rec, p, uid))
                y_rows.append(0)

        X = np.vstack(X_rows)
        y = np.array(y_rows, dtype=np.int32)

        # Stratified 80/20 split inside ranker training set for AUC/LogLoss sanity check
        perm = rng.permutation(len(y))
        split = int(len(y) * 0.8)
        tr_idx, va_idx = perm[:split], perm[split:]

        self.model = HistGradientBoostingClassifier(
            max_iter=140,
            learning_rate=0.06,
            max_depth=5,
            min_samples_leaf=24,
            l2_regularization=1.0,
            random_state=seed,
        )
        self.model.fit(X[tr_idx], y[tr_idx])
        self.backend_name = "HistGradientBoostingClassifier"

        # Secondary LogisticRegression model for interpretable feature importances & comparison
        self.baseline_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=600, C=0.8))
        self.baseline_lr.fit(X[tr_idx], y[tr_idx])

        gb_probs = np.clip(self.model.predict_proba(X[va_idx])[:, 1], 1e-6, 1 - 1e-6)
        lr_probs = np.clip(self.baseline_lr.predict_proba(X[va_idx])[:, 1], 1e-6, 1 - 1e-6)

        gb_auc = float(roc_auc_score(y[va_idx], gb_probs))
        lr_auc = float(roc_auc_score(y[va_idx], lr_probs))
        gb_ll = float(log_loss(y[va_idx], gb_probs))
        lr_ll = float(log_loss(y[va_idx], lr_probs))

        # Refit final serving model on full X, y
        self.model.fit(X, y)
        self.baseline_lr.fit(X, y)

        coefs = np.abs(self.baseline_lr.named_steps["logisticregression"].coef_[0])
        c_sum = float(coefs.sum()) or 1.0
        self.feature_importances = {
            name: round(float(val / c_sum), 4)
            for name, val in sorted(zip(FEATURE_NAMES, coefs), key=lambda kv: -kv[1])
        }

        self.training_metrics = {
            "samples": int(len(y)),
            "positives": int(y.sum()),
            "gbdt_roc_auc": round(gb_auc, 4),
            "gbdt_log_loss": round(gb_ll, 4),
            "logreg_roc_auc": round(lr_auc, 4),
            "logreg_log_loss": round(lr_ll, 4),
        }
        return self.training_metrics

    def score_batch(
        self,
        candidates: list[CandidateRecord],
        surface: str,
        user_id: Optional[str],
        store: EventStore,
        use_ml: bool = True,
    ) -> list[tuple[CandidateRecord, float, float, np.ndarray]]:
        """Return (candidate, ml_score, heuristic_score, feature_vec) for each candidate."""
        if not candidates:
            return []
        weights = SURFACE_PROFILES.get(surface, SURFACE_PROFILES["home_feed"])
        feat_list: list[np.ndarray] = []
        heur_list: list[float] = []
        for rec in candidates:
            p = store.products[rec.product_id]
            feat_list.append(extract_features(rec, p, user_id, store))
            h = sum(weights.get(ch, 0.0) * rec.scores.get(ch, 0.0) for ch in ("u2i", "i2i", "content", "copurchase", "trending"))
            heur_list.append(h)

        X = np.vstack(feat_list)
        if use_ml and self.model is not None:
            ml_probs = self.model.predict_proba(X)[:, 1]
            # Blend ML probability with surface-specific heuristic prior so PDP & Cart surfaces stay strongly contextual
            surface_blend = 0.68 if surface in ("home_feed", "email_reengagement") else 0.42
            scores = surface_blend * ml_probs + (1.0 - surface_blend) * np.array(heur_list, dtype=np.float32)
        else:
            ml_probs = np.array(heur_list, dtype=np.float32)
            scores = ml_probs

        return [
            (candidates[i], float(scores[i]), float(heur_list[i]), feat_list[i])
            for i in range(len(candidates))
        ]

    def save(self, path: Path = MODEL_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "baseline_lr": self.baseline_lr,
            "backend_name": self.backend_name,
            "training_metrics": self.training_metrics,
            "feature_importances": self.feature_importances,
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    def load(self, path: Path = MODEL_FILE) -> bool:
        if not path.exists():
            return False
        with path.open("rb") as f:
            payload = pickle.load(f)
        self.model = payload.get("model")
        self.baseline_lr = payload.get("baseline_lr")
        self.backend_name = payload.get("backend_name", "HistGradientBoostingClassifier")
        self.training_metrics = payload.get("training_metrics", {})
        self.feature_importances = payload.get("feature_importances", {})
        return self.model is not None
