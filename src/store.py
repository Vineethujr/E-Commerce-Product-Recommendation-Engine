"""Persistent catalog & event store with O(1) in-memory lookup indices."""
from __future__ import annotations

import json
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Optional

from src.config import (
    BANDIT_REWARDS,
    COLD_ITEM_MAX_EVENTS,
    COLD_USER_MAX_EVENTS,
    DATA_DIR,
    EVENTS_FILE,
    PRODUCTS_FILE,
    USERS_FILE,
)
from src.data_gen import generate_and_save_dataset
from src.dsa import BetaBanditStore, CoOccurrenceGraph, InvertedIndex, PrefixTrie
from src.models import EventType, InteractionEvent, NewProductRequest, Product, SurfaceType, UserProfile


class EventStore:
    """Thread-safe store maintaining catalog, users, event logs, and live DSA indices."""

    def __init__(self, data_dir: Path = DATA_DIR, auto_seed: bool = True) -> None:
        self.data_dir = Path(data_dir)
        self.products_path = self.data_dir / PRODUCTS_FILE.name
        self.users_path = self.data_dir / USERS_FILE.name
        self.events_path = self.data_dir / EVENTS_FILE.name
        self._lock = threading.RLock()

        self.products: dict[str, Product] = {}
        self.product_ids: list[str] = []
        self.users: dict[str, UserProfile] = {}
        self.events: list[InteractionEvent] = []

        # Fast indices
        self.inverted_index = InvertedIndex()
        self.prefix_trie = PrefixTrie()
        self.copurchase_graph = CoOccurrenceGraph()
        self.bandit = BetaBanditStore()

        # Per-user and per-item stats
        self.user_events: dict[str, list[InteractionEvent]] = defaultdict(list)
        self.user_seen_items: dict[str, set[str]] = defaultdict(set)
        self.user_purchased_items: dict[str, set[str]] = defaultdict(set)
        self.user_category_counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.user_brand_counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.user_price_sum: dict[str, float] = defaultdict(float)
        self.user_price_cnt: dict[str, int] = defaultdict(int)
        self.item_event_counts: dict[str, int] = defaultdict(int)
        self.item_type_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.session_items: dict[str, list[tuple[str, EventType]]] = defaultdict(list)
        self.recent_events_count: dict[str, int] = defaultdict(int)

        if auto_seed:
            self.load_or_seed()

    def load_or_seed(self, force_reseed: bool = False) -> None:
        with self._lock:
            products, users, events = generate_and_save_dataset(
                force=force_reseed, data_dir=self.data_dir
            )
            self._rebuild_from_records(products, users, events)

    def _rebuild_from_records(
        self,
        products: list[Product],
        users: list[UserProfile],
        events: list[InteractionEvent],
    ) -> None:
        self.products = {p.product_id: p for p in products}
        self.product_ids = [p.product_id for p in products]
        self.users = {u.user_id: u for u in users}
        self.events = []

        self.inverted_index = InvertedIndex()
        self.prefix_trie = PrefixTrie()
        self.copurchase_graph = CoOccurrenceGraph()
        self.bandit = BetaBanditStore()

        self.user_events = defaultdict(list)
        self.user_seen_items = defaultdict(set)
        self.user_purchased_items = defaultdict(set)
        self.user_category_counts = defaultdict(lambda: defaultdict(float))
        self.user_brand_counts = defaultdict(lambda: defaultdict(float))
        self.user_price_sum = defaultdict(float)
        self.user_price_cnt = defaultdict(int)
        self.item_event_counts = defaultdict(int)
        self.item_type_counts = defaultdict(lambda: defaultdict(int))
        self.session_items = defaultdict(list)
        self.recent_events_count = defaultdict(int)

        for p in products:
            self._index_product(p)

        cutoff = (events[-1].timestamp if events else time.time()) - 7.0 * 86400.0
        for ev in events:
            self._apply_event_in_memory(ev, recent_cutoff=cutoff)

    def _index_product(self, p: Product) -> None:
        fields = [p.title, p.category, p.subcategory, p.brand, p.color, " ".join(p.tags)]
        self.inverted_index.add_document(p.product_id, fields)
        for field in fields:
            self.prefix_trie.insert(field, p.product_id)

    def _apply_event_in_memory(self, ev: InteractionEvent, recent_cutoff: float) -> None:
        self.events.append(ev)
        self.user_events[ev.user_id].append(ev)
        self.user_seen_items[ev.user_id].add(ev.product_id)
        self.item_event_counts[ev.product_id] += 1
        self.item_type_counts[ev.product_id][ev.event_type] += 1

        if ev.event_type == "purchase":
            self.user_purchased_items[ev.user_id].add(ev.product_id)

        if ev.timestamp >= recent_cutoff:
            self.recent_events_count[ev.product_id] += 1

        product = self.products.get(ev.product_id)
        if product is not None:
            w = {"view": 1.0, "click": 2.0, "wishlist": 3.0, "add_to_cart": 4.0, "purchase": 6.0}[ev.event_type]
            self.user_category_counts[ev.user_id][product.category] += w
            self.user_brand_counts[ev.user_id][product.brand] += w
            self.user_price_sum[ev.user_id] += product.price * w
            self.user_price_cnt[ev.user_id] += int(w)

        # Update co-occurrence graph using items already seen in this session
        edge_w_map = {"view": 0.4, "click": 1.0, "wishlist": 1.4, "add_to_cart": 2.5, "purchase": 4.0}
        w_cur = edge_w_map[ev.event_type]
        for prev_id, prev_type in self.session_items[ev.session_id]:
            if prev_id != ev.product_id:
                pair_w = w_cur + edge_w_map[prev_type]
                self.copurchase_graph.record_pair(prev_id, ev.product_id, weight=pair_w * 0.5)
        self.session_items[ev.session_id].append((ev.product_id, ev.event_type))

        # Update bandit posterior with implicit reward
        reward = BANDIT_REWARDS.get(ev.event_type, 0.1)
        self.bandit.record(ev.product_id, reward)

    def ingest_event(
        self,
        user_id: str,
        product_id: str,
        event_type: EventType,
        session_id: Optional[str] = None,
        surface: Optional[SurfaceType] = None,
        timestamp: Optional[float] = None,
    ) -> InteractionEvent:
        with self._lock:
            if product_id not in self.products:
                raise KeyError(f"Unknown product_id: {product_id}")
            if user_id not in self.users:
                # Dynamically register cold-start user on first live event
                self.users[user_id] = UserProfile(
                    user_id=user_id,
                    name=f"Visitor {user_id}",
                    persona="New Visitor",
                    preferred_categories=[],
                    avg_budget=self.products[product_id].price,
                    signup_days_ago=0,
                    is_cold_user=True,
                )
                self._persist_users()

            ev = InteractionEvent(
                event_id=f"E-{uuid.uuid4().hex[:10]}",
                user_id=user_id,
                product_id=product_id,
                event_type=event_type,
                session_id=session_id or f"LIVE-{user_id}",
                surface=surface,
                timestamp=round(timestamp if timestamp is not None else time.time(), 2),
                price=self.products[product_id].price,
            )
            cutoff = ev.timestamp - 7.0 * 86400.0
            self._apply_event_in_memory(ev, recent_cutoff=cutoff)

            # Persist append-only log
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev.model_dump()) + "\n")

            # Recompute cold-start flag live
            if len(self.user_events[user_id]) > COLD_USER_MAX_EVENTS:
                self.users[user_id].is_cold_user = False
            if self.item_event_counts[product_id] > COLD_ITEM_MAX_EVENTS:
                self.products[product_id].is_cold_item = False
            return ev

    def add_product(self, req: NewProductRequest) -> Product:
        """Insert a brand-new cold-start item into the live catalog."""
        with self._lock:
            next_num = len(self.product_ids) + 1
            pid = f"P{next_num:04d}"
            while pid in self.products:
                next_num += 1
                pid = f"P{next_num:04d}"
            orig = req.original_price if req.original_price and req.original_price >= req.price else req.price
            disc = round((1.0 - req.price / orig) * 100.0, 1) if orig > req.price else 0.0
            product = Product(
                product_id=pid,
                title=req.title,
                category=req.category,
                subcategory=req.subcategory,
                brand=req.brand,
                price=round(req.price, 2),
                original_price=round(orig, 2),
                discount_pct=disc,
                rating=req.rating,
                review_count=0,
                stock=req.stock,
                tags=req.tags or [req.category.lower(), req.brand.lower()],
                description=req.description or f"{req.title} by {req.brand} in {req.category}.",
                color=req.color,
                created_days_ago=0,
                is_cold_item=True,
            )
            self.products[pid] = product
            self.product_ids.append(pid)
            self._index_product(product)
            self._persist_products()
            return product

    def _persist_products(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        ordered = [self.products[pid].model_dump() for pid in self.product_ids]
        self.products_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")

    def _persist_users(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        ordered = [u.model_dump() for u in self.users.values()]
        self.users_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")

    def is_cold_user(self, user_id: Optional[str]) -> bool:
        if not user_id or user_id not in self.users:
            return True
        return len(self.user_events.get(user_id, [])) <= COLD_USER_MAX_EVENTS

    def is_cold_item(self, product_id: str) -> bool:
        p = self.products.get(product_id)
        if p and p.is_cold_item:
            return self.item_event_counts.get(product_id, 0) <= COLD_ITEM_MAX_EVENTS
        return self.item_event_counts.get(product_id, 0) <= COLD_ITEM_MAX_EVENTS

    def user_avg_price(self, user_id: Optional[str]) -> float:
        if not user_id:
            return 10000.0
        cnt = self.user_price_cnt.get(user_id, 0)
        if cnt == 0:
            user = self.users.get(user_id)
            return user.avg_budget if user else 10000.0
        return self.user_price_sum[user_id] / cnt

    def user_category_affinity(self, user_id: Optional[str], category: str) -> float:
        if not user_id:
            return 0.0
        counts = self.user_category_counts.get(user_id)
        if not counts:
            return 0.0
        total = sum(counts.values())
        return counts.get(category, 0.0) / max(total, 1e-9)

    def user_brand_affinity(self, user_id: Optional[str], brand: str) -> float:
        if not user_id:
            return 0.0
        counts = self.user_brand_counts.get(user_id)
        if not counts:
            return 0.0
        total = sum(counts.values())
        return counts.get(brand, 0.0) / max(total, 1e-9)

    def search_products(
        self,
        query: str = "",
        category: Optional[str] = None,
        limit: int = 40,
    ) -> list[Product]:
        with self._lock:
            if query.strip():
                ids = self.prefix_trie.search_prefix(query, limit=limit * 2)
                if not ids:
                    ids = sorted(self.inverted_index.query_or(InvertedIndex.tokenize(query)))
                prods = [self.products[pid] for pid in ids if pid in self.products]
            else:
                prods = list(self.products.values())

            if category and category.lower() != "all":
                prods = [p for p in prods if p.category.lower() == category.lower()]

            prods.sort(key=lambda p: (-self.item_event_counts.get(p.product_id, 0), -p.rating))
            return prods[:limit]

    def categories(self) -> list[str]:
        return sorted({p.category for p in self.products.values()})

    def stats(self) -> dict:
        cold_users = sum(1 for uid in self.users if self.is_cold_user(uid))
        cold_items = sum(1 for pid in self.product_ids if self.is_cold_item(pid))
        type_totals: dict[str, int] = defaultdict(int)
        for ev in self.events:
            type_totals[ev.event_type] += 1
        return {
            "num_products": len(self.products),
            "num_users": len(self.users),
            "num_events": len(self.events),
            "num_sessions": len(self.session_items),
            "num_categories": len(self.categories()),
            "cold_users": cold_users,
            "cold_items": cold_items,
            "event_breakdown": dict(type_totals),
            "inverted_index_vocab": self.inverted_index.vocab_size,
            "copurchase_nodes": self.copurchase_graph.num_nodes,
            "copurchase_edges": self.copurchase_graph.num_edges,
        }
