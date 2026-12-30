"""Core Data Structures and Algorithms backing the recommendation engine.

Explicit DSA implementations chosen for low-latency retrieval and serving:
- TopKMinHeap: O(N log K) bounded selection for candidate retrieval & ranking
- InvertedIndex: O(posting list) attribute/tag/category lookup & filtering
- PrefixTrie: O(L) prefix autocomplete for instant catalog search
- LRUCache: O(1) doubly-linked-list + hash-map recommendation cache with TTL
- CoOccurrenceGraph: Weighted adjacency-map graph for cart cross-sell & session co-events
- BetaBanditStore: Thompson Sampling / UCB1 posterior tracking per item
"""
from __future__ import annotations

import heapq
import math
import time
from collections import OrderedDict, defaultdict
from typing import Any, Callable, Generic, Iterable, Optional, TypeVar

T = TypeVar("T")


class TopKMinHeap(Generic[T]):
    """Bounded min-heap returning the highest-scoring K items in O(N log K)."""

    def __init__(self, k: int) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self._heap: list[tuple[float, int, T]] = []
        self._seq = 0

    def push(self, score: float, item: T) -> None:
        entry = (float(score), self._seq, item)
        self._seq += 1
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, entry)
        elif score > self._heap[0][0]:
            heapq.heapreplace(self._heap, entry)

    def push_many(self, pairs: Iterable[tuple[float, T]]) -> None:
        for score, item in pairs:
            self.push(score, item)

    def top_k(self) -> list[tuple[float, T]]:
        """Return items sorted by descending score."""
        ordered = sorted(self._heap, key=lambda x: (-x[0], x[1]))
        return [(score, item) for score, _, item in ordered]

    def __len__(self) -> int:
        return len(self._heap)


class InvertedIndex:
    """Inverted index mapping normalized tokens (category, brand, tags, title words) -> item IDs."""

    def __init__(self) -> None:
        self._postings: dict[str, set[str]] = defaultdict(set)
        self._item_tokens: dict[str, set[str]] = {}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        cleaned = []
        for ch in text.lower():
            cleaned.append(ch if ch.isalnum() else " ")
        return [tok for tok in "".join(cleaned).split() if len(tok) >= 2]

    def add_document(self, item_id: str, fields: Iterable[str]) -> None:
        if item_id in self._item_tokens:
            self.remove_document(item_id)
        tokens: set[str] = set()
        for field in fields:
            if not field:
                continue
            tokens.update(self.tokenize(field))
        self._item_tokens[item_id] = tokens
        for tok in tokens:
            self._postings[tok].add(item_id)

    def remove_document(self, item_id: str) -> None:
        old = self._item_tokens.pop(item_id, None)
        if not old:
            return
        for tok in old:
            posting = self._postings.get(tok)
            if posting is not None:
                posting.discard(item_id)
                if not posting:
                    del self._postings[tok]

    def lookup(self, token: str) -> set[str]:
        return set(self._postings.get(token.lower(), set()))

    def query_and(self, tokens: Iterable[str]) -> set[str]:
        """Intersect posting lists smallest-first for minimal work."""
        sets = [self._postings.get(t.lower(), set()) for t in tokens if t]
        if not sets:
            return set()
        sets.sort(key=len)
        result = set(sets[0])
        for s in sets[1:]:
            result &= s
            if not result:
                break
        return result

    def query_or(self, tokens: Iterable[str]) -> set[str]:
        result: set[str] = set()
        for t in tokens:
            if t:
                result |= self._postings.get(t.lower(), set())
        return result

    @property
    def vocab_size(self) -> int:
        return len(self._postings)


class _TrieNode:
    __slots__ = ("children", "item_ids")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.item_ids: set[str] = set()


class PrefixTrie:
    """Trie for O(L) prefix autocomplete across product titles, brands, and categories."""

    def __init__(self) -> None:
        self._root = _TrieNode()

    def insert(self, term: str, item_id: str) -> None:
        for token in InvertedIndex.tokenize(term):
            node = self._root
            for ch in token:
                nxt = node.children.get(ch)
                if nxt is None:
                    nxt = _TrieNode()
                    node.children[ch] = nxt
                node = nxt
                node.item_ids.add(item_id)

    def search_prefix(self, prefix: str, limit: int = 20) -> list[str]:
        tokens = InvertedIndex.tokenize(prefix)
        if not tokens:
            return []
        matches: Optional[set[str]] = None
        for token in tokens:
            node = self._root
            found = True
            for ch in token:
                node = node.children.get(ch)
                if node is None:
                    found = False
                    break
            if not found or node is None:
                return []
            if matches is None:
                matches = set(node.item_ids)
            else:
                matches &= node.item_ids
            if not matches:
                return []
        return sorted(matches)[:limit]


class LRUCache(Generic[T]):
    """O(1) LRU cache with TTL expiry using OrderedDict (doubly-linked hash map)."""

    def __init__(self, capacity: int = 256, ttl_seconds: float = 30.0) -> None:
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, T]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[T]:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        ts, value = entry
        if (time.monotonic() - ts) > self.ttl_seconds:
            del self._store[key]
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key: str, value: T) -> None:
        if self.capacity <= 0:
            return
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (time.monotonic(), value)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)

    def invalidate_all(self) -> None:
        self._store.clear()

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "size": len(self._store),
            "capacity": self.capacity,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
        }


class CoOccurrenceGraph:
    """Weighted undirected adjacency graph capturing session co-views and co-purchases."""

    def __init__(self) -> None:
        self._adj: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._degree: dict[str, float] = defaultdict(float)

    def clear(self) -> None:
        self._adj.clear()
        self._degree.clear()

    def record_pair(self, item_a: str, item_b: str, weight: float = 1.0) -> None:
        if item_a == item_b or weight <= 0:
            return
        self._adj[item_a][item_b] += weight
        self._adj[item_b][item_a] += weight
        self._degree[item_a] += weight
        self._degree[item_b] += weight

    def neighbors(
        self,
        item_id: str,
        k: int = 20,
        normalize: bool = True,
        exclude: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        nbrs = self._adj.get(item_id)
        if not nbrs:
            return []
        deg_a = self._degree.get(item_id, 1.0)
        heap: TopKMinHeap[str] = TopKMinHeap(k)
        for other_id, w in nbrs.items():
            if exclude and other_id in exclude:
                continue
            if normalize:
                # Cosine-normalized edge weight dampens popularity hubs
                deg_b = self._degree.get(other_id, 1.0)
                score = w / math.sqrt(max(deg_a * deg_b, 1e-9))
            else:
                score = w
            heap.push(score, other_id)
        return [(item_id, score) for score, item_id in heap.top_k()]

    def multi_seed_neighbors(
        self,
        seed_ids: Iterable[str],
        k: int = 30,
        exclude: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        seed_set = set(seed_ids)
        blocked = set(seed_set)
        if exclude:
            blocked |= exclude
        agg: dict[str, float] = defaultdict(float)
        for sid in seed_set:
            for nbr, score in self.neighbors(sid, k=k * 2, normalize=True, exclude=blocked):
                agg[nbr] += score
        if not agg:
            return []
        heap: TopKMinHeap[str] = TopKMinHeap(k)
        inv_sqrt = 1.0 / math.sqrt(max(len(seed_set), 1))
        for item_id, score in agg.items():
            heap.push(score * inv_sqrt, item_id)
        return [(item_id, score) for score, item_id in heap.top_k()]

    @property
    def num_nodes(self) -> int:
        return len(self._adj)

    @property
    def num_edges(self) -> int:
        return sum(len(nbrs) for nbrs in self._adj.values()) // 2


def mmr_rerank(
    items: list[tuple[str, float]],
    similarity_fn: Callable[[str, str], float],
    top_k: int,
    mmr_lambda: float = 0.72,
    category_fn: Optional[Callable[[str], str]] = None,
    brand_fn: Optional[Callable[[str], str]] = None,
    max_per_category: int = 4,
    max_per_brand: int = 2,
) -> list[tuple[str, float]]:
    """Maximal Marginal Relevance greedy selection with category/brand caps.

    Balances relevance (mmr_lambda) against redundancy (1 - mmr_lambda):
        MMR(i) = lambda * rel_norm(i) - (1 - lambda) * max_{j in S} sim(i, j)
    """
    if not items or top_k <= 0:
        return []
    scores = [s for _, s in items]
    s_min, s_max = min(scores), max(scores)
    span = max(s_max - s_min, 1e-9)

    remaining = [(item_id, score, (score - s_min) / span) for item_id, score in items]
    selected: list[tuple[str, float]] = []
    deferred: list[tuple[str, float]] = []
    cat_counts: dict[str, int] = defaultdict(int)
    brand_counts: dict[str, int] = defaultdict(int)

    while remaining and len(selected) < top_k:
        best_idx = -1
        best_mmr = -1e18
        for idx, (cand_id, raw_score, norm_rel) in enumerate(remaining):
            cat = category_fn(cand_id) if category_fn else ""
            brand = brand_fn(cand_id) if brand_fn else ""
            if category_fn and cat_counts[cat] >= max_per_category:
                continue
            if brand_fn and brand_counts[brand] >= max_per_brand:
                continue
            if not selected:
                mmr_val = norm_rel
            else:
                max_sim = max(similarity_fn(cand_id, sel_id) for sel_id, _ in selected)
                mmr_val = mmr_lambda * norm_rel - (1.0 - mmr_lambda) * max_sim
            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_idx = idx

        if best_idx == -1:
            # Relax diversity caps only if we still need items to reach top_k
            for cand_id, raw_score, _ in remaining:
                deferred.append((cand_id, raw_score))
            break

        chosen_id, chosen_score, _ = remaining.pop(best_idx)
        selected.append((chosen_id, chosen_score))
        if category_fn:
            cat_counts[category_fn(chosen_id)] += 1
        if brand_fn:
            brand_counts[brand_fn(chosen_id)] += 1

    # Fill remaining slots if hard caps prevented reaching top_k
    if len(selected) < top_k and deferred:
        deferred.sort(key=lambda x: -x[1])
        for cand_id, raw_score in deferred:
            if len(selected) >= top_k:
                break
            selected.append((cand_id, raw_score))

    return selected


class BetaBanditStore:
    """Per-item Beta(alpha, beta) statistics for Thompson Sampling & UCB1 exploration."""

    def __init__(self, prior_alpha: float = 1.5, prior_beta: float = 8.5) -> None:
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self._alpha: dict[str, float] = defaultdict(lambda: prior_alpha)
        self._beta: dict[str, float] = defaultdict(lambda: prior_beta)
        self._pulls: dict[str, int] = defaultdict(int)
        self.total_pulls = 0

    def record(self, item_id: str, reward: float) -> None:
        r = max(0.0, min(1.0, float(reward)))
        self._alpha[item_id] += r
        self._beta[item_id] += 1.0 - r
        self._pulls[item_id] += 1
        self.total_pulls += 1

    def record_impression(self, item_id: str) -> None:
        self._beta[item_id] += 0.25
        self._pulls[item_id] += 1
        self.total_pulls += 1

    def mean_ctr(self, item_id: str) -> float:
        a = self._alpha[item_id]
        b = self._beta[item_id]
        return a / (a + b)

    def ucb1_bonus(self, item_id: str, c: float = 0.22) -> float:
        pulls = self._pulls[item_id]
        total = max(self.total_pulls, 2)
        return c * math.sqrt(math.log(total) / (pulls + 1.0))

    def thompson_bonus(self, item_id: str, rng: Any) -> float:
        a = self._alpha[item_id]
        b = self._beta[item_id]
        sample = float(rng.beta(a, b))
        mean = a / (a + b)
        # Positive optimistic bonus above posterior mean for exploration
        return max(0.0, sample - mean * 0.5)

    def item_stats(self, item_id: str) -> dict[str, float]:
        a = self._alpha[item_id]
        b = self._beta[item_id]
        return {
            "alpha": round(a, 2),
            "beta": round(b, 2),
            "pulls": int(self._pulls[item_id]),
            "est_reward": round(a / (a + b), 4),
        }

    def snapshot(self, top_n: int = 12) -> list[dict[str, Any]]:
        rows = []
        for item_id, pulls in self._pulls.items():
            a = self._alpha[item_id]
            b = self._beta[item_id]
            rows.append(
                {
                    "product_id": item_id,
                    "pulls": pulls,
                    "alpha": round(a, 2),
                    "beta": round(b, 2),
                    "est_reward": round(a / (a + b), 4),
                }
            )
        rows.sort(key=lambda r: (-r["pulls"], -r["est_reward"]))
        return rows[:top_n]
