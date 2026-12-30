"""Unit tests for core Data Structures and Algorithms."""
from __future__ import annotations

import numpy as np

from src.dsa import (
    BetaBanditStore,
    CoOccurrenceGraph,
    InvertedIndex,
    LRUCache,
    PrefixTrie,
    TopKMinHeap,
    mmr_rerank,
)


def test_topk_min_heap_returns_descending_top_k() -> None:
    heap: TopKMinHeap[str] = TopKMinHeap(3)
    for score, name in [(0.1, "a"), (0.9, "b"), (0.5, "c"), (0.7, "d"), (0.2, "e")]:
        heap.push(score, name)
    res = heap.top_k()
    assert [name for _, name in res] == ["b", "d", "c"]
    assert [score for score, _ in res] == [0.9, 0.7, 0.5]


def test_inverted_index_and_or_queries() -> None:
    idx = InvertedIndex()
    idx.add_document("P1", ["Wireless ANC Headphones", "Audio", "Sonora"])
    idx.add_document("P2", ["Bluetooth Speaker", "Audio", "Klang"])
    idx.add_document("P3", ["Wireless Esports Mouse", "Gaming", "HyperGrid"])

    assert idx.query_and(["wireless", "audio"]) == {"P1"}
    assert idx.query_or(["audio", "gaming"]) == {"P1", "P2", "P3"}

    idx.remove_document("P1")
    assert idx.query_and(["wireless", "audio"]) == set()


def test_prefix_trie_autocomplete() -> None:
    trie = PrefixTrie()
    trie.insert("Sonora Wireless Headphones", "P1")
    trie.insert("Sonos Compact Soundbar", "P2")
    trie.insert("Kestrel Travel Backpack", "P3")

    assert trie.search_prefix("son") == ["P1", "P2"]
    assert trie.search_prefix("sonor") == ["P1"]
    assert trie.search_prefix("sonos") == ["P2"]
    assert trie.search_prefix("son head") == ["P1"]
    assert trie.search_prefix("zzz") == []


def test_lru_cache_eviction_and_hit_rate() -> None:
    cache: LRUCache[str] = LRUCache(capacity=2, ttl_seconds=60.0)
    cache.put("a", "1")
    cache.put("b", "2")
    assert cache.get("a") == "1"  # refreshes 'a'
    cache.put("c", "3")  # evicts 'b'
    assert cache.get("b") is None
    assert cache.get("a") == "1"
    assert cache.stats()["size"] == 2
    assert cache.stats()["hits"] == 2


def test_copurchase_graph_neighbors() -> None:
    g = CoOccurrenceGraph()
    g.record_pair("cam", "tripod", weight=5.0)
    g.record_pair("cam", "sd_card", weight=3.0)
    g.record_pair("laptop", "sleeve", weight=4.0)

    nbrs = g.neighbors("cam", k=2)
    assert len(nbrs) == 2
    assert nbrs[0][0] == "tripod"
    assert g.multi_seed_neighbors(["cam", "laptop"], k=3)[0][0] in {"tripod", "sleeve", "sd_card"}


def test_mmr_rerank_enforces_diversity_caps() -> None:
    items = [("a1", 1.0), ("a2", 0.99), ("a3", 0.98), ("b1", 0.90), ("c1", 0.85)]
    cats = {"a1": "Audio", "a2": "Audio", "a3": "Audio", "b1": "Travel", "c1": "Gaming"}
    brands = {"a1": "S1", "a2": "S1", "a3": "S2", "b1": "T1", "c1": "G1"}

    def sim(x: str, y: str) -> float:
        return 0.9 if cats[x] == cats[y] else 0.05

    out = mmr_rerank(
        items,
        similarity_fn=sim,
        top_k=3,
        mmr_lambda=0.55,
        category_fn=lambda pid: cats[pid],
        brand_fn=lambda pid: brands[pid],
        max_per_category=1,
        max_per_brand=1,
    )
    chosen_cats = [cats[pid] for pid, _ in out]
    assert len(set(chosen_cats)) == 3


def test_beta_bandit_store_updates_posterior() -> None:
    bandit = BetaBanditStore()
    before = bandit.mean_ctr("P1")
    for _ in range(5):
        bandit.record("P1", reward=1.0)
    after = bandit.mean_ctr("P1")
    assert after > before
    rng = np.random.default_rng(0)
    assert bandit.thompson_bonus("P1", rng) >= 0.0
    assert bandit.ucb1_bonus("P_NEW") > bandit.ucb1_bonus("P1")
