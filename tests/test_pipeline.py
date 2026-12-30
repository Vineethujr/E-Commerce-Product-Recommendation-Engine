"""End-to-end tests for candidate generation, ML ranking, cold-start, and API serving."""
from __future__ import annotations

from pathlib import Path

from starlette.testclient import TestClient

import src.api as api_module
from src.engine import RecommendationEngine
from src.models import EventIngestRequest, NewProductRequest, RecommendationRequest


def _make_temp_engine(tmp_path: Path) -> RecommendationEngine:
    return RecommendationEngine(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        auto_train=True,
    )


def test_end_to_end_pipeline_and_cold_start(tmp_path: Path) -> None:
    engine = _make_temp_engine(tmp_path)
    assert engine.ranker.is_trained
    assert engine.metrics_report["comparison"]

    # Deterministic home feed caches on second call
    req = RecommendationRequest(
        surface="home_feed",
        user_id="U0001",
        top_k=8,
        exploration_strategy="none",
    )
    r1 = engine.recommend(req)
    r2 = engine.recommend(req)
    assert len(r1.items) == 8
    assert r1.telemetry.cache_hit is False
    assert r2.telemetry.cache_hit is True

    # PDP similar items excludes anchor
    anchor = engine.store.product_ids[0]
    pdp = engine.recommend(
        RecommendationRequest(
            surface="pdp_similar",
            anchor_product_id=anchor,
            top_k=6,
            exploration_strategy="ucb1",
        )
    )
    assert all(it.product.product_id != anchor for it in pdp.items)

    # Cart cross-sell excludes cart items
    cart_ids = engine.store.product_ids[:2]
    cart = engine.recommend(
        RecommendationRequest(
            surface="cart_cross_sell",
            user_id="U0001",
            cart_product_ids=cart_ids,
            top_k=6,
        )
    )
    assert all(it.product.product_id not in cart_ids for it in cart.items)

    # Live new cold-start product is indexed immediately
    new_prod = engine.add_cold_product(
        NewProductRequest(
            title="Auralis Quantum Spatial Headphones",
            category="Audio",
            brand="Auralis",
            price=199.0,
            tags=["wireless", "spatial-audio", "new"],
        )
    )
    assert engine.store.is_cold_item(new_prod.product_id)
    assert new_prod.product_id in engine.index.item_to_idx

    # Live event ingestion invalidates cache & updates cold user maturity
    cold_uid = "U_BRAND_NEW"
    assert engine.store.is_cold_user(cold_uid)
    for ev_type in ("view", "click", "add_to_cart", "purchase"):
        res = engine.ingest_event(
            EventIngestRequest(user_id=cold_uid, product_id=new_prod.product_id, event_type=ev_type)
        )
    assert res["is_cold_user"] is False
    assert res["user_event_count"] == 4


def test_fastapi_endpoints(tmp_path: Path) -> None:
    api_module._engine = _make_temp_engine(tmp_path)
    client = TestClient(api_module.app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/products?q=audio").status_code == 200
    assert client.get("/api/users").status_code == 200
    assert client.get("/api/metrics").status_code == 200

    rec_resp = client.post(
        "/api/recommend",
        json={"surface": "home_feed", "user_id": "U0001", "top_k": 6, "exploration_strategy": "thompson"},
    )
    assert rec_resp.status_code == 200
    data = rec_resp.json()
    assert len(data["items"]) == 6
    assert data["telemetry"]["returned_count"] == 6

    ev_resp = client.post(
        "/api/events",
        json={"user_id": "U0001", "product_id": data["items"][0]["product"]["product_id"], "event_type": "click"},
    )
    assert ev_resp.status_code == 200
    assert client.get("/api/users/U0001/history").status_code == 200
    assert client.get("/").status_code == 200
