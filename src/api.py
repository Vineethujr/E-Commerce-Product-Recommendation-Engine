"""ASGI HTTP API serving the real-time E-Commerce Recommendation Engine & dashboard.

Built directly on Starlette + Pydantic so it runs cleanly with Starlette 1.x
and Uvicorn with zero framework compatibility friction.
"""
from __future__ import annotations

from typing import Optional

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.config import STATIC_DIR
from src.engine import RecommendationEngine
from src.models import (
    EventIngestRequest,
    NewProductRequest,
    RecommendationRequest,
)

# Lazily initialized singleton engine
_engine: Optional[RecommendationEngine] = None


def get_engine() -> RecommendationEngine:
    global _engine
    if _engine is None:
        _engine = RecommendationEngine()
    return _engine


def _parse_int(value: Optional[str], default: int, lo: int, hi: int) -> int:
    try:
        n = int(value) if value is not None else default
    except ValueError:
        n = default
    return max(lo, min(hi, n))


async def health(request: Request) -> JSONResponse:
    return JSONResponse(get_engine().health_summary())


async def list_products(request: Request) -> JSONResponse:
    eng = get_engine()
    q = request.query_params.get("q", "")
    category = request.query_params.get("category")
    limit = _parse_int(request.query_params.get("limit"), default=60, lo=1, hi=300)
    items = eng.store.search_products(query=q, category=category, limit=limit)
    return JSONResponse(
        {
            "categories": eng.store.categories(),
            "total": len(eng.store.products),
            "items": [
                {
                    **p.model_dump(),
                    "event_count": eng.store.item_event_counts.get(p.product_id, 0),
                    "is_cold_item": eng.store.is_cold_item(p.product_id),
                }
                for p in items
            ],
        }
    )


async def create_cold_product(request: Request) -> JSONResponse:
    eng = get_engine()
    try:
        payload = await request.json()
        req = NewProductRequest(**payload)
    except (ValueError, ValidationError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=422)
    product = eng.add_cold_product(req)
    return JSONResponse(
        {
            "product": product.model_dump(),
            "message": "Cold-start product indexed into catalog & TF-IDF content matrix.",
        }
    )


async def list_users(request: Request) -> JSONResponse:
    eng = get_engine()
    limit = _parse_int(request.query_params.get("limit"), default=60, lo=1, hi=300)
    cold = [u for u in eng.store.users.values() if eng.store.is_cold_user(u.user_id)]
    warm = [u for u in eng.store.users.values() if not eng.store.is_cold_user(u.user_id)]
    warm.sort(key=lambda u: -len(eng.store.user_events.get(u.user_id, [])))

    selected = warm[: max(1, limit - min(8, len(cold)))] + cold[: min(8, len(cold))]
    return JSONResponse(
        {
            "total": len(eng.store.users),
            "items": [
                {
                    **u.model_dump(),
                    "event_count": len(eng.store.user_events.get(u.user_id, [])),
                    "is_cold_user": eng.store.is_cold_user(u.user_id),
                    "avg_spend": round(eng.store.user_avg_price(u.user_id), 2),
                    "top_categories": [
                        cat
                        for cat, _ in sorted(
                            eng.store.user_category_counts.get(u.user_id, {}).items(),
                            key=lambda kv: -kv[1],
                        )[:3]
                    ],
                }
                for u in selected
            ],
        }
    )


async def user_history(request: Request) -> JSONResponse:
    eng = get_engine()
    user_id = request.path_params["user_id"]
    limit = _parse_int(request.query_params.get("limit"), default=25, lo=1, hi=100)
    if user_id not in eng.store.users:
        return JSONResponse({"detail": "User not found"}, status_code=404)
    evs = eng.store.user_events.get(user_id, [])[-limit:]
    evs_rev = list(reversed(evs))
    return JSONResponse(
        {
            "user": eng.store.users[user_id].model_dump(),
            "is_cold_user": eng.store.is_cold_user(user_id),
            "total_events": len(eng.store.user_events.get(user_id, [])),
            "events": [
                {
                    **e.model_dump(),
                    "product_title": eng.store.products[e.product_id].title
                    if e.product_id in eng.store.products
                    else e.product_id,
                    "category": eng.store.products[e.product_id].category
                    if e.product_id in eng.store.products
                    else "",
                }
                for e in evs_rev
            ],
        }
    )


async def ingest_event(request: Request) -> JSONResponse:
    eng = get_engine()
    try:
        payload = await request.json()
        req = EventIngestRequest(**payload)
    except (ValueError, ValidationError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=422)
    try:
        result = eng.ingest_event(req)
    except KeyError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=404)
    return JSONResponse(result)


async def recommend(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        req = RecommendationRequest(**payload)
    except (ValueError, ValidationError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=422)
    resp = get_engine().recommend(req)
    return JSONResponse(resp.model_dump())


async def get_metrics(request: Request) -> JSONResponse:
    eng = get_engine()
    if not eng.metrics_report:
        return JSONResponse(eng.train_and_evaluate())
    return JSONResponse(eng.metrics_report)


async def retrain(request: Request) -> JSONResponse:
    top_k = _parse_int(request.query_params.get("top_k"), default=10, lo=3, hi=25)
    eng = get_engine()
    eng.rebuild_index()
    return JSONResponse(eng.train_and_evaluate(top_k=top_k))


async def root(request: Request):
    index_html = STATIC_DIR / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html))
    return JSONResponse({"message": "E-Commerce Product Recommendation Engine API running."})


routes = [
    Route("/", endpoint=root, methods=["GET"]),
    Route("/api/health", endpoint=health, methods=["GET"]),
    Route("/api/products", endpoint=list_products, methods=["GET"]),
    Route("/api/products", endpoint=create_cold_product, methods=["POST"]),
    Route("/api/users", endpoint=list_users, methods=["GET"]),
    Route("/api/users/{user_id}/history", endpoint=user_history, methods=["GET"]),
    Route("/api/events", endpoint=ingest_event, methods=["POST"]),
    Route("/api/recommend", endpoint=recommend, methods=["POST"]),
    Route("/api/metrics", endpoint=get_metrics, methods=["GET"]),
    Route("/api/train", endpoint=retrain, methods=["POST"]),
]
if STATIC_DIR.exists():
    routes.append(Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"))

class _NoCacheStaticMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
        return response


app = Starlette(
    routes=routes,
    middleware=[
        Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]),
        Middleware(_NoCacheStaticMiddleware),
    ],
)
