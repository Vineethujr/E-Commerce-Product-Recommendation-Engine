"""Pydantic schemas and dataclasses for the recommendation engine."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

EventType = Literal["view", "click", "wishlist", "add_to_cart", "purchase"]
SurfaceType = Literal["home_feed", "pdp_similar", "cart_cross_sell", "email_reengagement"]
ExplorationStrategy = Literal["none", "epsilon_greedy", "ucb1", "thompson"]


class Product(BaseModel):
    product_id: str
    title: str
    category: str
    subcategory: str
    brand: str
    price: float
    original_price: float
    discount_pct: float = 0.0
    rating: float = 4.2
    review_count: int = 0
    stock: int = 25
    tags: list[str] = Field(default_factory=list)
    description: str = ""
    color: str = ""
    created_days_ago: int = 30
    is_cold_item: bool = False


class UserProfile(BaseModel):
    user_id: str
    name: str
    persona: str
    preferred_categories: list[str] = Field(default_factory=list)
    avg_budget: float = 100.0
    signup_days_ago: int = 60
    is_cold_user: bool = False


class InteractionEvent(BaseModel):
    event_id: Optional[str] = None
    user_id: str
    product_id: str
    event_type: EventType
    session_id: str
    surface: Optional[SurfaceType] = None
    timestamp: float
    price: Optional[float] = None


class EventIngestRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    product_id: str = Field(..., min_length=1)
    event_type: EventType
    session_id: Optional[str] = None
    surface: Optional[SurfaceType] = None
    timestamp: Optional[float] = None


class NewProductRequest(BaseModel):
    title: str = Field(..., min_length=2)
    category: str = Field(..., min_length=2)
    subcategory: str = "General"
    brand: str = Field(..., min_length=1)
    price: float = Field(..., gt=0)
    original_price: Optional[float] = None
    rating: float = Field(default=4.5, ge=1.0, le=5.0)
    stock: int = Field(default=50, ge=0)
    tags: list[str] = Field(default_factory=list)
    description: str = ""
    color: str = "Black"


class RecommendationRequest(BaseModel):
    surface: SurfaceType = "home_feed"
    user_id: Optional[str] = None
    anchor_product_id: Optional[str] = None
    cart_product_ids: list[str] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=50)
    candidate_pool: int = Field(default=60, ge=10, le=200)
    use_ml_ranker: bool = True
    exploration_strategy: ExplorationStrategy = "thompson"
    exploration_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    cold_start_boost: float = Field(default=0.25, ge=0.0, le=1.0)
    mmr_lambda: float = Field(default=0.72, ge=0.0, le=1.0)
    max_per_brand: int = Field(default=2, ge=1, le=20)
    max_per_category: int = Field(default=4, ge=1, le=20)
    min_price: Optional[float] = Field(default=None, ge=0.0)
    max_price: Optional[float] = Field(default=None, ge=0.0)
    category_filter: Optional[str] = None
    exclude_seen: bool = False
    in_stock_only: bool = True


class ChannelScores(BaseModel):
    u2i: float = 0.0
    i2i: float = 0.0
    content: float = 0.0
    copurchase: float = 0.0
    trending: float = 0.0
    popularity: float = 0.0
    heuristic_score: float = 0.0
    ml_score: float = 0.0
    exploration_bonus: float = 0.0
    cold_start_bonus: float = 0.0
    final_score: float = 0.0


class RecommendedItem(BaseModel):
    rank: int
    product: Product
    score: float
    channels: list[str]
    primary_reason: str
    is_exploration: bool = False
    is_cold_item: bool = False
    scores: ChannelScores
    features: dict[str, float] = Field(default_factory=dict)


class PipelineTelemetry(BaseModel):
    latency_ms: float
    stage_timings_ms: dict[str, float]
    candidate_counts: dict[str, int]
    total_candidates: int
    returned_count: int
    is_cold_user: bool
    user_event_count: int
    cold_items_surfaced: int
    exploration_slots: int
    cache_hit: bool
    intra_list_diversity: float
    unique_categories: int
    unique_brands: int
    ranker_backend: str


class RecommendationResponse(BaseModel):
    request_id: str
    surface: SurfaceType
    user_id: Optional[str] = None
    anchor_product_id: Optional[str] = None
    cart_product_ids: list[str] = Field(default_factory=list)
    items: list[RecommendedItem]
    telemetry: PipelineTelemetry
