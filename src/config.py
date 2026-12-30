"""Configuration constants for the recommendation engine."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"

PRODUCTS_FILE = DATA_DIR / "products.json"
EVENTS_FILE = DATA_DIR / "events.jsonl"
USERS_FILE = DATA_DIR / "users.json"
MODEL_FILE = ARTIFACTS_DIR / "ranker_model.pkl"
METRICS_FILE = ARTIFACTS_DIR / "metrics.json"

# Implicit feedback event weights for interaction matrix construction
EVENT_WEIGHTS: dict[str, float] = {
    "view": 1.0,
    "click": 2.0,
    "wishlist": 3.0,
    "add_to_cart": 4.5,
    "purchase": 7.0,
}

# Positive reward mapping for multi-armed bandit updates
BANDIT_REWARDS: dict[str, float] = {
    "impression": 0.0,
    "view": 0.15,
    "click": 0.45,
    "wishlist": 0.60,
    "add_to_cart": 0.80,
    "purchase": 1.00,
}

# Candidate generation defaults
DEFAULT_CANDIDATE_POOL = 60
DEFAULT_TOP_K = 10
SVD_COMPONENTS = 24
TIME_DECAY_HALF_LIFE_DAYS = 14.0

# Cold-start thresholds
COLD_USER_MAX_EVENTS = 3
COLD_ITEM_MAX_EVENTS = 8

# Supported e-commerce surfaces and their default channel weights
SURFACE_PROFILES: dict[str, dict[str, float]] = {
    "home_feed": {
        "u2i": 0.34,
        "i2i": 0.20,
        "content": 0.18,
        "copurchase": 0.08,
        "trending": 0.20,
    },
    "pdp_similar": {
        "u2i": 0.08,
        "i2i": 0.40,
        "content": 0.38,
        "copurchase": 0.08,
        "trending": 0.06,
    },
    "cart_cross_sell": {
        "u2i": 0.12,
        "i2i": 0.20,
        "content": 0.12,
        "copurchase": 0.46,
        "trending": 0.10,
    },
    "email_reengagement": {
        "u2i": 0.36,
        "i2i": 0.24,
        "content": 0.14,
        "copurchase": 0.06,
        "trending": 0.20,
    },
}

DEFAULT_MAX_PER_BRAND = 2
DEFAULT_MAX_PER_CATEGORY = 4
DEFAULT_MMR_LAMBDA = 0.72
DEFAULT_EXPLORATION_RATE = 0.15
DEFAULT_EXPLORATION_STRATEGY = "thompson"  # none | epsilon_greedy | ucb1 | thompson
CACHE_CAPACITY = 256
CACHE_TTL_SECONDS = 30.0
