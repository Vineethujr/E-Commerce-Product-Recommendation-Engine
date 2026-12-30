"""Synthetic e-commerce catalog, user personas, and sessionized event log generator."""
from __future__ import annotations

import json
import random
import time
import uuid
from pathlib import Path

from src.config import DATA_DIR, EVENTS_FILE, PRODUCTS_FILE, USERS_FILE
from src.models import InteractionEvent, Product, UserProfile

# Realistic product templates: category -> (brands, subcategories, base_items, price_range, tags)
CATALOG_BLUEPRINTS: dict[str, dict] = {
    "Audio": {
        "brands": ["Sonora", "Klang", "VeloSound", "Auralis", "PulseWave", "NordicTone"],
        "subcategories": ["Headphones", "Earbuds", "Speakers", "Soundbars"],
        "adjectives": ["Studio", "Pro", "Acoustic", "Wireless", "Adaptive", "Travel"],
        "nouns": ["ANC Headphones", "Open-Back Headphones", "True Wireless Earbuds", "Bluetooth Speaker", "Reference Monitors", "Compact Soundbar"],
        "price_range": (2499.0, 34999.0),
        "tags": ["wireless", "bluetooth", "noise-cancelling", "hi-res", "usb-c", "portable", "spatial-audio", "long-battery"],
    },
    "Computing": {
        "brands": ["ApexTech", "CoreLogic", "Lumen", "Zephyr", "Vertex", "KeyCraft"],
        "subcategories": ["Laptops", "Monitors", "Keyboards", "Accessories"],
        "adjectives": ["Ultra", "Creator", "Ergo", "Carbon", "Slim", "Thunderbolt"],
        "nouns": ["Ultrabook 14", "4K IPS Monitor", "Mechanical Keyboard", "USB-C Dock", "Ergonomic Mouse", "Laptop Sleeve"],
        "price_range": (1999.0, 124999.0),
        "tags": ["work-from-home", "usb-c", "ergonomic", "aluminum", "productivity", "fast-charge", "compact", "minimal"],
    },
    "Wearables": {
        "brands": ["StrideX", "ChronoFit", "VeloSense", "Aether", "PeakPulse", "Orbita"],
        "subcategories": ["Smartwatches", "Fitness Bands", "Smart Rings", "Straps"],
        "adjectives": ["Titanium", "Active", "GPS", "Solar", "Lite", "Trail"],
        "nouns": ["Fitness Smartwatch", "GPS Running Watch", "Recovery Band", "Smart Health Ring", "Silicone Band", "Sport Loop Strap"],
        "price_range": (1499.0, 44999.0),
        "tags": ["gps", "waterproof", "sleep-tracking", "heart-rate", "long-battery", "fitness", "bluetooth", "lightweight"],
    },
    "Home & Kitchen": {
        "brands": ["BrewCraft", "Hearth", "KintoLab", "NordicHome", "Solis", "AromaPro"],
        "subcategories": ["Coffee", "Cookware", "Lighting", "Small Appliances"],
        "adjectives": ["Artisan", "Matte", "Precision", "Stainless", "Ceramic", "Smart"],
        "nouns": ["Espresso Machine", "Burr Coffee Grinder", "Gooseneck Kettle", "Cast Iron Skillet", "Digital Kitchen Scale", "Desk Lamp"],
        "price_range": (1299.0, 58999.0),
        "tags": ["kitchen", "minimal", "matte-finish", "stainless", "energy-saving", "barista", "modern", "giftable"],
    },
    "Fitness": {
        "brands": ["IronPeak", "FlexForm", "AeroRun", "TerraMove", "StrideX", "CoreLab"],
        "subcategories": ["Running", "Strength", "Yoga", "Recovery"],
        "adjectives": ["Pro", "Thermal", "Grip", "Aero", "Carbon", "Deep"],
        "nouns": ["Running Shoes", "Cork Yoga Mat", "Adjustable Dumbbells", "Foam Roller", "Insulated Water Bottle", "Compression Socks"],
        "price_range": (799.0, 18999.0),
        "tags": ["fitness", "breathable", "lightweight", "durable", "recovery", "training", "eco-friendly", "outdoor"],
    },
    "Apparel": {
        "brands": ["Kestrel", "Loom&Co", "UrbanField", "Northline", "MerinoLab", "Vesper"],
        "subcategories": ["Outerwear", "Knitwear", "Basics", "Footwear"],
        "adjectives": ["Merino", "Weatherproof", "Tailored", "Relaxed", "Everyday", "Technical"],
        "nouns": ["Rain Shell Jacket", "Merino Crewneck", "Stretch Chinos", "Heavyweight Hoodie", "Canvas Sneakers", "Packable Vest"],
        "price_range": (1499.0, 22999.0),
        "tags": ["breathable", "minimal", "layering", "travel", "everyday", "sustainable", "water-resistant", "comfort"],
    },
    "Skincare": {
        "brands": ["DermaPure", "Botanica", "SoraSkin", "Clinik", "Lumina", "CalmLab"],
        "subcategories": ["Cleansers", "Serums", "Moisturizers", "SPF"],
        "adjectives": ["Hydrating", "Barrier", "Daily", "Botanical", "Gentle", "Mineral"],
        "nouns": ["Vitamin C Serum", "Ceramide Moisturizer", "Gel Cleanser", "Mineral SPF 50", "Hyaluronic Mist", "Overnight Recovery Balm"],
        "price_range": (599.0, 6999.0),
        "tags": ["fragrance-free", "vegan", "hydrating", "daily-routine", "sensitive-skin", "clean-beauty", "travel-size", "glow"],
    },
    "Cameras": {
        "brands": ["OptiCore", "Focal", "ShutterPro", "LensCraft", "Cinematic", "ApexTech"],
        "subcategories": ["Bodies", "Lenses", "Tripods", "Storage"],
        "adjectives": ["Compact", "Full-Frame", "Carbon", "Fast", "Vlog", "Stabilized"],
        "nouns": ["Mirrorless Camera", "35mm f/1.8 Lens", "Carbon Travel Tripod", "UHS-II SD Card 256GB", "Shotgun Microphone", "Camera Sling Bag"],
        "price_range": (1999.0, 159999.0),
        "tags": ["creator", "4k-video", "compact", "travel", "low-light", "stabilized", "usb-c", "professional"],
    },
    "Gaming": {
        "brands": ["HyperGrid", "NovaByte", "KeyCraft", "PulseWave", "RiftGear", "TitanPlay"],
        "subcategories": ["Peripherals", "Audio", "Displays", "Chairs"],
        "adjectives": ["Wireless", "Low-Latency", "RGB", "Esports", "Tactile", "Ultra-Light"],
        "nouns": ["Gaming Headset", "Esports Mouse", "65% Optical Keyboard", "Extended Desk Mat", "240Hz Gaming Monitor", "Pro Controller"],
        "price_range": (1199.0, 49999.0),
        "tags": ["low-latency", "wireless", "esports", "ergonomic", "pc-gaming", "console", "rgb", "lightweight"],
    },
    "Travel": {
        "brands": ["NomadPack", "Wayfarer", "Kestrel", "AeroCarry", "Strata", "Orbit"],
        "subcategories": ["Bags", "Organizers", "Power", "Comfort"],
        "adjectives": ["Carry-On", "Modular", "Waterproof", "Slim", "Magnetic", "Convertible"],
        "nouns": ["Travel Backpack 30L", "Packing Cube Set", "GaN 100W Charger", "Power Bank 20K", "Tech Organizer Pouch", "Memory Foam Neck Pillow"],
        "price_range": (999.0, 22999.0),
        "tags": ["travel", "carry-on", "water-resistant", "compact", "fast-charge", "usb-c", "durable", "minimal"],
    },
}

# Cross-category complementary pairings (drives realistic cart cross-sell & session co-events)
COMPLEMENTARY_CATEGORIES: dict[str, list[str]] = {
    "Audio": ["Travel", "Computing", "Wearables"],
    "Computing": ["Audio", "Travel", "Gaming"],
    "Wearables": ["Fitness", "Audio", "Apparel"],
    "Home & Kitchen": ["Skincare", "Apparel"],
    "Fitness": ["Wearables", "Apparel", "Skincare"],
    "Apparel": ["Travel", "Fitness", "Skincare"],
    "Skincare": ["Travel", "Home & Kitchen", "Apparel"],
    "Cameras": ["Travel", "Computing", "Audio"],
    "Gaming": ["Computing", "Audio"],
    "Travel": ["Apparel", "Audio", "Computing", "Skincare"],
}

COLORS = ["Obsidian", "Silver", "Slate", "Sand", "Forest", "Navy", "Chalk", "Graphite", "Terracotta", "Sage"]

FIRST_NAMES = [
    "Aarav", "Maya", "Liam", "Priya", "Noah", "Ananya", "Lucas", "Zoe",
    "Ethan", "Ishaan", "Chloe", "Rohan", "Sophia", "Kabir", "Elena", "Arjun",
    "Nadia", "Mateo", "Hana", "Oliver", "Meera", "Leo", "Tessa", "Vikram",
]
LAST_NAMES = [
    "Patel", "Chen", "Sharma", "Kim", "Rivera", "Nair", "Brooks", "Iyer",
    "Foster", "Menon", "Bennett", "Das", "Morales", "Kulkarni", "Hayes", "Singh",
]

PERSONA_DEFINITIONS: list[tuple[str, list[str], tuple[float, float]]] = [
    ("Tech Enthusiast", ["Computing", "Audio", "Gaming"], (6500.0, 45000.0)),
    ("Creative Filmmaker", ["Cameras", "Computing", "Audio", "Travel"], (7500.0, 60000.0)),
    ("Runner & Athlete", ["Fitness", "Wearables", "Apparel"], (3500.0, 19999.0)),
    ("Home Barista", ["Home & Kitchen", "Apparel", "Skincare"], (2999.0, 26000.0)),
    ("Frequent Traveler", ["Travel", "Apparel", "Audio", "Skincare"], (3500.0, 22000.0)),
    ("PC Gamer", ["Gaming", "Computing", "Audio"], (4999.0, 29999.0)),
    ("Minimalist Lifestyle", ["Apparel", "Home & Kitchen", "Skincare"], (3200.0, 16000.0)),
    ("Wellness Focused", ["Skincare", "Fitness", "Wearables"], (2499.0, 14999.0)),
]


def _generate_products(rng: random.Random, per_category: int = 24) -> list[Product]:
    products: list[Product] = []
    idx = 1
    for cat, bp in CATALOG_BLUEPRINTS.items():
        lo, hi = bp["price_range"]
        for i in range(per_category):
            brand = bp["brands"][i % len(bp["brands"])]
            subcat = bp["subcategories"][i % len(bp["subcategories"])]
            adj = bp["adjectives"][(i // 2 + rng.randint(0, len(bp["adjectives"]) - 1)) % len(bp["adjectives"])]
            noun = bp["nouns"][i % len(bp["nouns"])]
            edition = rng.choice(["", " V2", " MK II", " SE", " Plus", " Mini", ""])
            color = rng.choice(COLORS)
            title = f"{brand} {adj} {noun}{edition}".strip()

            base_price = float(round(rng.uniform(lo, hi) / 50.0) * 50 - 1) if hi >= 1000 else float(round(rng.uniform(lo, hi)))
            # Keep accessory nouns cheaper for realism
            if any(k in noun.lower() for k in ("sleeve", "strap", "band", "socks", "card", "pouch", "mat", "bottle", "scale")):
                base_price = float(max(499, round(rng.uniform(lo, min(hi, 6999.0)) / 50.0) * 50 - 1))

            discount_pct = rng.choice([0, 0, 0, 10, 15, 20, 25, 30])
            original_price = float(round(base_price / (1.0 - discount_pct / 100.0))) if discount_pct else base_price
            rating = round(min(5.0, max(3.4, rng.gauss(4.35, 0.35))), 1)
            tags = rng.sample(bp["tags"], k=rng.randint(3, 5))
            # Mark last 2 items of most categories as cold-start new arrivals
            is_cold = i >= (per_category - 2) and idx % 2 == 0
            created_days_ago = rng.randint(0, 6) if is_cold else rng.randint(15, 240)
            review_count = rng.randint(0, 4) if is_cold else rng.randint(18, 1250)
            stock = rng.choices([0, rng.randint(3, 12), rng.randint(15, 140)], weights=[0.04, 0.16, 0.80])[0]

            desc = (
                f"{title} in {color}. Designed for {subcat.lower()} enthusiasts "
                f"with {', '.join(tags[:3]).replace('-', ' ')} performance from {brand}."
            )
            products.append(
                Product(
                    product_id=f"P{idx:04d}",
                    title=title,
                    category=cat,
                    subcategory=subcat,
                    brand=brand,
                    price=base_price,
                    original_price=original_price,
                    discount_pct=float(discount_pct),
                    rating=rating,
                    review_count=review_count,
                    stock=stock,
                    tags=tags,
                    description=desc,
                    color=color,
                    created_days_ago=created_days_ago,
                    is_cold_item=is_cold,
                )
            )
            idx += 1
    return products


def _generate_users(rng: random.Random, count: int = 260, cold_count: int = 12) -> list[UserProfile]:
    users: list[UserProfile] = []
    for i in range(1, count + 1):
        is_cold = i > (count - cold_count)
        persona_name, cats, (b_lo, b_hi) = rng.choice(PERSONA_DEFINITIONS)
        first = rng.choice(FIRST_NAMES)
        last = rng.choice(LAST_NAMES)
        users.append(
            UserProfile(
                user_id=f"U{i:04d}",
                name=f"{first} {last}",
                persona="New Visitor" if is_cold else persona_name,
                preferred_categories=[] if is_cold else cats,
                avg_budget=round(rng.uniform(b_lo, b_hi), 2),
                signup_days_ago=rng.randint(0, 2) if is_cold else rng.randint(14, 300),
                is_cold_user=is_cold,
            )
        )
    return users


def _generate_events(
    rng: random.Random,
    products: list[Product],
    users: list[UserProfile],
    now_ts: float,
) -> list[InteractionEvent]:
    by_cat: dict[str, list[Product]] = {}
    for p in products:
        by_cat.setdefault(p.category, []).append(p)

    # Pre-assign latent popularity weights (Zipf-like, suppressing cold items)
    item_pop: dict[str, float] = {}
    for p in products:
        if p.is_cold_item:
            item_pop[p.product_id] = rng.uniform(0.05, 0.16)
        else:
            item_pop[p.product_id] = rng.lognormvariate(0.0, 0.72) * (0.6 + 0.15 * p.rating)

    def pick_from_cats(cats: list[str], budget: float) -> Product:
        pool: list[Product] = []
        weights: list[float] = []
        for c in cats:
            for prod in by_cat.get(c, []):
                if prod.stock == 0:
                    continue
                price_fit = 1.0 / (1.0 + abs(prod.price - budget) / max(budget, 3000.0) * 0.65)
                pool.append(prod)
                weights.append(max(0.01, item_pop[prod.product_id] * price_fit))
        if not pool:
            return rng.choice(products)
        return rng.choices(pool, weights=weights, k=1)[0]

    events: list[InteractionEvent] = []
    surfaces = ["home_feed", "pdp_similar", "cart_cross_sell", "email_reengagement"]
    all_cats = list(by_cat.keys())
    cold_items = [p for p in products if p.is_cold_item]

    for u in users:
        if u.is_cold_user:
            # Give a handful of cold users 0-2 events to test cold-start behavior cleanly
            n_sessions = rng.choice([0, 0, 1])
        else:
            n_sessions = rng.randint(5, 11)

        fav_cats = u.preferred_categories if u.preferred_categories else [rng.choice(all_cats)]
        comp_cats = []
        for fc in fav_cats:
            comp_cats.extend(COMPLEMENTARY_CATEGORIES.get(fc, []))
        comp_cats = list(dict.fromkeys([c for c in comp_cats if c not in fav_cats]))

        for _ in range(n_sessions):
            session_id = f"S-{uuid.uuid4().hex[:10]}"
            days_ago = rng.uniform(0.0, 2.0) if u.is_cold_user else rng.uniform(0.05, 58.0)
            session_ts = now_ts - days_ago * 86400.0
            surface = rng.choice(surfaces)

            # Anchor category for session coherence (enables realistic item-item & co-purchase signals)
            if rng.random() < 0.78:
                session_cat = rng.choice(fav_cats)
            elif comp_cats and rng.random() < 0.75:
                session_cat = rng.choice(comp_cats)
            else:
                session_cat = rng.choice(all_cats)

            # Choose anchor item + 1-4 related items
            n_items = rng.randint(1, 2) if u.is_cold_user else rng.randint(2, 5)
            session_items: list[Product] = [pick_from_cats([session_cat], u.avg_budget)]
            seen_ids = {session_items[0].product_id}

            for _step in range(n_items - 1):
                roll = rng.random()
                if roll < 0.52:
                    # Same category / similar item browsing
                    cand = pick_from_cats([session_cat], u.avg_budget)
                elif roll < 0.85:
                    # Complementary cross-sell item
                    targets = COMPLEMENTARY_CATEGORIES.get(session_cat, fav_cats)
                    cand = pick_from_cats(targets, u.avg_budget)
                else:
                    # Broad exploration across favorite categories
                    cand = pick_from_cats(fav_cats, u.avg_budget)
                if cand.product_id not in seen_ids:
                    session_items.append(cand)
                    seen_ids.add(cand.product_id)

            # Generate realistic funnel transitions per item
            offset = 0.0
            for idx_item, prod in enumerate(session_items):
                offset += rng.uniform(8.0, 65.0)
                events.append(
                    InteractionEvent(
                        event_id=f"E-{uuid.uuid4().hex[:10]}",
                        user_id=u.user_id,
                        product_id=prod.product_id,
                        event_type="view",
                        session_id=session_id,
                        surface=surface,
                        timestamp=round(session_ts + offset, 2),
                        price=prod.price,
                    )
                )
                in_fav = prod.category in fav_cats
                click_p = 0.62 if in_fav else 0.34
                if u.is_cold_user:
                    click_p = 0.35
                if rng.random() < click_p:
                    offset += rng.uniform(6.0, 40.0)
                    events.append(
                        InteractionEvent(
                            event_id=f"E-{uuid.uuid4().hex[:10]}",
                            user_id=u.user_id,
                            product_id=prod.product_id,
                            event_type="click",
                            session_id=session_id,
                            surface=surface,
                            timestamp=round(session_ts + offset, 2),
                            price=prod.price,
                        )
                    )
                    if not u.is_cold_user and rng.random() < (0.20 if in_fav else 0.08):
                        offset += rng.uniform(4.0, 20.0)
                        events.append(
                            InteractionEvent(
                                event_id=f"E-{uuid.uuid4().hex[:10]}",
                                user_id=u.user_id,
                                product_id=prod.product_id,
                                event_type="wishlist",
                                session_id=session_id,
                                surface=surface,
                                timestamp=round(session_ts + offset, 2),
                                price=prod.price,
                            )
                        )
                    atc_p = 0.42 if in_fav else 0.22
                    if not u.is_cold_user and rng.random() < atc_p:
                        offset += rng.uniform(8.0, 45.0)
                        events.append(
                            InteractionEvent(
                                event_id=f"E-{uuid.uuid4().hex[:10]}",
                                user_id=u.user_id,
                                product_id=prod.product_id,
                                event_type="add_to_cart",
                                session_id=session_id,
                                surface="cart_cross_sell" if idx_item > 0 else surface,
                                timestamp=round(session_ts + offset, 2),
                                price=prod.price,
                            )
                        )
                        if rng.random() < (0.58 if in_fav else 0.35):
                            offset += rng.uniform(12.0, 90.0)
                            events.append(
                                InteractionEvent(
                                    event_id=f"E-{uuid.uuid4().hex[:10]}",
                                    user_id=u.user_id,
                                    product_id=prod.product_id,
                                    event_type="purchase",
                                    session_id=session_id,
                                    surface="cart_cross_sell" if idx_item > 0 else surface,
                                    timestamp=round(session_ts + offset, 2),
                                    price=prod.price,
                                )
                            )

    # Give a small sprinkle of recent views to some cold items so cold-start vs warm is realistic
    warm_users = [u for u in users if not u.is_cold_user]
    for ci in cold_items:
        for _ in range(rng.randint(0, 3)):
            u = rng.choice(warm_users)
            ts = now_ts - rng.uniform(0.05, 3.0) * 86400.0
            events.append(
                InteractionEvent(
                    event_id=f"E-{uuid.uuid4().hex[:10]}",
                    user_id=u.user_id,
                    product_id=ci.product_id,
                    event_type=rng.choice(["view", "click"]),
                    session_id=f"S-{uuid.uuid4().hex[:10]}",
                    surface="home_feed",
                    timestamp=round(ts, 2),
                    price=ci.price,
                )
            )

    events.sort(key=lambda e: e.timestamp)
    return events


def generate_and_save_dataset(
    seed: int = 42,
    force: bool = False,
    data_dir: Path = DATA_DIR,
) -> tuple[list[Product], list[UserProfile], list[InteractionEvent]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    products_path = data_dir / PRODUCTS_FILE.name
    users_path = data_dir / USERS_FILE.name
    events_path = data_dir / EVENTS_FILE.name

    if not force and products_path.exists() and users_path.exists() and events_path.exists():
        products = [Product(**p) for p in json.loads(products_path.read_text(encoding="utf-8"))]
        users = [UserProfile(**u) for u in json.loads(users_path.read_text(encoding="utf-8"))]
        events: list[InteractionEvent] = []
        with events_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(InteractionEvent(**json.loads(line)))
        return products, users, events

    rng = random.Random(seed)
    now_ts = time.time()
    products = _generate_products(rng, per_category=24)
    users = _generate_users(rng, count=260, cold_count=12)
    events = _generate_events(rng, products, users, now_ts)

    products_path.write_text(
        json.dumps([p.model_dump() for p in products], indent=2), encoding="utf-8"
    )
    users_path.write_text(
        json.dumps([u.model_dump() for u in users], indent=2), encoding="utf-8"
    )
    with events_path.open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev.model_dump()) + "\n")

    return products, users, events
