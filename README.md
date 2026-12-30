# E-Commerce Product Recommendation Engine (RecEngine Lab)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Starlette](https://img.shields.io/badge/API-Starlette%20%2B%20Pydantic-009688)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**RecEngine Lab** is an end-to-end product recommendation engine for e-commerce stores.
It reads customer activity (`view`, `click`, `wishlist`, `add_to_cart`, `purchase`), finds relevant products using **multiple recommendation strategies**, ranks them with **Machine Learning**, balances relevance with **diversity and new-item discovery**, and displays everything in a clean web dashboard priced in **Indian Rupees (`₹`)**.

---

## Contents

- [What It Does](#what-it-does)
- [Screenshots](#screenshots)
- [How It Works](#how-it-works)
- [How to Start the Project](#how-to-start-the-project)
- [How to Use the Dashboard](#how-to-use-the-dashboard)
- [Benchmark Results](#benchmark-results)
- [Data Structures & Algorithms Used](#data-structures--algorithms-used)
- [Project Folder Structure](#project-folder-structure)
- [API Endpoints](#api-endpoints)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## What It Does

- **4 Ready-to-Use E-Commerce Feeds**
  - **Home Feed** — Personal picks for each shopper based on past activity and trends.
  - **Similar Items** — Finds products similar to any item you search and select.
  - **Cart Cross-Sell** — Suggests add-on items commonly paired with what is in the cart.
  - **Email Picks** — Recommends high-interest items to bring a customer back.
- **Handles New Users & New Products (Cold Start)**
  - New customers (`[New]`) automatically get popular, trending, and diverse products.
  - Brand-new items can be added live using **`+ New Item`** and boosted with the **New Item Boost** slider.
- **Smart Exploration & Diversity**
  - Supports **Thompson Sampling**, **UCB1 Bandit**, **Epsilon-Greedy**, or **Off (Cached)** mode.
  - Uses **MMR (Maximal Marginal Relevance)** with brand and category caps so results don't look repetitive.
- **Real-Time Learning**
  - Clicking **`Click`**, **`Cart`**, or **`Buy`** on any card logs a live event and immediately updates recommendations, customer status, co-purchase links, and bandit scores.
- **Indian Rupee (`₹`) Pricing**
  - Catalog prices, discounts, customer budgets, search results, cart chips, and the add-product form all use realistic INR (`₹`) values with `en-IN` formatting (e.g., `₹26,599`).

---

## Screenshots

| Home Feed | Similar Items |
| :---: | :---: |
| ![Home Feed](Screenshots/01_HomeFeed.png) | ![Similar Items](Screenshots/02_Similar_Items.png) |

| Cart Cross-Sell | Email Picks |
| :---: | :---: |
| ![Cart Cross-Sell](Screenshots/03_Cart-Cross.png) | ![Email Picks](Screenshots/04_Email_Picks.png) |

### Metrics (System KPIs & Offline Evaluation Benchmark)
![Metrics](Screenshots/05_Metrics.png)

---

## How It Works

Every recommendation request flows through 4 fast steps:

```mermaid
flowchart LR
    Logs["User Events<br/>(view / click / cart / buy)"] --> Store["EventStore<br/>+ Live Indices"]
    Store --> C["1. Candidate Generation<br/>(U2I · I2I · Content · Graph · Trending)"]
    C --> R["2. ML Ranker<br/>(HistGradientBoosting)"]
    R --> E["3. Cold-Start &<br/>Bandit Exploration"]
    E --> M["4. MMR Diversity<br/>& Brand/Category Caps"]
    M --> API["Starlette API<br/>(LRU Cache)"]
    API --> UI["Web Dashboard"]
```

1. **Candidate Generation** — Pulls ~60–110 relevant products from multiple signals:
   - *User-to-Item (U2I)*: `TruncatedSVD` collaborative filtering
   - *Item-to-Item (I2I)*: cosine similarity on time-decayed user interactions
   - *Content Similarity*: TF-IDF over title, category, brand, tags, and description
   - *Co-Purchase Graph*: items frequently viewed or bought together in the same session
   - *Trending & Popularity*: fallback for new users and cold items
2. **ML Ranking** — Scores each candidate using `HistGradientBoostingClassifier` across 16 features (channel scores, category/brand affinity, price fit, rating, reviews, stock, discount, cold-item flag, user maturity).
3. **Cold-Start & Exploration** — Applies optional bandit bonuses (`Thompson Sampling`, `UCB1`, `Epsilon-Greedy`) and boosts newly added products.
4. **Diversity Re-Ranking (MMR)** — Picks the final top-K list balancing relevance and variety while respecting `Max / Brand` and `Max / Category` limits.

---

## How to Start the Project

### What You Need

- **Python 3.10 or newer** (tested on Python 3.11)
- **pip** (comes with Python)
- A modern browser (Chrome, Edge, Firefox, or Safari)

### Step 1: Go to the Project Folder

```powershell
# Windows PowerShell
cd "c:\Users\Lenovo\Desktop\IIP\Projects\Data Structure and Algorithm\E-Commerce Product Recommendation Engine"
```

```bash
# macOS / Linux (if cloned from GitHub)
git clone <your-repo-url>
cd "E-Commerce Product Recommendation Engine"
```

### Step 2: Create a Virtual Environment *(recommended)*

**Windows PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks activation, run this once first:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Packages

```powershell
pip install -r requirements.txt
```

### Step 4: Generate Data & Train the ML Model

```powershell
# Creates synthetic INR catalog, users, and event logs + trains model + prints metrics
python train.py --reseed
```

To retrain later on your existing data without regenerating it:
```powershell
python train.py
```

> **Shortcut:** If you skip Step 4 and run `python run.py` directly, the app automatically seeds the data and trains the model on first launch.

### Step 5: Run Tests *(optional)*

```powershell
pytest -v
```

You should see **`9 passed`**.

### Step 6: Start the Server

```powershell
python run.py
```

Open **http://127.0.0.1:8000** in your browser.

To stop the server, press **`Ctrl + C`** in the terminal.

*(To run on a different port, e.g. `8080`: `uvicorn src.api:app --host 127.0.0.1 --port 8080`.)*

---

## How to Use the Dashboard

### 1. Top Bar
- **5 Tabs** *(also switchable with `←` / `→` keys)*: `Home Feed`, `Similar Items`, `Cart Cross-Sell`, `Email Picks`, `Metrics`.
- **`+ New Item`** — Add a new product (in `₹`) with zero history and see it indexed immediately.
- **Moon Icon** — Switch between Light and Dark mode.

### 2. Left Sidebar
- **`Customer`** — Choose a shopper (`[New]` = cold-start customer with ≤ 3 events). Click **`History`** to view their recent activity.
- **`Anchor Product` / `Shopping Cart`** *(shown on `Similar Items` and `Cart Cross-Sell`)* — Search by prefix (e.g. `son`, `audio`, `cam`) to pick a product or build a cart.
- **`Controls`**:
  - **`Exploration`** — Pick `Thompson Sampling`, `UCB1 Bandit`, `Epsilon-Greedy`, or `Off (Cached)`.
  - **`New Item Boost`** — Slide right (e.g. `0.75`) to push newly added / low-history items higher.
  - **`Relevance vs Diversity`** — Slide left for more variety, right for closer relevance.
  - **`More settings`** *(click `+`)* — Toggle **Use ML Ranker (GBDT)**, adjust **Exploration Rate**, **Results**, **Category**, **Max / Brand**, **Max / Category**, **Hide already seen**, **In-stock only**, or click **Retrain ML Model**.
  - **`Reset`** — Restore defaults.

### 3. Main Area
- **Status Line** *(above the cards)* — Shows latency, candidate count, ILD diversity, explore/new slot counts, and `Fresh` / `Cached`. Click **`Details`** to expand the stage timing bar and channel counts.
- **Product Cards** — Show `#rank`, `score`, icon, title, brand/category, `₹` price, rating, optional `New` / `Explore` badges, and a short **Recommendation Reason**.
  - **`Click` / `Cart` / `Buy`** — Logs a real-time event and updates recommendations immediately.
  - **`Why?`** — Opens the **Score Breakdown** popup showing channel bars and the expandable 16-feature ML vector.

### 4. Metrics Tab
- **System KPIs** — Live `Catalog`, `Users`, `Logged Events`, `P50 Latency`, and `Cache Hit Rate`.
- **Offline Evaluation Benchmark** — Side-by-side table comparing all 6 strategies.
- **Charts & Tables** — `NDCG@K` vs `Recall@K` bar chart, top ML features, live bandit arms, and the DSA summary.

### Quick Things to Try
1. Select a **`[New]`** customer → click **`Cart`** or **`Buy`** on 4 cards → watch the badge change from **`Cold-Start`** to **`Personalized`**.
2. Click **`+ New Item`** → add a product → slide **`New Item Boost`** to `0.80` → see it appear with a **`New`** badge.
3. Set **`Exploration`** to **`Off (Cached)`** → click **`Refresh Picks`** twice → see the status flip from **`Fresh`** to **`Cached`**.

---

## Benchmark Results

Measured with `python train.py --reseed` using a strict time-based split (no data leakage):
- **Dataset:** `240` products, `260` users, `13,263` events (`8,620` train / `2,321` validation labels / `2,322` held-out test)
- **Evaluated Users:** `180` (`K = 10`)
- **Ranker ROC-AUC:** **`0.8467`** (`HistGradientBoostingClassifier`, LogLoss `0.3672`) vs. **`0.7313`** (`LogisticRegression`, LogLoss `0.4722`)

| Strategy | NDCG@10 | Recall@10 | Prec@10 | MRR | Hit@10 | Coverage | ILD | Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.1113 | 0.1505 | 0.0539 | 0.1687 | 0.4389 | 4.2% | 0.9692 | 0.08 ms |
| Content-Only (TF-IDF) | 0.0604 | 0.0949 | 0.0356 | 0.0879 | 0.3111 | 96.3% | 0.8573 | 0.13 ms |
| Collaborative (SVD + I2I) | 0.1440 | 0.2008 | 0.0661 | 0.2150 | 0.5111 | 45.4% | 0.9364 | 0.38 ms |
| Hybrid Heuristic | 0.1402 | 0.2196 | 0.0706 | 0.1871 | 0.5389 | 50.0% | 0.9295 | 2.25 ms |
| **Hybrid + ML Ranker** | **0.1728** | **0.2419** | **0.0828** | 0.2413 | 0.5667 | 42.1% | 0.9298 | 5.35 ms |
| **Hybrid + ML + MMR** | 0.1678 | 0.2303 | 0.0794 | **0.2419** | **0.5778** | 40.0% | **0.9538** | 28.51 ms |

- **Hybrid + ML Ranker** improves **NDCG@10 by +55.3%** and **Recall@10 by +60.7%** over Popularity.
- **Hybrid + ML + MMR** achieves the highest diversity (**ILD `0.9538`**), **Hit@10 (`0.5778`)**, and **MRR (`0.2419`)**.

---

## Data Structures & Algorithms Used

Implemented in [`src/dsa.py`](src/dsa.py):

| Structure / Algorithm | Time Complexity | Purpose |
| :--- | :--- | :--- |
| `TopKMinHeap` | `O(N log K)` | Picks the top-K highest-scoring items efficiently |
| `InvertedIndex` | `O(min \|P\|)` | Fast attribute/tag filtering using posting lists |
| `PrefixTrie` | `O(L)` | Instant product autocomplete in search boxes |
| `LRUCache` (with TTL) | `O(1)` | Caches repeated deterministic requests; clears on live events |
| `CoOccurrenceGraph` | Adjacency map | Tracks items bought/viewed together for Cart Cross-Sell |
| `CSR Matrix + TruncatedSVD` | Sparse / O(1) sim | Powers TF-IDF content & collaborative similarity |
| `mmr_rerank` | Greedy `O(K · M)` | Balances relevance vs. variety with brand/category limits |
| `BetaBanditStore` | `O(1)` update | Tracks per-item `Beta(α, β)` posteriors for exploration |

---

## Project Folder Structure

```text
├── Screenshots/             # Dashboard screenshots shown above
│   ├── 01_HomeFeed.png
│   ├── 02_Similar_Items.png
│   ├── 03_Cart-Cross.png
│   ├── 04_Email_Picks.png
│   └── 05_Metrics.png
├── .github/workflows/ci.yml # GitHub Actions CI (runs pytest on Python 3.11 & 3.12)
├── src/
│   ├── config.py            # Hyperparameters and surface weights
│   ├── dsa.py               # Min-heap, Trie, Inverted Index, LRU Cache, Graph, MMR, Bandits
│   ├── models.py            # Data and API request/response schemas (Pydantic)
│   ├── data_gen.py          # Synthetic INR catalog, users, and session event generator
│   ├── store.py             # Thread-safe EventStore + JSONL persistence
│   ├── candidates.py        # Multi-channel candidate generation (TF-IDF, I2I, SVD, Graph)
│   ├── ranker.py            # 16-feature builder + ML Ranker (GBDT & LogReg)
│   ├── reranker.py          # Cold-start boost, bandits, and MMR diversity
│   ├── evaluator.py         # Temporal offline evaluation pipeline
│   ├── engine.py            # Main pipeline orchestrator + telemetry
│   └── api.py               # Starlette ASGI server + no-store static middleware
├── static/
│   ├── index.html           # Dashboard page
│   ├── styles.css           # Responsive styles + light/dark theme
│   └── app.js               # Dashboard logic, INR formatting, live events, charts
├── tests/
│   ├── test_dsa.py          # Unit tests for all DSA components
│   └── test_pipeline.py     # End-to-end pipeline, cold-start, and API tests
├── .gitattributes           # Consistent line endings
├── .gitignore               # Ignores venv, caches, generated data/ and artifacts/
├── LICENSE                  # MIT License
├── pyproject.toml           # Pytest config
├── requirements.txt         # Python dependencies
├── train.py                 # CLI to seed data, train ML model, and print metrics
└── run.py                   # Starts the server at http://127.0.0.1:8000
```

> `data/` and `artifacts/` are excluded via `.gitignore` to keep the repo small. They are recreated automatically when you run `python train.py --reseed` or `python run.py`.

---

## API Endpoints

| Method | Endpoint | What It Does |
| :--- | :--- | :--- |
| `GET` | `/api/health` | System KPIs, cache hit rate, P50/P95 latency, top bandit arms |
| `GET` | `/api/products?q=&category=&limit=` | Prefix-search and filter products |
| `POST` | `/api/products` | Add a brand-new cold-start product (in `₹`) |
| `GET` | `/api/users?limit=` | List warm and cold-start customers |
| `GET` | `/api/users/{user_id}/history?limit=` | Get a customer's recent activity |
| `POST` | `/api/events` | Log a `view`, `click`, `wishlist`, `add_to_cart`, or `purchase` event |
| `POST` | `/api/recommend` | Get ranked recommendations with scores and telemetry |
| `GET` | `/api/metrics` | Get the latest offline evaluation report |
| `POST` | `/api/train?top_k=10` | Rebuild indices and retrain the ML ranker |

**Example: Get recommendations**
```bash
curl -X POST http://127.0.0.1:8000/api/recommend \
  -H "Content-Type: application/json" \
  -d '{"surface":"home_feed","user_id":"U0001","top_k":5,"exploration_strategy":"thompson"}'
```

**Example: Log a live event**
```bash
curl -X POST http://127.0.0.1:8000/api/events \
  -H "Content-Type: application/json" \
  -d '{"user_id":"U0001","product_id":"P0001","event_type":"add_to_cart","surface":"home_feed"}'
```

---

## Troubleshooting

| Problem | Solution |
| :--- | :--- |
| `python` not found | Install Python 3.10+ with **Add Python to PATH**, or try `py -3 run.py`. |
| Port `8000` is busy | Run `uvicorn src.api:app --host 127.0.0.1 --port 8080` and open port `8080`. |
| First request takes ~1–2s | Normal one-time scikit-learn warm-up; later requests take ~15–30 ms (or < 1 ms cached). |
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root folder (where `run.py` lives). |
| Old UI appears in browser | Restart `python run.py` and press `Ctrl + Shift + R` once. |
| Reset all data & events | Delete `data/` and `artifacts/`, then run `python train.py --reseed`. |

---

## License

Licensed under the [MIT License](LICENSE).
