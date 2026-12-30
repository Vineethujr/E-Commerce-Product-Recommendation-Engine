"""CLI script to seed data, train the ML ranker, run offline evaluation, and persist artifacts."""
from __future__ import annotations

import argparse
import json

from src.engine import RecommendationEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate the E-Commerce Recommendation Engine")
    parser.add_argument("--reseed", action="store_true", help="Regenerate synthetic catalog and event logs")
    parser.add_argument("--top-k", type=int, default=10, help="Evaluation cutoff K")
    args = parser.parse_args()

    engine = RecommendationEngine(auto_train=False)
    if args.reseed:
        print("[1/3] Regenerating synthetic catalog & sessionized event logs...")
        engine.store.load_or_seed(force_reseed=True)
        engine.rebuild_index()

    stats = engine.store.stats()
    print(
        f"[2/3] Loaded {stats['num_products']} products, {stats['num_users']} users, "
        f"{stats['num_events']} events ({stats['cold_users']} cold users, {stats['cold_items']} cold items)."
    )

    print(f"[3/3] Training ML ranker and evaluating baselines @ K={args.top_k}...")
    report = engine.train_and_evaluate(top_k=args.top_k)

    print("\n=== Ranker Validation Metrics ===")
    print(json.dumps(report["ranker"]["training_metrics"], indent=2))

    print("\n=== Offline Temporal Evaluation Comparison ===")
    header = f"{'Strategy':<28} {'NDCG@K':>8} {'Recall@K':>9} {'Prec@K':>8} {'MRR':>7} {'Hit@K':>7} {'Cov':>7} {'ILD':>7} {'ms':>6}"
    print(header)
    print("-" * len(header))
    for row in report["comparison"]:
        print(
            f"{row['strategy']:<28} "
            f"{row['ndcg_at_k']:>8.4f} "
            f"{row['recall_at_k']:>9.4f} "
            f"{row['precision_at_k']:>8.4f} "
            f"{row['mrr']:>7.4f} "
            f"{row['hit_rate_at_k']:>7.4f} "
            f"{row['catalog_coverage']:>7.4f} "
            f"{row['intra_list_diversity']:>7.4f} "
            f"{row['avg_latency_ms']:>6.2f}"
        )


if __name__ == "__main__":
    main()
