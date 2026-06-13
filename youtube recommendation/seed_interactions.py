"""
seed_interactions.py
--------------------
Generates synthetic interaction records so you can train the ML model
immediately without waiting to collect real user data.

Run once:
    python seed_interactions.py

This inserts `N_RECORDS` fake interactions into MongoDB.
Each record has realistic feature distributions and a label derived
from the same logic used in production (watch_time / duration ≥ 0.7).

⚠️  This is a development/demo utility. Remove from production.
"""

import random
import logging
from datetime import datetime, timezone, timedelta

import numpy as np

import database

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

N_RECORDS  = 200          # how many synthetic records to insert
SEED       = 42
random.seed(SEED)
np.random.seed(SEED)

QUERIES = [
    "binary search", "merge sort", "python decorators",
    "neural networks", "sql joins", "docker tutorial",
    "dynamic programming", "react hooks", "machine learning basics",
    "linear algebra for ML",
]


def _random_interaction() -> dict:
    """Generate one plausible interaction record."""
    relevance        = np.clip(np.random.beta(5, 2), 0, 1)   # skewed toward high relevance
    likes_ratio      = np.clip(np.random.beta(2, 5), 0, 1)   # usually low (< 0.05 in reality)
    views            = int(np.random.lognormal(mean=10, sigma=2))
    duration_seconds = int(np.random.choice([
        random.randint(60, 300),     # short
        random.randint(300, 1200),   # medium
        random.randint(1200, 3600),  # long
    ]))

    # Simulate: high-relevance + high-likes videos are watched longer
    engagement_score = 0.6 * relevance + 0.4 * likes_ratio
    watch_fraction   = np.clip(np.random.normal(engagement_score, 0.2), 0, 1)
    watch_time       = watch_fraction * duration_seconds
    liked            = 1 if watch_time / duration_seconds >= 0.7 else 0

    return {
        "user_id":          f"seed_user_{random.randint(1, 20)}",
        "video_id":         f"vid_{random.randint(100000, 999999)}",
        "query":            random.choice(QUERIES),
        "clicked":          1,
        "watch_time":       round(watch_time, 2),
        "liked":            liked,
        "relevance":        round(relevance, 4),
        "likes_ratio":      round(likes_ratio, 4),
        "views":            views,
        "duration_seconds": duration_seconds,
        "created_at":       datetime.now(timezone.utc) - timedelta(days=random.randint(0, 30)),
    }


def seed() -> None:
    logger.info("Connecting to MongoDB …")
    database.ensure_indexes()

    col = database.get_db()[database.config.COLLECTION_INTERACTIONS]

    docs = [_random_interaction() for _ in range(N_RECORDS)]
    result = col.insert_many(docs)

    positives = sum(d["liked"] for d in docs)
    logger.info(
        "Inserted %d records (%d liked / %d disliked).",
        len(result.inserted_ids), positives, N_RECORDS - positives,
    )
    print(f"\n✅  Seeded {N_RECORDS} synthetic interactions into MongoDB.")
    print(f"   Run  python train_model.py  to train the ML model.\n")


if __name__ == "__main__":
    seed()
