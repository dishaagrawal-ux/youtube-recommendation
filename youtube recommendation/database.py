"""
database.py
-----------
All MongoDB operations live here. The rest of the app imports
from this module and never touches pymongo directly.

Collections
-----------
user_interactions  – every click / watch event logged by the app
videos             – cached video metadata to avoid redundant API calls

Design notes
------------
- Uses a module-level singleton client so connections are reused.
- Every public function handles its own exceptions and logs them;
  the caller gets None / [] / False on failure rather than a crash.
"""

import logging
from datetime import datetime, timezone
from typing import Optional

import pymongo
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.errors import ConnectionFailure, DuplicateKeyError

import config

logger = logging.getLogger(__name__)

# ── Singleton client ──────────────────────────────────────────────────────────
_client: Optional[MongoClient] = None


def get_client() -> MongoClient:
    global _client
    if _client is None:
        # Change "localhost" to "127.0.0.1" here to force IPv4
        uri = config.MONGO_URI.replace("localhost", "127.0.0.1")
        _client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        try:
            _client.admin.command("ping")
            logger.info("MongoDB connected: %s", uri)
        except ConnectionFailure as exc:
            print(f"DEBUG: Connection failed! URI: {uri}") # Add this print
            logger.error("MongoDB connection failed: %s", exc)
            raise
    return _client


def get_db():
    return get_client()[config.MONGO_DB_NAME]


def _interactions() -> Collection:
    return get_db()[config.COLLECTION_INTERACTIONS]


def _videos_col() -> Collection:
    return get_db()[config.COLLECTION_VIDEOS]


# ════════════════════════════════════════════════════════════════════════════
# Schema helpers
# ════════════════════════════════════════════════════════════════════════════

def ensure_indexes() -> None:
    """
    Create indexes once at startup.
    Called by app.py on boot; safe to call multiple times (idempotent).
    """
    try:
        # Fast look-up of all interactions for a user
        _interactions().create_index(
            [("user_id", pymongo.ASCENDING), ("video_id", pymongo.ASCENDING)],
            name="user_video_idx",
        )
        # Fast look-up of cached video metadata
        _videos_col().create_index(
            [("video_id", pymongo.ASCENDING)],
            unique=True,
            name="video_id_idx",
        )
        logger.info("MongoDB indexes ensured.")
    except Exception as exc:
        logger.warning("Index creation warning: %s", exc)


# ════════════════════════════════════════════════════════════════════════════
# Interaction CRUD
# ════════════════════════════════════════════════════════════════════════════

def log_interaction(
    user_id: str,
    video_id: str,
    clicked: int,          # 1 = user clicked the video
    watch_time: float,     # seconds the user watched
    query: str = "",
    relevance: float = 0.0,
    likes_ratio: float = 0.0,
    views: int = 0,
    duration_seconds: int = 0,
) -> bool:
    """
    Insert one interaction record into MongoDB.

    Returns True on success, False on failure.

    This document later becomes a training row for the ML model:
        features : [relevance, likes_ratio, views, duration_seconds]
        label    : liked  (1 if watch_time / duration > 0.7, else 0)
    """
    # Derive "liked" label from watch time
    liked = 1 if (duration_seconds > 0 and watch_time / duration_seconds >= 0.7) else 0

    doc = {
        "user_id":          user_id,
        "video_id":         video_id,
        "query":            query,
        "clicked":          clicked,
        "watch_time":       watch_time,
        "liked":            liked,
        # Features stored at time of recommendation for training reproducibility
        "relevance":        relevance,
        "likes_ratio":      likes_ratio,
        "views":            views,
        "duration_seconds": duration_seconds,
        "created_at":       datetime.now(timezone.utc),
    }

    try:
        _interactions().insert_one(doc)
        logger.debug("Logged interaction: user=%s video=%s liked=%d", user_id, video_id, liked)
        return True
    except Exception as exc:
        logger.error("Failed to log interaction: %s", exc)
        return False


def get_interactions_for_training() -> list[dict]:
    """
    Return all interaction records suitable for ML training.
    Projection keeps only the columns the model needs.
    """
    try:
        cursor = _interactions().find(
            {},
            {
                "_id":              0,
                "relevance":        1,
                "likes_ratio":      1,
                "views":            1,
                "duration_seconds": 1,
                "liked":            1,
            },
        )
        return list(cursor)
    except Exception as exc:
        logger.error("Failed to fetch training data: %s", exc)
        return []


def get_user_history(user_id: str, limit: int = 50) -> list[dict]:
    """
    Return the most recent `limit` interactions for a specific user.
    Useful for building a personal preference profile.
    """
    try:
        cursor = (
            _interactions()
            .find({"user_id": user_id}, {"_id": 0})
            .sort("created_at", pymongo.DESCENDING)
            .limit(limit)
        )
        return list(cursor)
    except Exception as exc:
        logger.error("Failed to fetch user history: %s", exc)
        return []


# ════════════════════════════════════════════════════════════════════════════
# Video cache
# ════════════════════════════════════════════════════════════════════════════

def upsert_videos(videos: list[dict]) -> None:
    """
    Cache video metadata to reduce redundant YouTube API calls.
    Uses update_one with upsert=True so re-fetched videos update stats.
    """
    if not videos:
        return
    try:
        for v in videos:
            _videos_col().update_one(
                {"video_id": v["video_id"]},
                {"$set": {**v, "cached_at": datetime.now(timezone.utc)}},
                upsert=True,
            )
        logger.debug("Upserted %d videos to cache.", len(videos))
    except Exception as exc:
        logger.error("Failed to upsert videos: %s", exc)


def get_cached_video(video_id: str) -> Optional[dict]:
    """Return cached video dict or None if not in DB."""
    try:
        return _videos_col().find_one({"video_id": video_id}, {"_id": 0})
    except Exception as exc:
        logger.error("Cache lookup failed: %s", exc)
        return None
