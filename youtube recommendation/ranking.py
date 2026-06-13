"""
ranking.py
----------
Two ranking strategies that share the same feature-engineering pipeline:

  Phase 1 – Rule-based:
    score = 0.6 * relevance + 0.2 * likes_ratio + 0.2 * norm_views

  Phase 2 – ML-based:
    score = model.predict_proba(features)[:, 1]
    (probability that a user will "like" the video)

Both strategies return the same output shape so the caller (app.py)
doesn't need to change when upgrading from Phase 1 → Phase 2.
"""

import logging
import math
import os
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib

import config

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# Feature engineering  (shared by both phases)
# ════════════════════════════════════════════════════════════════════════════

def build_feature_dataframe(query: str, videos: list[dict]) -> pd.DataFrame:
    """
    Given a search query and raw video dicts from fetch_videos.py,
    return a DataFrame with one row per video and all computed features.

    Columns added:
        relevance     – TF-IDF cosine similarity between query and title+desc
        likes_ratio   – likes / views  (0 if views == 0)
        norm_views    – log10(views + 1), then min-max scaled to [0, 1]
        norm_duration – duration_seconds scaled to [0, 1]
    """
    if not videos:
        return pd.DataFrame()

    df = pd.DataFrame(videos)

    # 1. Relevance via TF-IDF + cosine similarity
    df["relevance"] = _compute_relevance(query, df)

    # 2. Likes ratio
    df["likes_ratio"] = df.apply(
        lambda r: r["likes"] / r["views"] if r["views"] > 0 else 0.0, axis=1
    )
    # Clip to [0, 1] – some API quirks produce likes > views briefly
    df["likes_ratio"] = df["likes_ratio"].clip(0, 1)

    # 3. Log-normalised views  → [0, 1]
    log_views = df["views"].apply(lambda v: math.log10(v + 1))
    df["norm_views"] = _minmax(log_views)

    # 4. Normalised duration  → [0, 1]
    df["norm_duration"] = _minmax(df["duration_seconds"])

    return df


def _compute_relevance(query: str, df: pd.DataFrame) -> pd.Series:
    """
    Concatenate title + description, fit TF-IDF, compute cosine similarity
    between the query vector and each document vector.
    """
    corpus = (df["title"] + " " + df["description"]).tolist()

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),   # unigrams + bigrams for richer matching
        max_features=5000,
    )

    # Add query as the first document so it's in the same vector space
    all_docs = [query] + corpus
    tfidf_matrix = vectorizer.fit_transform(all_docs)

    query_vec   = tfidf_matrix[0]           # shape (1, n_features)
    doc_matrix  = tfidf_matrix[1:]          # shape (n_videos, n_features)

    similarities = cosine_similarity(query_vec, doc_matrix).flatten()
    return pd.Series(similarities, index=df.index)


def _minmax(series: pd.Series) -> pd.Series:
    """Min-max normalise a Series to [0, 1]. Returns zeros if range == 0."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(0.0, index=series.index)
    return (series - mn) / (mx - mn)


# ════════════════════════════════════════════════════════════════════════════
# Phase 1 – Rule-based ranker
# ════════════════════════════════════════════════════════════════════════════

def rank_videos_rule_based(
    query: str,
    videos: list[dict],
    top_n: int = config.TOP_N,
    user_prefs: Optional[dict] = None,
) -> list[dict]:
    """
    Rank videos using the weighted formula:
        score = 0.6 * relevance + 0.2 * likes_ratio + 0.2 * norm_views

    Parameters
    ----------
    query      : original search query
    videos     : raw video dicts from fetch_videos.py
    top_n      : how many to return
    user_prefs : optional dict with keys:
                   preferred_duration  ("short" | "medium" | "long")
                   difficulty          ("beginner" | "intermediate" | "advanced")

    Returns
    -------
    List of top_n video dicts enriched with `score` and `rank`.
    """
    df = build_feature_dataframe(query, videos)
    if df.empty:
        return []

    df["score"] = (
        config.W_RELEVANCE   * df["relevance"]
        + config.W_LIKES_RATIO * df["likes_ratio"]
        + config.W_VIEWS       * df["norm_views"]
    )

    # Optional personalization: boost/penalize by duration preference
    if user_prefs:
        df = _apply_personalization(df, user_prefs)

    df = df.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)
    df["rank"] = df.index + 1

    return df.to_dict(orient="records")


def _apply_personalization(df: pd.DataFrame, prefs: dict) -> pd.DataFrame:
    """
    Adjust scores based on user preferences.
    This is a lightweight boost/penalty; the ML model handles this properly.
    """
    pref_duration = prefs.get("preferred_duration")
    if pref_duration and pref_duration in config.DURATION_BUCKETS:
        lo, hi = config.DURATION_BUCKETS[pref_duration]
        in_range = df["duration_seconds"].between(lo, hi)
        # +10 % boost for videos in preferred duration range
        df.loc[in_range, "score"] *= 1.10

    difficulty = prefs.get("difficulty")
    if difficulty:
        keywords = _difficulty_keywords(difficulty)
        mask = df["title"].str.lower().str.contains("|".join(keywords), na=False)
        df.loc[mask, "score"] *= 1.08

    return df


def _difficulty_keywords(level: str) -> list[str]:
    mapping = {
        "beginner":     ["beginner", "introduction", "basics", "intro", "101", "for beginners"],
        "intermediate": ["intermediate", "practical", "hands-on", "deep dive"],
        "advanced":     ["advanced", "expert", "optimization", "internals", "production"],
    }
    return mapping.get(level, [])


# ════════════════════════════════════════════════════════════════════════════
# Phase 2 – ML-based ranker
# ════════════════════════════════════════════════════════════════════════════

def rank_videos_ml(
    query: str,
    videos: list[dict],
    top_n: int = config.TOP_N,
    user_prefs: Optional[dict] = None,
) -> list[dict]:
    """
    Rank videos using a trained scikit-learn model.
    Falls back to rule-based ranking if no trained model is found.

    The model predicts P(user likes video) using features:
        [relevance, likes_ratio, norm_views, norm_duration]
    """
    if not os.path.exists(config.MODEL_PATH):
        logger.warning(
            "No trained model found at '%s'. Falling back to rule-based ranking.",
            config.MODEL_PATH,
        )
        return rank_videos_rule_based(query, videos, top_n, user_prefs)

    model = joblib.load(config.MODEL_PATH)
    logger.info("Loaded ML model from %s", config.MODEL_PATH)

    df = build_feature_dataframe(query, videos)
    if df.empty:
        return []

    feature_cols = ["relevance", "likes_ratio", "norm_views", "norm_duration"]
    X = df[feature_cols].values

    # Personalization features injected as extra columns if model supports it
    if user_prefs and hasattr(model, "n_features_in_") and model.n_features_in_ > 4:
        X = _add_personalization_features(X, df, user_prefs)

    # predict_proba returns [[P(0), P(1)], ...]; we want P(liked=1)
    df["score"] = model.predict_proba(X)[:, 1]

    df = df.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)
    df["rank"] = df.index + 1

    return df.to_dict(orient="records")


def _add_personalization_features(
    X: np.ndarray,
    df: pd.DataFrame,
    prefs: dict,
) -> np.ndarray:
    """
    Append personalization columns to the feature matrix:
        duration_match  – 1 if video duration matches user preference, else 0
        difficulty_match – 1 if title contains difficulty keywords, else 0
    """
    pref_duration = prefs.get("preferred_duration", "")
    if pref_duration in config.DURATION_BUCKETS:
        lo, hi = config.DURATION_BUCKETS[pref_duration]
        dur_match = df["duration_seconds"].between(lo, hi).astype(float).values
    else:
        dur_match = np.zeros(len(df))

    diff_kws = _difficulty_keywords(prefs.get("difficulty", ""))
    if diff_kws:
        pattern = "|".join(diff_kws)
        diff_match = df["title"].str.lower().str.contains(pattern, na=False).astype(float).values
    else:
        diff_match = np.zeros(len(df))

    return np.column_stack([X, dur_match, diff_match])
