"""
fetch_videos.py
---------------
Handles all communication with the YouTube Data API v3.

Responsibilities:
  - Search for videos matching a user query
  - Fetch detailed statistics (views, likes, duration) via a batch call
  - Return a clean list of dicts ready for the ranking pipeline

Why two API calls?
  The search.list endpoint returns metadata but NOT statistics.
  We batch-request videos.list for stats to minimise quota usage
  (1 quota unit per 50 videos vs. 100 units for search.list).
"""

import logging
import isodate
from typing import Optional

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

import config

logger = logging.getLogger(__name__)


# ── Public API ───────────────────────────────────────────────────────────────

def fetch_videos(
    query: str,
    max_results: int = config.MAX_RESULTS_PER_QUERY,
    language: str = config.DEFAULT_LANGUAGE,
) -> list[dict]:
    """
    Search YouTube for `query` and return enriched video records.

    Parameters
    ----------
    query       : search term, e.g. "binary search explained"
    max_results : how many candidates to fetch before reranking
    language    : ISO 639-1 code used to filter relevance (e.g. "en")

    Returns
    -------
    List of dicts with keys:
        video_id, title, description, channel, published_at,
        views, likes, duration_seconds, thumbnail_url
    """
    if not config.YOUTUBE_API_KEY:
        raise EnvironmentError(
            "YOUTUBE_API_KEY is not set. Copy .env.example → .env and add your key."
        )

    youtube = _build_client()

    # Step 1 – search
    video_ids = _search_video_ids(youtube, query, max_results, language)
    if not video_ids:
        logger.warning("No videos found for query: %s", query)
        return []

    # Step 2 – enrich with statistics + content details
    videos = _fetch_video_details(youtube, video_ids)
    logger.info("Fetched %d videos for query '%s'", len(videos), query)
    return videos


# ── Private helpers ───────────────────────────────────────────────────────────

def _build_client():
    """Build and return an authenticated YouTube API client."""
    return build(
        config.YOUTUBE_API_SERVICE_NAME,
        config.YOUTUBE_API_VERSION,
        developerKey=config.YOUTUBE_API_KEY,
    )


def _search_video_ids(
    youtube,
    query: str,
    max_results: int,
    language: str,
) -> list[str]:
    """
    Call search.list and return a list of video IDs.
    Filters to videos only (excludes playlists / channels).
    """
    try:
        response = (
            youtube.search()
            .list(
                q=query,
                part="id",
                type="video",
                maxResults=max_results,
                regionCode=config.YOUTUBE_REGION_CODE,
                safeSearch="moderate",
            )
            .execute()
        )
    except HttpError as exc:
        logger.error("YouTube search.list failed: %s", exc)
        raise

    return [
        item["id"]["videoId"]
        for item in response.get("items", [])
        if item["id"].get("kind") == "youtube#video"
    ]


def _fetch_video_details(youtube, video_ids: list[str]) -> list[dict]:
    """
    Call videos.list in batches of 50 (API limit) to get full details.
    Returns a list of cleaned video dicts.
    """
    results = []
    # YouTube allows max 50 IDs per request
    for batch_start in range(0, len(video_ids), 50):
        batch = video_ids[batch_start : batch_start + 50]
        try:
            response = (
                youtube.videos()
                .list(
                    id=",".join(batch),
                    part="snippet,statistics,contentDetails",
                )
                .execute()
            )
        except HttpError as exc:
            logger.error("YouTube videos.list failed: %s", exc)
            raise

        for item in response.get("items", []):
            parsed = _parse_video_item(item)
            if parsed:
                results.append(parsed)

    return results


def _parse_video_item(item: dict) -> Optional[dict]:
    """
    Extract and type-cast fields from a raw API item.
    Returns None if essential fields are missing.
    """
    try:
        snippet = item.get("snippet", {})
        stats   = item.get("statistics", {})
        content = item.get("contentDetails", {})

        views = int(stats.get("viewCount", 0) or 0)
        likes = int(stats.get("likeCount", 0) or 0)

        # Parse ISO 8601 duration (e.g. "PT14M3S") → seconds
        raw_duration = content.get("duration", "PT0S")
        duration_seconds = int(isodate.parse_duration(raw_duration).total_seconds())

        # Skip videos with no meaningful data
        if views == 0 or duration_seconds == 0:
            return None

        return {
            "video_id":        item["id"],
            "title":           snippet.get("title", ""),
            "description":     snippet.get("description", "")[:1000],  # cap length
            "channel":         snippet.get("channelTitle", ""),
            "published_at":    snippet.get("publishedAt", ""),
            "views":           views,
            "likes":           likes,
            "duration_seconds": duration_seconds,
            "thumbnail_url":   (
                snippet.get("thumbnails", {})
                       .get("high", {})
                       .get("url", "")
            ),
        }

    except (KeyError, ValueError, TypeError) as exc:
        logger.debug("Skipping malformed item %s: %s", item.get("id"), exc)
        return None