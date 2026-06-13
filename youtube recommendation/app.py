"""
app.py
------
Main entry-point for the Smart Study Video Recommender.

Usage (CLI)
-----------
  python app.py

The app will:
  1. Ask for your user ID (simple string, no auth required for this demo)
  2. Ask for a search query
  3. Ask for optional personalization preferences
  4. Fetch & rank videos (Phase 1 rule-based or Phase 2 ML-based)
  5. Display the top 10 results
  6. Let you "click" a video and simulate watch time → stores to MongoDB

To train the ML model once you have ≥ 50 interaction records:
  python train_model.py
"""

import logging
import os
import sys
import time

import config
import database
import fetch_videos
import ranking
import train_model

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.makedirs("logs", exist_ok=True)

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def _prompt(msg: str, default: str = "") -> str:
    """Prompt user for input; return default on empty."""
    val = input(msg).strip()
    return val if val else default


def _choose_phase() -> str:
    """Return 'ml' if a trained model exists, else 'rule'."""
    if os.path.exists(config.MODEL_PATH):
        print(f"✅  ML model found at '{config.MODEL_PATH}'. Using Phase 2 (ML ranking).")
        return "ml"
    print("ℹ️   No trained model found. Using Phase 1 (rule-based ranking).")
    return "rule"


def _collect_preferences() -> dict:
    """Collect optional personalization preferences from the user."""
    print("\n── Personalization (press Enter to skip each) ──────────────")

    duration = _prompt(
        "  Preferred video length? [short / medium / long]: "
    ).lower()
    if duration not in config.DURATION_BUCKETS:
        duration = None

    difficulty = _prompt(
        "  Difficulty level? [beginner / intermediate / advanced]: "
    ).lower()
    if difficulty not in config.DIFFICULTY_LEVELS:
        difficulty = None

    language = _prompt(
        f"  Language code? [{config.DEFAULT_LANGUAGE}]: ",
        config.DEFAULT_LANGUAGE,
    ).lower()

    return {
        "preferred_duration": duration,
        "difficulty":         difficulty,
        "language":           language,
    }


def _display_results(videos: list[dict]) -> None:
    """Pretty-print the ranked video list."""
    if not videos:
        print("\n❌  No results found.\n")
        return

    print(f"\n{'─'*70}")
    print(f"  {'#':<4} {'TITLE':<45} {'SCORE':>6}  {'VIEWS':>9}  {'DURATION'}")
    print(f"{'─'*70}")

    for v in videos:
        duration_min = v["duration_seconds"] // 60
        duration_sec = v["duration_seconds"] % 60
        print(
            f"  {v['rank']:<4}"
            f" {v['title'][:44]:<45}"
            f" {v['score']:>6.3f}"
            f" {v['views']:>9,}"
            f"  {duration_min}m{duration_sec:02d}s"
        )

    print(f"{'─'*70}\n")


def _simulate_watch(
    user_id: str,
    query: str,
    videos: list[dict],
) -> None:
    """
    Ask user which video they want to 'click', then simulate watch time.
    Logs the interaction to MongoDB for future ML training.
    """
    choice = _prompt("Enter rank number to 'watch' a video (or press Enter to skip): ")
    if not choice:
        return

    try:
        rank = int(choice)
        if not (1 <= rank <= len(videos)):
            raise ValueError
    except ValueError:
        print("  Invalid choice, skipping.")
        return

    video = videos[rank - 1]
    print(f"\n  ▶  Now watching: {video['title']}")
    print(f"     URL: https://www.youtube.com/watch?v={video['video_id']}")
    print(f"     Duration: {video['duration_seconds'] // 60}m{video['duration_seconds'] % 60:02d}s")

    raw_watch = _prompt("  How many seconds did you watch? [0]: ", "0")
    try:
        watch_time = float(raw_watch)
    except ValueError:
        watch_time = 0.0

    success = database.log_interaction(
        user_id          = user_id,
        video_id         = video["video_id"],
        clicked          = 1,
        watch_time       = watch_time,
        query            = query,
        relevance        = video.get("relevance", 0.0),
        likes_ratio      = video.get("likes_ratio", 0.0),
        views            = video.get("views", 0),
        duration_seconds = video.get("duration_seconds", 0),
    )

    if success:
        liked = 1 if video["duration_seconds"] > 0 and watch_time / video["duration_seconds"] >= 0.7 else 0
        print(f"  ✅  Interaction logged (liked={liked}). Thank you!")
    else:
        print("  ⚠️  Could not log interaction (MongoDB may be unavailable).")


def _maybe_retrain() -> None:
    """Offer to retrain the model if enough data exists."""
    records = database.get_interactions_for_training()
    n = len(records)
    print(f"\n  📊  Total interaction records in DB: {n}")
    if n >= config.MIN_TRAINING_SAMPLES:
        retrain = _prompt(
            f"  You have ≥{config.MIN_TRAINING_SAMPLES} records. Retrain ML model? [y/N]: "
        ).lower()
        if retrain == "y":
            print("  Training … (this may take a moment)")
            ok = train_model.train()
            if ok:
                print("  ✅  Model retrained and saved.")
            else:
                print("  ❌  Training failed. Check logs.")
    else:
        remaining = config.MIN_TRAINING_SAMPLES - n
        print(f"  ℹ️   Need {remaining} more interactions before ML training is possible.")


# ════════════════════════════════════════════════════════════════════════════
# Main loop
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("\n" + "═" * 70)
    print("  🎓  Smart Study Video Recommender")
    print("═" * 70)

    # ── MongoDB setup ────────────────────────────────────────────────────
    try:
        database.ensure_indexes()
    except Exception as exc:
        print(f"⚠️   MongoDB unavailable ({exc}). Interactions will not be saved.")

    # ── User identity ────────────────────────────────────────────────────
    user_id = _prompt("\nEnter your user ID (any string): ", "anonymous")

    while True:
        # ── Query ────────────────────────────────────────────────────────
        query = _prompt("\nSearch topic (or 'quit' to exit): ").strip()
        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye! 👋")
            break
        if not query:
            continue

        # ── Preferences ──────────────────────────────────────────────────
        user_prefs = _collect_preferences()

        # ── Fetch videos ─────────────────────────────────────────────────
        print(f"\n  🔍  Fetching videos for '{query}' …")
        try:
            videos_raw = fetch_videos.fetch_videos(
                query=query,
                language=user_prefs.get("language", config.DEFAULT_LANGUAGE),
            )
        except EnvironmentError as exc:
            print(f"\n❌  {exc}")
            sys.exit(1)
        except Exception as exc:
            logger.error("Fetch failed: %s", exc)
            print(f"\n❌  Failed to fetch videos: {exc}")
            continue

        if not videos_raw:
            print("  No videos returned from YouTube API.")
            continue

        # Cache to MongoDB
        database.upsert_videos(videos_raw)

        # ── Rank ─────────────────────────────────────────────────────────
        phase = _choose_phase()
        print(f"  ⚙️  Ranking {len(videos_raw)} candidates …")

        if phase == "ml":
            ranked = ranking.rank_videos_ml(query, videos_raw, user_prefs=user_prefs)
        else:
            ranked = ranking.rank_videos_rule_based(query, videos_raw, user_prefs=user_prefs)

        # ── Display ──────────────────────────────────────────────────────
        _display_results(ranked)

        # ── Watch simulation → interaction logging ────────────────────────
        _simulate_watch(user_id, query, ranked)

        # ── Offer retraining ──────────────────────────────────────────────
        _maybe_retrain()

        print()


if __name__ == "__main__":
    main()
