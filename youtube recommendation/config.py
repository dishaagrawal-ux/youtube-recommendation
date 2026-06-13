"""
Central configuration for the Smart Study Video Recommender.
All constants, thresholds, and tunable parameters live here.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# YouTube API
YOUTUBE_API_KEY: str = os.getenv("YOUTUBE_API_KEY", "")
YOUTUBE_API_SERVICE_NAME: str = "youtube"
YOUTUBE_API_VERSION: str = "v3"
MAX_RESULTS_PER_QUERY: int = 25
YOUTUBE_REGION_CODE: str = "US"

# MongoDB
MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017/")
MONGO_DB_NAME: str = os.getenv("MONGO_DB_NAME", "smart_study_recommender")
COLLECTION_INTERACTIONS: str = "user_interactions"
COLLECTION_VIDEOS: str = "videos"

# Ranking weights (Phase 1)
W_RELEVANCE: float = 0.6
W_LIKES_RATIO: float = 0.2
W_VIEWS: float = 0.2
TOP_N: int = 10

# ML model
MODEL_PATH: str = "models/recommender_model.joblib"
MIN_TRAINING_SAMPLES: int = 50

# Personalization defaults
DEFAULT_LANGUAGE: str = "en"
DURATION_BUCKETS: dict = {
    "short": (0, 300),
    "medium": (300, 1200),
    "long": (1200, 99999),
}
DIFFICULTY_LEVELS: list = ["beginner", "intermediate", "advanced"]
