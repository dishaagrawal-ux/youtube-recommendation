"""
train_model.py
--------------
Trains a binary classifier that predicts whether a user will "like"
a recommended video (liked = watched ≥ 70 % of its duration).

Pipeline
--------
1. Pull interaction data from MongoDB
2. Feature engineer + split into train/test
3. Train Logistic Regression and Random Forest; pick best by ROC-AUC
4. Persist the winning model to disk as a .joblib file
5. Print a human-readable evaluation report

Run this script standalone:
    python train_model.py

Or call train() from app.py when enough new data has accumulated.
"""

import logging
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import database

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Feature & label columns ───────────────────────────────────────────────────
FEATURE_COLS = ["relevance", "likes_ratio", "views", "duration_seconds"]
LABEL_COL    = "liked"


# ════════════════════════════════════════════════════════════════════════════
# Public API
# ════════════════════════════════════════════════════════════════════════════

def train(save_path: str = config.MODEL_PATH) -> bool:
    """
    Full training pipeline.

    Returns True if a model was trained and saved, False otherwise.
    """
    logger.info("Loading training data from MongoDB …")
    records = database.get_interactions_for_training()

    if len(records) < config.MIN_TRAINING_SAMPLES:
        logger.warning(
            "Only %d samples available; need at least %d. Skipping training.",
            len(records),
            config.MIN_TRAINING_SAMPLES,
        )
        return False

    df = pd.DataFrame(records)
    df = _preprocess(df)

    X = df[FEATURE_COLS].values
    y = df[LABEL_COL].values

    logger.info(
        "Dataset: %d rows | %d positives (%.1f %%)",
        len(y), y.sum(), 100 * y.mean(),
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Build candidate models ───────────────────────────────────────────
    candidates = {
        "LogisticRegression": _build_lr_pipeline(),
        "RandomForest":       _build_rf_pipeline(),
    }

    best_name, best_model, best_auc = _select_best(candidates, X_train, y_train)

    # ── Final evaluation on held-out test set ────────────────────────────
    logger.info("Evaluating '%s' on test set …", best_name)
    best_model.fit(X_train, y_train)          # refit on full train split
    y_pred  = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    test_auc = roc_auc_score(y_test, y_proba)

    _print_report(best_name, y_test, y_pred, test_auc)

    # ── Persist ──────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(best_model, save_path)
    logger.info("Model saved → %s  (test AUC: %.4f)", save_path, test_auc)

    return True


# ════════════════════════════════════════════════════════════════════════════
# Model builders
# ════════════════════════════════════════════════════════════════════════════

def _build_lr_pipeline() -> Pipeline:
    """
    Logistic Regression with standard scaling.
    Good baseline: fast, interpretable, works well on small datasets.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",   # handles class imbalance
            random_state=42,
        )),
    ])


def _build_rf_pipeline() -> Pipeline:
    """
    Random Forest.
    Captures non-linear interactions; works well as data grows.
    No scaling needed (tree-based), but Pipeline keeps interface consistent.
    """
    return Pipeline([
        ("scaler", StandardScaler()),   # no-op for RF, but keeps API uniform
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])


# ════════════════════════════════════════════════════════════════════════════
# Selection & evaluation helpers
# ════════════════════════════════════════════════════════════════════════════

def _select_best(
    candidates: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple:
    """
    Run 5-fold cross-validation on each candidate and return the
    (name, model, mean_auc) of the best performer.
    """
    best_name  = None
    best_model = None
    best_auc   = -1.0

    for name, pipeline in candidates.items():
        scores = cross_val_score(
            pipeline, X_train, y_train,
            cv=5, scoring="roc_auc", n_jobs=-1
        )
        mean_auc = scores.mean()
        logger.info(
            "%-20s  CV AUC: %.4f ± %.4f",
            name, mean_auc, scores.std(),
        )
        if mean_auc > best_auc:
            best_auc   = mean_auc
            best_name  = name
            best_model = pipeline

    logger.info("Selected: %s  (CV AUC: %.4f)", best_name, best_auc)
    return best_name, best_model, best_auc


def _print_report(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    auc: float,
) -> None:
    separator = "─" * 50
    print(f"\n{separator}")
    print(f"  Model  : {name}")
    print(f"  Test ROC-AUC : {auc:.4f}")
    print(separator)
    print(classification_report(y_true, y_pred, target_names=["disliked", "liked"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print(separator + "\n")


# ════════════════════════════════════════════════════════════════════════════
# Preprocessing
# ════════════════════════════════════════════════════════════════════════════

def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw MongoDB records before training.
    - Fill missing values
    - Remove rows with impossible values
    - Ensure correct dtypes
    """
    df = df.dropna(subset=FEATURE_COLS + [LABEL_COL])

    df["views"]            = df["views"].clip(lower=1)
    df["duration_seconds"] = df["duration_seconds"].clip(lower=1)
    df["likes_ratio"]      = df["likes_ratio"].clip(0, 1)
    df["relevance"]        = df["relevance"].clip(0, 1)
    df[LABEL_COL]          = df[LABEL_COL].astype(int)

    return df


# ════════════════════════════════════════════════════════════════════════════
# CLI entry-point
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    success = train()
    sys.exit(0 if success else 1)
