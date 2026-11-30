"""Project-wide constants: hyperparameters, seeds and data locations."""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"  # written by r/bible_clean.qmd
MODELS_DIR = PROJECT_ROOT / "models"

# --------------------------------------------------------------------------- #
# Text vectorisation
# --------------------------------------------------------------------------- #
MAX_TOKENS = 10_000  # vocabulary cap (~14k unique words in the cleaned corpus)
SEQ_LENGTH = 100  # longest verse (Esther 8:9, KJV) is 90 words

# --------------------------------------------------------------------------- #
# Model hyperparameters
# --------------------------------------------------------------------------- #
# Best configuration from the grid search (validation accuracy 90.72% @ 8 epochs).
BEST_PARAMS = {
    "embedding_dim": 128,
    "dense_units": 64,
    "dropout_rate": 0.4,
    "learning_rate": 1e-3,
    "epochs": 8,
    "batch_size": 32,
}

# Final model: retrained on train + validation for 10 epochs (test acc. 91.24%).
FINAL_EPOCHS = 10

# Search space used for tuning (24 configurations, about 30–35 minutes on a CPU).
PARAM_GRID = {
    "embedding_dim": [32, 64, 128],
    "dense_units": [32, 64],
    "dropout_rate": [0.2, 0.4],
    "learning_rate": [1e-3, 5e-4],
    "epochs": [8],
    "batch_size": [32],
}

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
BEST_SEED = 62095
SEEDS = {
    "seed_122197": 122197,
    "seed_090165": 90165,
    "seed_062095": 62095,
    "seed_123456": 123456,
}
SPLIT_SEED = 42  # only for the random re-splits in the stability check
