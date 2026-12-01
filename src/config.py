"""
config.py — Paths and dates every script of the Bay Bikes project reads. Paths are relative to the repository root.

Set TRAIN_END and VALID_LAST to the team's split from D1. The validation period starts on or after July 6, 2026.
"""
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEV_DIR = REPO_ROOT / "data" / "baybikes" / "dev"
EXTERNAL = REPO_ROOT / "external"
DATASET = REPO_ROOT / "data" / "modeling" / "dataset.pkl"
REPORTS = REPO_ROOT / "reports"
FIGURES = REPO_ROOT / "figures"

TRAIN_END = pd.Timestamp("2026-08-03")
VALID_LAST = pd.Timestamp("2026-08-30")
LAST_DAY = pd.Timestamp("2026-08-31")

# Fixed for every team: the earliest validation day and the weeks used for comparison and the sample.
MIN_VALIDATION_FIRST = pd.Timestamp("2026-07-06")
COMPARISON_FIRST = pd.Timestamp("2026-08-03")
COMPARISON_LAST = pd.Timestamp("2026-08-30")
SAMPLE_STATIONS = ["SF-E29-2", "SF-I30", "SF-M30-2"]

# the common station list uses trips before July 6, 2026, so the validation period starts on or after that day
assert TRAIN_END >= MIN_VALIDATION_FIRST, "TRAIN_END, the first validation day, must be on or after 2026-07-06"
assert TRAIN_END < VALID_LAST <= LAST_DAY, "the dates must satisfy TRAIN_END < VALID_LAST <= LAST_DAY"

# Chosen from the training-only time-aware searches in reports/search_lasso.csv
# and reports/search_nonlinear.csv.
LASSO_ALPHA = 0.01
NONLINEAR = {"learning_rate": 0.1, "max_leaf_nodes": 63}
