"""Shared constants. Changing anything here affects everyone -- post in the group chat first."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"              # downloaded nflverse parquet (gitignored)
PROCESSED = DATA / "processed"  # built feature tables (gitignored)
TEST_DIR = DATA / "test"        # OUR hand-checked 2026 test labels (committed!)
RESULTS = ROOT / "results"
PREDS = RESULTS / "predictions"
FIGS = RESULTS / "figures"

# ---- Seasons / splits -------------------------------------------------------
TRAIN_SEASONS = list(range(2016, 2025))   # 2016-2024
VAL_SEASON = 2025                         # tuning / model selection
TEST_SEASON = 2026                        # final evaluation on OUR labels only
FTN_FIRST_SEASON = 2022                   # FTN pre-snap charting exists from 2022 on

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"

# ---- Labels -----------------------------------------------------------------
# Class index = 3 * is_pass + direction. DO NOT REORDER (predictions files depend on it).
LABELS = ["run_left", "run_middle", "run_right", "pass_left", "pass_middle", "pass_right"]
DIRECTIONS = ["left", "middle", "right"]
N_CLASSES = 6

# Columns every predictions file must have: game_id, play_id, label, p0..p5
PROB_COLS = [f"p{i}" for i in range(N_CLASSES)]
KEY = ["game_id", "play_id"]

SEED = 441
