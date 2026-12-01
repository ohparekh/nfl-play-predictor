"""Run the whole pipeline: download -> parse test set -> features -> train -> evaluate.

    python -m src.run_all            # ~3 min on a laptop the first time
    python -m src.run_all --quick    # subsampled training, for fast checks
"""
import argparse

from . import data, evaluate, features, parse_2026, train
from .config import TEST_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--refresh", action="store_true", help="re-download newest 2026 weeks")
a = ap.parse_args()

for s in data.ALL_SEASONS:
    data.raw_pbp(s, a.refresh and s == data.TEST_SEASON)
    data.raw_ftn(s, a.refresh and s == data.TEST_SEASON)
if a.refresh or not (TEST_DIR / "parsed_2026.csv").exists():
    parse_2026.parse()
if (TEST_DIR / "manual_review.csv").exists():
    try:
        parse_2026.finalize()
    except Exception as e:  # review file not filled in yet
        print("skipping finalize:", e)
features.build_dataset()
train.main(quick=a.quick)
evaluate.main("two_stage__full")
