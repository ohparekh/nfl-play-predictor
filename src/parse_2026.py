"""Build OUR 2026 test set: label plays from the raw play-description text with our own parser,
then hand-check a sample + every disagreement.

    python -m src.parse_2026 parse      # -> data/test/parsed_2026.csv  (+ manual_review.csv)
    python -m src.parse_2026 finalize   # merges your manual labels -> data/test/test_2026.csv

Owner: Part 2 (Test set). The output file test_2026.csv is the contract for everyone else:
    game_id, play_id, week, label (0..5), label_source, third_down, red_zone, two_minute
"""
import argparse
import re

import numpy as np
import pandas as pd

from .config import DIRECTIONS, SEED, TEST_DIR, TEST_SEASON
from .data import load_plays

PASS_RE = re.compile(r"\bpass(?: incomplete)? (?:short|deep) (left|middle|right)\b", re.I)
RUN_RE = re.compile(r"\b(left|right) (?:end|tackle|guard)\b|\bup the (middle)\b", re.I)
IS_PASS_RE = re.compile(r"\bpass(?:es|ed)?\b|\bintercepted\b", re.I)


def parse_desc(desc: str) -> int:
    """Text -> class index 0..5, or -1 if the text doesn't say a direction."""
    if not isinstance(desc, str):
        return -1
    if IS_PASS_RE.search(desc):
        m = PASS_RE.search(desc)
        return 3 + DIRECTIONS.index(m.group(1).lower()) if m else -1
    m = RUN_RE.search(desc)
    if not m:
        return -1
    d = (m.group(1) or m.group(2)).lower()
    return DIRECTIONS.index(d)


def add_strata(df):
    df["third_down"] = (df["down"] == 3).astype(int)
    df["red_zone"] = (df["yardline_100"] <= 20).astype(int)
    df["two_minute"] = ((df["half_seconds_remaining"] <= 120)).astype(int)
    return df


def parse(n_review=300):
    plays = load_plays([TEST_SEASON])
    plays["parsed_label"] = plays["desc"].map(parse_desc)
    plays = add_strata(plays)
    keep = ["game_id", "play_id", "week", "posteam", "down", "ydstogo", "yardline_100",
            "half_seconds_remaining", "desc", "parsed_label", "label",
            "third_down", "red_zone", "two_minute"]
    out = plays[keep].rename(columns={"label": "nflverse_label"})
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(TEST_DIR / "parsed_2026.csv", index=False)

    ok = out.parsed_label >= 0
    agree = (out.parsed_label == out.nflverse_label)[ok].mean()
    print(f"{len(out)} plays, parsed {ok.mean():.1%}, agreement with nflverse {agree:.2%}")

    # Manual review: every disagreement + a random sample (stratified-ish by including strata)
    dis = out[out.parsed_label != out.nflverse_label]
    rnd = out[ok].sample(min(n_review, ok.sum()), random_state=SEED)
    review = pd.concat([dis, rnd]).drop_duplicates(KEY_COLS)
    review = review.assign(manual_label="", notes="")
    path = TEST_DIR / "manual_review.csv"
    if path.exists():
        print(f"{path} already exists -- not overwriting your manual work. Delete it to regenerate.")
    else:
        review.to_csv(path, index=False)
        print(f"wrote {len(review)} rows to review -> {path}  (fill manual_label with 0-5 or -1)")


KEY_COLS = ["game_id", "play_id"]


def finalize():
    parsed = pd.read_csv(TEST_DIR / "parsed_2026.csv")
    review = pd.read_csv(TEST_DIR / "manual_review.csv")
    review = review[review.manual_label.astype(str).str.strip().ne("") & review.manual_label.notna()]
    review["manual_label"] = review["manual_label"].astype(float).astype(int)
    df = parsed.merge(review[KEY_COLS + ["manual_label"]], on=KEY_COLS, how="left")
    df["label"] = np.where(df.manual_label.notna(), df.manual_label, df.parsed_label).astype(int)
    df["label_source"] = np.where(df.manual_label.notna(), "manual", "parser")
    df = df[df.label >= 0]
    cols = ["game_id", "play_id", "week", "label", "label_source",
            "third_down", "red_zone", "two_minute"]
    df[cols].to_csv(TEST_DIR / "test_2026.csv", index=False)
    print(f"test set: {len(df)} plays, {(df.label_source == 'manual').sum()} hand-checked")
    print(df.label.value_counts().sort_index().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["parse", "finalize"])
    ap.add_argument("--n-review", type=int, default=300)
    a = ap.parse_args()
    parse(a.n_review) if a.step == "parse" else finalize()
