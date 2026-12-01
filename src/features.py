"""Feature engineering + building the train/val/test tables.

    python -m src.features      # -> data/processed/{train,val,test}.parquet

Owner: Part 1 (Data & Features).
Contract for everyone else: each parquet has KEY + `label` + `season` + every column listed in
FEATURE_SETS, plus test-set strata flags. Add new features freely, but add them to a feature
set (and don't rename existing ones without telling Part 3).

LEAKAGE RULE: every feature must be knowable before the snap. Tendency features use only
plays strictly BEFORE the current one (shift(1)).
"""
import numpy as np
import pandas as pd

from .config import (KEY, N_CLASSES, PROCESSED, TEST_DIR, TEST_SEASON, TRAIN_SEASONS,
                     VAL_SEASON)
from .data import load_plays

SITUATION = [
    "down", "ydstogo", "yardline_100", "goal_to_go", "qtr", "half_seconds_remaining",
    "game_seconds_remaining", "score_differential", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining", "two_minute", "is_home", "shotgun", "no_huddle",
]
TENDENCY_WINDOW = 300  # offense's last N labeled plays
TENDENCY = [f"tend_{i}" for i in range(N_CLASSES)] + ["tend_pass_same_down"]
PREV = [f"prev_{i}" for i in range(N_CLASSES)] + ["prev_none"]
FTN = ["qb_under_center", "qb_shotgun", "qb_pistol", "hash_left", "hash_middle", "hash_right",
       "n_offense_backfield", "n_defense_box", "is_motion", "ftn_missing"]

FEATURE_SETS = {
    "situation": SITUATION,
    "situation+tendency": SITUATION + TENDENCY + PREV,
    "full": SITUATION + TENDENCY + PREV + FTN,
}


def _situation(df):
    df["two_minute"] = (df["half_seconds_remaining"] <= 120).astype(int)
    df["is_home"] = (df["posteam"] == df["home_team"]).astype(int)
    return df


def _tendencies(df):
    """Rolling class rates of this offense over its previous TENDENCY_WINDOW labeled plays
    (crosses season boundaries on purpose -> early-season plays still have history)."""
    onehot = pd.DataFrame(np.nan, index=df.index, columns=range(N_CLASSES))
    lab = df["label"] >= 0
    for i in range(N_CLASSES):
        onehot.loc[lab, i] = (df.loc[lab, "label"] == i).astype(float)
    g = onehot.groupby(df["posteam"])
    roll = g.transform(lambda s: s.shift(1).rolling(TENDENCY_WINDOW, min_periods=30).mean())
    for i in range(N_CLASSES):
        df[f"tend_{i}"] = roll[i]
    # pass rate of this offense on the same down, last 100 plays on that down
    is_pass = (df["label"] >= 3).astype(float).where(lab)
    df["tend_pass_same_down"] = is_pass.groupby([df["posteam"], df["down"]]).transform(
        lambda s: s.shift(1).rolling(100, min_periods=10).mean())
    return df


def _previous_play(df):
    prev = df.groupby(["game_id", "posteam"])["label"].shift(1)
    for i in range(N_CLASSES):
        df[f"prev_{i}"] = (prev == i).astype(int)
    df["prev_none"] = (prev.isna() | (prev < 0)).astype(int)
    return df


def _ftn(df):
    if "qb_location" not in df:
        df["qb_location"] = np.nan
        df["starting_hash"] = np.nan
        df["n_offense_backfield"] = np.nan
        df["n_defense_box"] = np.nan
        df["is_motion"] = np.nan
    df["ftn_missing"] = df["qb_location"].isna().astype(int)
    for code, name in [("U", "qb_under_center"), ("S", "qb_shotgun"), ("P", "qb_pistol")]:
        df[name] = (df["qb_location"] == code).astype(float).where(df["ftn_missing"] == 0)
    for code, name in [("L", "hash_left"), ("M", "hash_middle"), ("R", "hash_right")]:
        df[name] = (df["starting_hash"] == code).astype(float).where(df["ftn_missing"] == 0)
    df["is_motion"] = df["is_motion"].astype(float)
    return df


def build_features(df):
    df = _situation(df)
    df = _tendencies(df)
    df = _previous_play(df)
    df = _ftn(df)
    return df


def all_feature_cols():
    return list(dict.fromkeys(c for cols in FEATURE_SETS.values() for c in cols))


def build_dataset():
    seasons = TRAIN_SEASONS + [VAL_SEASON, TEST_SEASON]
    df = build_features(load_plays(seasons))
    keep = KEY + ["season", "week", "posteam", "label"] + all_feature_cols()
    df = df[keep]
    PROCESSED.mkdir(parents=True, exist_ok=True)

    train = df[df.season.isin(TRAIN_SEASONS) & (df.label >= 0)]
    val = df[(df.season == VAL_SEASON) & (df.label >= 0)]
    train.to_parquet(PROCESSED / "train.parquet", index=False)
    val.to_parquet(PROCESSED / "val.parquet", index=False)

    # Test: features from 2026 rows, LABELS FROM OUR OWN TEST FILE (Part 2).
    test = df[df.season == TEST_SEASON].drop(columns="label")
    final = TEST_DIR / "test_2026.csv"
    if final.exists():
        labels = pd.read_csv(final)
        print("test labels: data/test/test_2026.csv (ours)")
    else:
        labels = pd.read_csv(TEST_DIR / "parsed_2026.csv").rename(columns={"parsed_label": "label"})
        labels = labels[labels.label >= 0]
        labels["label_source"] = "parser"
        print("WARNING: test_2026.csv not finalized yet -> using raw parser labels (provisional)")
    cols = KEY + ["label", "label_source", "third_down", "red_zone", "two_minute"]
    test = test.drop(columns=[c for c in cols if c not in KEY and c in test], errors="ignore")
    test = test.merge(labels[cols], on=KEY, how="inner")
    test.to_parquet(PROCESSED / "test.parquet", index=False)
    for n, d in [("train", train), ("val", val), ("test", test)]:
        print(f"{n:5s} {len(d):7d} plays  seasons {sorted(int(s) for s in d.season.unique())}")


if __name__ == "__main__":
    build_dataset()
