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

# ---- Part 1 additions (each group is tried on top of `full`, see docs/part1_data.md) ----
DEF_WINDOW = 300
DEFENSE = [f"dtend_{i}" for i in range(N_CLASSES)]          # classes ALLOWED by defteam
DRIVE = ["drive_play_num", "prev_yards", "plays_since_pass"]  # computed in data.drive_context
TEND100 = [f"tend100_{i}" for i in range(N_CLASSES)] + ["tend_pass_same_down"]
TEND1000 = [f"tend1000_{i}" for i in range(N_CLASSES)] + ["tend_pass_same_down"]
SIT_WINDOW = 100  # offense's last N labeled plays IN THAT SITUATION
SIT_TEND = ([f"tend3l_{i}" for i in range(N_CLASSES)]         # 3rd down, 7+ to go
            + [f"tendrz_{i}" for i in range(N_CLASSES)])      # red zone (inside the 20)
ENV = ["roof_outdoors", "roof_dome", "roof_closed", "roof_open", "surface_grass", "temp", "wind"]

FULL = SITUATION + TENDENCY + PREV + FTN
BASE_FULL = SITUATION + PREV + FTN  # `full` minus the offense tendency block (window sweep)

FEATURE_SETS = {
    "situation": SITUATION,
    "situation+tendency": SITUATION + TENDENCY + PREV,
    "full": FULL,
    # one-group-at-a-time ablations over `full` (all trained on 2022+)
    "full+defense": FULL + DEFENSE,
    "full+drive": FULL + DRIVE,
    "full_tend100": BASE_FULL + TEND100,    # window sweep: 300 is `full` itself
    "full_tend1000": BASE_FULL + TEND1000,
    "full+sit_tend": FULL + SIT_TEND,
    "full+env": FULL + ENV,
    # everything that helped on val 2025 (GBM6, trained 2022-2024): offense window 100,
    # defense tendencies, drive context. Dropped: situational tendencies, environment.
    "final": BASE_FULL + TEND100 + DEFENSE + DRIVE,
}


def _situation(df):
    df["two_minute"] = (df["half_seconds_remaining"] <= 120).astype(int)
    df["is_home"] = (df["posteam"] == df["home_team"]).astype(int)
    return df


def _onehot(df, mask=None):
    """Class one-hot of labeled rows (NaN for unlabeled rows / rows outside `mask`)."""
    onehot = pd.DataFrame(np.nan, index=df.index, columns=range(N_CLASSES))
    lab = df["label"] >= 0
    if mask is not None:
        lab &= mask
    for i in range(N_CLASSES):
        onehot.loc[lab, i] = (df.loc[lab, "label"] == i).astype(float)
    return onehot


def _rolling_rates(df, by, window, prefix, min_periods=30):
    """Class rates over the previous `window` rows of team `by`, current row EXCLUDED
    (shift(1) before rolling). df must be in chronological order."""
    g = _onehot(df).groupby(df[by])
    roll = g.transform(lambda s: s.shift(1).rolling(window, min_periods=min_periods).mean())
    for i in range(N_CLASSES):
        df[f"{prefix}{i}"] = roll[i]
    return df


def _situational_rates(df, mask, prefix, window=SIT_WINDOW, min_periods=20):
    """Offense's class rates over its previous `window` labeled plays that were in situation
    `mask`, available on EVERY row. Leak-free: rates use only masked plays, then shift(1) +
    forward-fill within team, so a row only ever sees masked plays strictly before it."""
    oh = _onehot(df, mask)
    sit = oh.notna().all(axis=1)
    rates = (oh[sit].groupby(df.loc[sit, "posteam"])
             .transform(lambda s: s.rolling(window, min_periods=min_periods).mean()))
    rates = rates.reindex(df.index)               # NaN on non-situation rows
    team = df["posteam"]
    rates = rates.groupby(team).shift(1).groupby(team).ffill()
    for i in range(N_CLASSES):
        df[f"{prefix}{i}"] = rates[i]
    return df


def _tendencies(df):
    """Rolling class rates of this offense over its previous TENDENCY_WINDOW labeled plays
    (crosses season boundaries on purpose -> early-season plays still have history)."""
    lab = df["label"] >= 0
    df = _rolling_rates(df, "posteam", TENDENCY_WINDOW, "tend_")
    # pass rate of this offense on the same down, last 100 plays on that down
    is_pass = (df["label"] >= 3).astype(float).where(lab)
    df["tend_pass_same_down"] = is_pass.groupby([df["posteam"], df["down"]]).transform(
        lambda s: s.shift(1).rolling(100, min_periods=10).mean())
    return df


def _extra_tendencies(df):
    """Part 1 additions: defense tendencies, window sweep, situational offense tendencies."""
    df = _rolling_rates(df, "defteam", DEF_WINDOW, "dtend_")
    df = _rolling_rates(df, "posteam", 100, "tend100_")
    df = _rolling_rates(df, "posteam", 1000, "tend1000_")
    third_long = (df["down"] == 3) & (df["ydstogo"] >= 7)
    df = _situational_rates(df, third_long, "tend3l_")
    df = _situational_rates(df, df["yardline_100"] <= 20, "tendrz_")
    return df


def _mode(s):
    return s.mode().iat[0] if s.notna().any() else pd.NA


def _environment(df):
    """roof / surface / temp / wind, cleaned. Raw 2026 pbp has a blank `surface` on most games
    and NaN temp/wind on most games, but the free-text kickoff `weather` field is usually there."""
    for r in ["outdoors", "dome", "closed", "open"]:
        df[f"roof_{r}"] = (df["roof"] == r).astype(float).where(df["roof"].notna())
    # surface: normalize, then fill blanks from the same stadium (else the home team's usual
    # surface). A stadium's playing surface is fixed and known before kickoff.
    surf = df["surface"].astype("string").str.strip().str.lower().replace("", pd.NA)
    surf = surf.fillna(df["stadium"].map(surf.groupby(df["stadium"]).agg(_mode)))
    surf = surf.fillna(df["home_team"].map(surf.groupby(df["home_team"]).agg(_mode)))
    df["surface_grass"] = (surf == "grass").astype(float).where(surf.notna())
    # temp / wind: nflverse columns, else parse the kickoff weather string
    w = df["weather"].astype("string")
    temp = pd.to_numeric(w.str.extract(r"Temp:\s*(-?\d+)", expand=False), errors="coerce")
    wind = pd.to_numeric(w.str.extract(r"(?i)Wind:\D*?(\d+)\s*mph", expand=False), errors="coerce")
    df["temp"] = df["temp"].astype(float).fillna(temp.astype(float))
    df["wind"] = df["wind"].astype(float).fillna(wind.astype(float))
    indoor = df["roof"].isin(["dome", "closed"])
    df.loc[indoor, "wind"] = 0.0      # no wind indoors
    df.loc[indoor, "temp"] = 68.0     # climate-controlled ("Controlled Climate Temp: 68° F")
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
    df = _extra_tendencies(df)
    df = _environment(df)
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
