"""Download + cache raw nflverse data and turn it into one row per labeled play.

    python -m src.data              # download everything (2016-2026) into data/raw/
    python -m src.data --refresh    # re-download the in-progress season (new weeks)

Owner: Part 1 (Data & Features). Others only call `load_plays()`.
"""
import argparse
import urllib.request

import numpy as np
import pandas as pd

from .config import (DIRECTIONS, FTN_FIRST_SEASON, NFLVERSE, RAW, TEST_SEASON,
                     TRAIN_SEASONS, VAL_SEASON)

ALL_SEASONS = TRAIN_SEASONS + [VAL_SEASON, TEST_SEASON]

PBP_COLS = [
    "game_id", "play_id", "season", "season_type", "week", "game_date", "posteam", "defteam",
    "home_team", "down", "ydstogo", "yardline_100", "goal_to_go", "qtr",
    "half_seconds_remaining", "game_seconds_remaining", "score_differential",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining", "shotgun", "no_huddle",
    "play_type", "play_type_nfl", "qb_scramble", "sack", "qb_spike", "qb_kneel",
    "two_point_attempt", "run_location", "pass_location", "desc", "fixed_drive",
    "order_sequence", "wp",
    # added by Part 1: drive context + environment
    "yards_gained", "qb_dropback", "roof", "surface", "temp", "wind", "weather", "stadium",
]
# Snaps that count toward drive context (sacks/scrambles/kneels/spikes are real snaps, so they
# advance the counters even though they are not training rows). Penalty "no_play"s don't.
SNAP_TYPES = ["run", "pass", "qb_kneel", "qb_spike"]
FTN_COLS = ["nflverse_game_id", "nflverse_play_id", "qb_location", "starting_hash",
            "n_offense_backfield", "n_defense_box", "is_motion", "is_no_huddle"]


def _download(url, dest, refresh=False):
    if dest.exists() and not refresh:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)
    return dest


def raw_pbp(season, refresh=False):
    p = _download(f"{NFLVERSE}/pbp/play_by_play_{season}.parquet",
                  RAW / f"play_by_play_{season}.parquet", refresh)
    return pd.read_parquet(p, columns=PBP_COLS)


def raw_ftn(season, refresh=False):
    """FTN pre-snap charting. Published weekly during the season (unlike NGS participation,
    which is only released after the season -> unusable for our 2026 test set)."""
    if season < FTN_FIRST_SEASON:
        return None
    p = _download(f"{NFLVERSE}/ftn_charting/ftn_charting_{season}.parquet",
                  RAW / f"ftn_charting_{season}.parquet", refresh)
    f = pd.read_parquet(p, columns=FTN_COLS).rename(
        columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
    # FTN uses "0"/0 for "not charted" (kickoffs etc.) -> missing
    for c in ["qb_location", "starting_hash"]:
        f[c] = f[c].replace("0", np.nan)
    for c in ["n_defense_box"]:
        f[c] = f[c].replace(0, np.nan)
    f = f.rename(columns={"is_no_huddle": "ftn_no_huddle"})
    return f.drop_duplicates(["game_id", "play_id"])


def nflverse_label(df):
    """Training label from nflverse's own run/pass location columns. Returns int 0..5 or -1.
    NOTE: the 2026 TEST labels must NOT come from here -- they come from our own parser +
    manual checks (src/parse_2026.py), because the final eval must use data we curated."""
    is_pass = (df["play_type"] == "pass").astype(int)
    loc = np.where(is_pass == 1, df["pass_location"], df["run_location"])
    d = pd.Series(loc, index=df.index).map({k: i for i, k in enumerate(DIRECTIONS)})
    return (is_pass * 3 + d).fillna(-1).astype(int)


def drive_context(df):
    """Pre-snap drive context for every snap, computed on the FULL snap stream (before the
    training filters drop sacks/scrambles/etc.). Only earlier snaps are used:
      drive_play_num   1 for the first snap of the drive, 2 for the second, ...
      prev_yards       yards_gained on the offense's previous snap in this drive (NaN on snap 1)
      plays_since_pass snaps since the offense's last dropback (pass/sack/scramble) in this
                       game; 1 = the previous snap was a dropback, NaN = no dropback yet
    """
    snap = df["play_type"].isin(SNAP_TYPES) & (df["two_point_attempt"] != 1)
    d = df.loc[snap, ["game_id", "posteam", "fixed_drive", "order_sequence", "yards_gained",
                      "qb_dropback"]].sort_values(["game_id", "order_sequence"])
    drive = d.groupby(["game_id", "fixed_drive"], sort=False)
    d["drive_play_num"] = drive.cumcount() + 1
    d["prev_yards"] = drive["yards_gained"].shift(1)
    game = [d["game_id"], d["posteam"]]
    idx = d.groupby(game, sort=False).cumcount().astype(float)
    last_db = idx.where(d["qb_dropback"] == 1).groupby(game, sort=False).shift(1)
    d["plays_since_pass"] = idx - last_db.groupby(game, sort=False).ffill()
    cols = ["drive_play_num", "prev_yards", "plays_since_pass"]
    return df.join(d[cols])


def load_plays(seasons, refresh=False):
    """One row per designed run/pass scrimmage play, with FTN columns joined (NaN if absent)
    and `label` (nflverse-derived, -1 if no direction).

    Excluded: 2-pt tries, spikes, kneels, QB scrambles (designed pass; direction isn't the
    play call), sacks (no direction), playoffs."""
    out = []
    for s in seasons:
        df = drive_context(raw_pbp(s, refresh and s == TEST_SEASON))
        df = df[(df.season_type == "REG") & df.play_type.isin(["run", "pass"])]
        df = df[(df.two_point_attempt != 1) & (df.qb_spike != 1) & (df.qb_kneel != 1)
                & (df.qb_scramble != 1) & (df.sack != 1) & df.down.notna()]
        ftn = raw_ftn(s, refresh and s == TEST_SEASON)
        if ftn is not None:
            df = df.merge(ftn, on=["game_id", "play_id"], how="left")
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    df["label"] = nflverse_label(df)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df.sort_values(["game_date", "game_id", "order_sequence"]).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download current season")
    a = ap.parse_args()
    for s in ALL_SEASONS:
        raw_pbp(s, a.refresh and s == TEST_SEASON)
        raw_ftn(s, a.refresh and s == TEST_SEASON)
    print("done ->", RAW)
