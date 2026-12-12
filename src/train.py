"""Train every experiment and save predictions for val (2025) and test (2026).

    python -m src.train                    # all experiments
    python -m src.train --only logreg__situation gbm6__full
    python -m src.train --quick            # subsample train data for fast iteration

Output contract (what Part 4 reads): results/predictions/{val,test}/{experiment}.parquet
with columns game_id, play_id, label, p0..p5.

Owner: Part 3 (Models). Add experiments to EXPERIMENTS below.
"""
import argparse
import time

import pandas as pd

from .config import FTN_FIRST_SEASON, KEY, PREDS, PROB_COLS, PROCESSED, SEED
from .features import FEATURE_SETS
from .models import MODELS

# name -> (model key, model kwargs, feature set, first training season)
EXPERIMENTS = {
    "majority":                     ("majority", {}, "situation", 2016),
    "team_tendency":                ("team_tendency", {}, "situation", 2016),
    "logreg__situation":            ("logreg", {'C': 0.1}, "situation", 2016),
    "logreg__situation+tendency":   ("logreg", {'C': 1}, "situation+tendency", 2016),
    "gbm6__situation+tendency":     ("gbm6", {"learning_rate": 0.06, "max_leaf_nodes": 37}, "situation+tendency", 2016),
    "two_stage__situation+tendency": ("two_stage", {"learning_rate": 0.01, "max_leaf_nodes": 90}, "situation+tendency", 2016),
    # FTN pre-snap charting only exists from 2022 -> train on 2022-2024
    "logreg__full":                 ("logreg", {'C': 0.001}, "full", FTN_FIRST_SEASON),
    "gbm6__full":                   ("gbm6", {"learning_rate": 0.06, "max_leaf_nodes": 10}, "full", FTN_FIRST_SEASON),
    "two_stage__full":              ("two_stage", {"learning_rate": 0.1, "max_leaf_nodes": 45}, "full", FTN_FIRST_SEASON),
    # full but 2016-2024
    "logreg__full_2016":                 ("logreg", {'C': 0.001}, "full", 2016),
    "gbm6__full_2016":                   ("gbm6", {"learning_rate": 0.06, "max_leaf_nodes": 10}, "full", 2016),
    "two_stage__full_2016":              ("two_stage", {"learning_rate": 0.1, "max_leaf_nodes": 45}, "full", 2016),
}


def save_preds(df, proba, split, name):
    out = df[KEY + ["label"]].copy()
    out[PROB_COLS] = proba
    (PREDS / split).mkdir(parents=True, exist_ok=True)
    out.to_parquet(PREDS / split / f"{name}.parquet", index=False)


def main(only=None, quick=False):
    train = pd.read_parquet(PROCESSED / "train.parquet")
    val = pd.read_parquet(PROCESSED / "val.parquet")
    test = pd.read_parquet(PROCESSED / "test.parquet")
    if quick:
        train = train.sample(min(50_000, len(train)), random_state=SEED)
    for name, (mkey, kw, fset, first) in EXPERIMENTS.items():
        if only and name not in only:
            continue
        t = time.time()
        tr = train[train.season >= first]
        model = MODELS[mkey](**kw).fit(tr, FEATURE_SETS[fset])
        for split, df in [("val", val), ("test", test)]:
            save_preds(df, model.predict_proba(df), split, name)
        print(f"{name:34s} trained on {len(tr):7d} plays in {time.time() - t:5.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.only, a.quick)
