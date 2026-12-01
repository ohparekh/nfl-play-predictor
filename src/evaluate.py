"""Evaluate every predictions file -> tables + figures for the report.

    python -m src.evaluate                       # all models, val + test
    python -m src.evaluate --ref two_stage__full # model the significance tests compare against

Writes results/{split}_metrics.csv, results/test_per_class.csv, results/test_strata.csv,
results/test_significance.csv, results/figures/*.png

Owner: Part 4 (Evaluation & Analysis). Only depends on results/predictions/* files, so it can be
developed against the starter predictions before Part 3's final models exist./
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, log_loss, precision_recall_fscore_support

from .config import FIGS, LABELS, N_CLASSES, PREDS, PROB_COLS, PROCESSED, RESULTS, SEED


def load_preds(split):
    return {f.stem: pd.read_parquet(f) for f in sorted((PREDS / split).glob("*.parquet"))}


# ---- metrics on arrays --------------------------------------------------------------------
def top_k_correct(y, P, k):
    return (np.argsort(-P, axis=1)[:, :k] == y[:, None]).any(axis=1)


def metrics(y, P):
    P = np.clip(P, 1e-12, 1)
    P = P / P.sum(1, keepdims=True)
    is_pass = y >= 3
    p_pass = P[:, 3:].sum(1)
    # direction accuracy GIVEN the true play type: argmax over that type's 3 columns
    dir_pred = np.where(is_pass, P[:, 3:].argmax(1), P[:, :3].argmax(1))
    return {
        "n": len(y),
        "top1": top_k_correct(y, P, 1).mean(),
        "top2": top_k_correct(y, P, 2).mean(),
        "log_loss": log_loss(y, P, labels=range(N_CLASSES)),
        "run_pass_acc": ((p_pass >= 0.5) == is_pass).mean(),
        "dir_acc_given_type": (dir_pred == y % 3).mean(),
    }


def game_bootstrap_ci(df, P, stat, n_boot=1000, seed=SEED):
    """95% CI resampling whole GAMES (plays in a game are correlated)."""
    rng = np.random.default_rng(seed)
    games = df["game_id"].to_numpy()
    uniq, inv = np.unique(games, return_inverse=True)
    idx_by_game = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    y = df["label"].to_numpy()
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([idx_by_game[g] for g in rng.integers(0, len(uniq), len(uniq))])
        vals.append(stat(y[pick], P[pick]))
    return np.percentile(vals, [2.5, 97.5])


def mcnemar(correct_a, correct_b):
    """Exact McNemar test on paired correctness. Returns (b, c, p-value)."""
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


# ---- report tables ------------------------------------------------------------------------
def metrics_table(preds, with_ci):
    rows = []
    for name, d in preds.items():
        y, P = d["label"].to_numpy(), d[PROB_COLS].to_numpy()
        r = {"model": name, **metrics(y, P)}
        if with_ci:
            for k, s in [("top1", lambda y, P: top_k_correct(y, P, 1).mean()),
                         ("top2", lambda y, P: top_k_correct(y, P, 2).mean())]:
                lo, hi = game_bootstrap_ci(d, P, s)
                r[f"{k}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        rows.append(r)
    return pd.DataFrame(rows).sort_values("top1", ascending=False)


def per_class(d):
    y, pred = d["label"], d[PROB_COLS].to_numpy().argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(N_CLASSES), zero_division=0)
    return pd.DataFrame({"class": LABELS, "precision": p, "recall": r, "f1": f, "support": s})


def strata_table(preds):
    test = pd.read_parquet(PROCESSED / "test.parquet")[["game_id", "play_id", "third_down",
                                                        "red_zone", "two_minute"]]
    rows = []
    for name, d in preds.items():
        d = d.merge(test, on=["game_id", "play_id"])
        for s in ["all", "third_down", "red_zone", "two_minute"]:
            sub = d if s == "all" else d[d[s] == 1]
            m = metrics(sub["label"].to_numpy(), sub[PROB_COLS].to_numpy())
            rows.append({"model": name, "stratum": s, "n": m["n"], "top1": m["top1"],
                         "top2": m["top2"]})
    return pd.DataFrame(rows).pivot(index="model", columns="stratum", values=["top1", "top2"])


def significance(preds, ref):
    a = preds[ref]
    ya, Pa = a["label"].to_numpy(), a[PROB_COLS].to_numpy()
    rows = []
    for name, d in preds.items():
        if name == ref:
            continue
        P = d[PROB_COLS].to_numpy()
        for k in [1, 2]:
            b, c, p = mcnemar(top_k_correct(ya, Pa, k), top_k_correct(ya, P, k))
            rows.append({"ref": ref, "other": name, "metric": f"top{k}",
                         "ref_only_right": b, "other_only_right": c, "p_value": p,
                         "significant_0.05": p < 0.05})
    return pd.DataFrame(rows)


def plot_confusion(d, name):
    cm = confusion_matrix(d["label"], d[PROB_COLS].to_numpy().argmax(1),
                          labels=range(N_CLASSES), normalize="true")
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(N_CLASSES), LABELS)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{name} (2026 test, row-normalized)")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig(FIGS / f"confusion_{name}.png", dpi=150); plt.close(fig)


def main(ref):
    FIGS.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200, "display.precision", 4)
    for split in ["val", "test"]:
        preds = load_preds(split)
        if not preds:
            print(f"no predictions for {split}"); continue
        t = metrics_table(preds, with_ci=(split == "test"))
        t.to_csv(RESULTS / f"{split}_metrics.csv", index=False)
        print(f"\n=== {split} ===\n{t.to_string(index=False)}")
    preds = load_preds("test")
    if not preds:
        return
    ref = ref if ref in preds else max(preds, key=lambda n: top_k_correct(
        preds[n]["label"].to_numpy(), preds[n][PROB_COLS].to_numpy(), 1).mean())
    pc = per_class(preds[ref]); pc.to_csv(RESULTS / "test_per_class.csv", index=False)
    st = strata_table(preds); st.to_csv(RESULTS / "test_strata.csv")
    sig = significance(preds, ref); sig.to_csv(RESULTS / "test_significance.csv", index=False)
    plot_confusion(preds[ref], ref)
    print(f"\n=== per-class ({ref}) ===\n{pc.to_string(index=False)}")
    print(f"\n=== strata ===\n{st.to_string()}")
    print(f"\n=== McNemar vs {ref} ===\n{sig.to_string(index=False)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="two_stage__full")
    main(ap.parse_args().ref)
