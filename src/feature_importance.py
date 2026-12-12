
"""Permutation feature importance for the final model on 2025 validation data."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import log_loss
from .config import PROCESSED, RESULTS, FIGS, SEED, VAL_SEASON, N_CLASSES
from .features import FEATURE_SETS
from .models import MODELS
from .train import EXPERIMENTS
from matplotlib.ticker import PercentFormatter

MODEL_NAME = "two_stage__full_2016"

def main():
    # load training and validation data only
    train = pd.read_parquet(PROCESSED / "train.parquet")
    val = pd.read_parquet(PROCESSED / "val.parquet")
    assert val["season"].nunique() == 1
    assert val["season"].iloc[0] == VAL_SEASON

    # Retrieve the final model configuration.
    model_type, model_kwargs, feature_set, first_season = (
        EXPERIMENTS[MODEL_NAME]
    )

    features = FEATURE_SETS[feature_set]

    # Use only eligible training seasons.
    tr = train[
        (train["season"] >= first_season)
        & (train["season"] < VAL_SEASON)
    ].copy()

    if tr.empty:
        raise ValueError("No eligible training data found.")

    model = MODELS[model_type](**model_kwargs)
    model.fit(tr, features)

    print(f"Model: {MODEL_NAME}")
    print(f"Hyperparameters: {model_kwargs}")
    print(f"Feature set: {feature_set}")
    print(f"Number of features: {len(features)}")
    print(f"Training plays: {len(tr):,}")
    print(f"Validation plays: {len(val):,}")
    print()

    y = val["label"].to_numpy()
    baseline_probs = model.predict_proba(val)
    baseline_top1 = np.mean(baseline_probs.argmax(axis=1) == y)
    baseline_logloss = log_loss(y, baseline_probs, labels=np.arange(N_CLASSES))

    print(f"Baseline top-1 accuracy: {baseline_top1:.4f}")
    print(f"Baseline log loss:       {baseline_logloss:.4f}")

    rng = np.random.default_rng(SEED)
    repeats = 5
    results = []

    for feature in features:
        accuracy_drops = []
        logloss_increases = []

        for _ in range(repeats):
            shuffled = val.copy()
            shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())

            probabilities = model.predict_proba(shuffled)

            shuffled_top1 = np.mean(probabilities.argmax(axis=1) == y)
            shuffled_logloss = log_loss(
                y, probabilities, labels=np.arange(N_CLASSES)
            )

            accuracy_drops.append(baseline_top1 - shuffled_top1)
            logloss_increases.append(shuffled_logloss - baseline_logloss)

        results.append({
            "feature": feature,
            "accuracy_drop_mean": np.mean(accuracy_drops),
            "accuracy_drop_std": np.std(accuracy_drops),
            "logloss_increase_mean": np.mean(logloss_increases),
            "logloss_increase_std": np.std(logloss_increases),
        })

        print(
            f"{feature:28s} "
            f"accuracy drop: {np.mean(accuracy_drops):+.5f} | "
            f"log-loss increase: {np.mean(logloss_increases):+.5f}"
        )

    results_df = pd.DataFrame(results).sort_values("accuracy_drop_mean", ascending=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS / "permutation_importance.csv", index=False)
    top = results_df.head(15).sort_values("accuracy_drop_mean")

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        top["feature"],
        top["accuracy_drop_mean"],
        xerr=top["accuracy_drop_std"],
        capsize=3,
        color="tab:blue",
        label="Mean ± 1 standard deviation"
    )

    ax.axvline(0, color="black", linewidth=1)

    ax.set_xlabel("Decrease in validation top-1 accuracy")
    ax.set_title(
        f"Permutation Feature Importance — {MODEL_NAME}\n"
        f"{VAL_SEASON} Validation | {repeats} Permutations per Feature"
    )

    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="x", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGS / f"permutation_importance_{MODEL_NAME}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nSaved:")
    print(RESULTS / "permutation_importance.csv")
    print(FIGS / f"permutation_importance_{MODEL_NAME}.png")

if __name__ == "__main__":
    main()
