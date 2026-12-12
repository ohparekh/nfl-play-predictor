"""Learning curve for the final model using 2025 validation data only."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from .config import (
    PROCESSED,
    RESULTS,
    FIGS,
    SEED,
    VAL_SEASON,
)

from .features import FEATURE_SETS
from .models import MODELS
from .train import EXPERIMENTS


MODEL_NAME = "two_stage__full_2016"

TRAIN_FRACTIONS = [
    0.05,
    0.10,
    0.20,
    0.40,
    0.60,
    0.80,
    1.00,
]

# calculate top-1 and top-2 classification accuracy
def calculate_accuracy(actual, probabilities):
    predicted_top1 = probabilities.argmax(axis=1)
    predicted_top2 = np.argsort(
        probabilities, axis=1
    )[:, -2:]

    top1 = np.mean(predicted_top1 == actual)
    top2 = np.mean(np.any(predicted_top2 == actual[:, None], axis=1))
    return top1, top2


def main():

    # retrieve the finalized model configuration from train.py
    model_type, model_kwargs, feature_set, first_season = (EXPERIMENTS[MODEL_NAME])
    features = FEATURE_SETS[feature_set]

    # load training and validation data
    train = pd.read_parquet(PROCESSED / "train.parquet")
    val = pd.read_parquet(PROCESSED / "val.parquet")

    # confirm validation data belongs to 2025
    assert val["season"].nunique() == 1
    assert val["season"].iloc[0] == VAL_SEASON
    train = train[
        (train["season"] >= first_season)
        & (train["season"] < VAL_SEASON)
    ].copy()

    if train.empty:
        raise ValueError("No eligible training data found.")

    shuffled_train = train.sample(frac=1, random_state=SEED)

    total_samples = len(train)
    actual_val = val["label"].to_numpy()
    results = []

    print(f"Model: {MODEL_NAME}")
    print(f"Hyperparameters: {model_kwargs}")
    print(f"Feature set: {feature_set}")
    print(f"Number of features: {len(features)}")
    print(f"Eligible training plays: {total_samples:,}")
    print(f"Validation plays: {len(val):,}")
    print()

    for fraction in TRAIN_FRACTIONS:
        n_samples = max(1, int(round(total_samples * fraction)))

        if fraction == 1.0:
            tr = train.copy()
        else:
            tr = shuffled_train.iloc[:n_samples].sort_index().copy()

        # create a fresh model for each training fraction
        model = MODELS[model_type](**model_kwargs)
        model.fit(tr, features)

        # calculate training accuracy
        train_probabilities = model.predict_proba(tr)
        train_top1, train_top2 = calculate_accuracy(
            tr["label"].to_numpy(),
            train_probabilities
        )

        # calculate validation accuracy
        val_probabilities = model.predict_proba(val)
        val_top1, val_top2 = calculate_accuracy(actual_val, val_probabilities)

        results.append({
            "model": MODEL_NAME,
            "training_fraction": fraction,
            "first_training_season": first_season,
            "last_training_season": int(train["season"].max()),
            "training_plays": len(tr),
            "validation_plays": len(val),
            "train_top1_accuracy": train_top1,
            "train_top2_accuracy": train_top2,
            "top1_accuracy": val_top1,
            "top2_accuracy": val_top2,
        })

        print(
            f"Training fraction: {fraction:>5.0%} | "
            f"Plays: {len(tr):>7,} | "
            f"Train Top-1: {train_top1:.4f} | "
            f"Val Top-1: {val_top1:.4f} | "
            f"Train Top-2: {train_top2:.4f} | "
            f"Val Top-2: {val_top2:.4f}"
        )

    # save
    results_df = pd.DataFrame(results)
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS / "learning_curve.csv"
    results_df.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5.5)
    )

    plot_configs = [
        (
            axes[0],
            "train_top1_accuracy",
            "top1_accuracy",
            "Top-1 Accuracy"
        ),
        (
            axes[1],
            "train_top2_accuracy",
            "top2_accuracy",
            "Top-2 Accuracy"
        ),
    ]

    x = results_df["training_plays"]

    for ax, train_col, val_col, title in plot_configs:
        ax.plot(
            x,
            results_df[train_col],
            marker="o",
            linestyle="--",
            linewidth=2,
            color="tab:blue",
            label="Training accuracy"
        )
        ax.plot(
            x,
            results_df[val_col],
            marker="o",
            linewidth=2,
            color="tab:orange",
            label="Validation accuracy"
        )

        for n, accuracy in zip(x, results_df[val_col]):
            ax.annotate(
                f"{accuracy:.2%}",
                (n, accuracy),
                textcoords="offset points",
                xytext=(0, -15),
                ha="center",
                fontsize=8
            )

        values = results_df[
            [train_col, val_col]
        ].to_numpy()

        lower = values.min()
        upper = values.max()

        padding = max(
            (upper - lower) * 0.15,
            0.005
        )

        ax.set_ylim(
            max(0, lower - padding),
            min(1, upper + padding)
        )

        ax.set_title(title)
        ax.set_xlabel("Number of training plays")
        ax.set_ylabel("Accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"Learning Curve — {MODEL_NAME}\n"
        f"Validation Season: {VAL_SEASON}",
        fontsize=14,
        fontweight="bold"
    )

    fig.tight_layout()
    figure_path = FIGS / f"learning_curve_{MODEL_NAME}.png"

    fig.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    print("\nSaved:")
    print(csv_path)
    print(figure_path)

if __name__ == "__main__":
    main()