"""Evaluate NFL play and direction predictions.

Final model: two_stage__full_2016, selected using 2025 validation data.

Usage:
    python -m src.evaluate

Evaluates all models on validation and test data, with detailed
analysis of the final model on the 2026 test set.

Outputs:
    - Validation and test performance metrics
    - Game-level bootstrap confidence intervals
    - Per-class and stratified performance
    - McNemar significance tests
    - Team and situation error analysis
    - Correct and incorrect example plays
    - Report-ready figures and calibration analysis

Owner: Part 4 (Evaluation & Analysis).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)

from .config import (
    FIGS,
    KEY,
    LABELS,
    N_CLASSES,
    PREDS,
    PROB_COLS,
    PROCESSED,
    RESULTS,
    SEED,
    TEST_DIR,
)


FINAL_MODEL = "two_stage__full_2016"
STRATA = ["third_down", "red_zone", "two_minute"]


# loading and validation
# load every model's predictions for a split.
def load_preds(split):
    folder = PREDS / split
    if not folder.exists():
        return {}

    return {
        f.stem: pd.read_parquet(f)
        for f in sorted(folder.glob("*.parquet"))
    }

# normalize probabilities to avoid issues
def normalize_probs(P):
    P = np.asarray(P, dtype=float)

    if P.ndim != 2 or P.shape[1] != N_CLASSES:
        raise ValueError(
            f"Expected probability array with {N_CLASSES} columns; "
            f"received shape {P.shape}."
        )

    if not np.isfinite(P).all():
        raise ValueError(
            "Predictions contain NaN or infinite probabilities."
        )

    if np.any(P < -1e-8) or np.any(P > 1 + 1e-8):
        raise ValueError(
            "Predictions contain probabilities outside [0, 1]."
        )

    row_sums = P.sum(axis=1, keepdims=True)

    if not np.allclose(row_sums, 1.0, atol=1e-5, rtol=0):
        raise ValueError(
            "Prediction probabilities do not sum to one."
        )

    # protect log-loss calculations from log(0)
    P = np.clip(P, 1e-12, 1.0)

    return P / P.sum(axis=1, keepdims=True)

# check prediction file columns, labels, keys, and probabilities
def validate_predictions(preds, split):
    required = set(KEY + ["label"] + PROB_COLS)

    for name, d in preds.items():
        missing = required - set(d.columns)
        if missing:
            raise ValueError(
                f"{split}/{name} is missing required columns: {sorted(missing)}"
            )

        if d[KEY].isna().any().any():
            raise ValueError(f"{split}/{name} contains missing play IDs.")

        if d.duplicated(KEY).any():
            raise ValueError(f"{split}/{name} contains duplicate game_id/play_id rows.")

        y = d["label"].to_numpy()
        if not np.isin(y, np.arange(N_CLASSES)).all():
            raise ValueError(f"{split}/{name} contains labels outside 0..{N_CLASSES - 1}.")

        normalize_probs(d[PROB_COLS].to_numpy())

def validate_split_alignment(preds, split):
    processed_path = PROCESSED / f"{split}.parquet"

    expected = pd.read_parquet(
        processed_path,
        columns=KEY + ["label"],
    )

    if expected.empty:
        raise ValueError(f"{split} dataset is empty.")

    if expected[KEY].isna().any().any():
        raise ValueError(f"{split} contains missing play IDs.")

    if expected.duplicated(KEY).any():
        raise ValueError(
            f"{split} contains duplicate processed play IDs."
        )

    expected = expected.set_index(KEY).sort_index()

    for name, d in preds.items():
        actual = d.set_index(KEY).sort_index()

        if not expected.index.equals(actual.index):
            raise ValueError(
                f"{split}/{name}: prediction play IDs do not "
                "match the processed dataset."
            )

        if not np.array_equal(
            expected["label"].to_numpy(),
            actual["label"].to_numpy(),
        ):
            raise ValueError(
                f"{split}/{name}: prediction labels do not "
                "match the processed dataset."
            )

    print(
        f"{split.upper()} validation passed: "
        f"{len(preds)} models, {len(expected):,} plays each."
    )

# return a boolean array indicating whether the true class is in the top k
def top_k_correct(y, P, k):
    P = normalize_probs(P)
    y = np.asarray(y, dtype=int)

    if not 1 <= k <= N_CLASSES:
        raise ValueError(f"Invalid value of k: {k}")

    order = np.argsort(-P, axis=1, kind="stable")

    return (order[:, :k] == y[:, None]).any(axis=1)

def metrics(y, P):
    P = normalize_probs(P)
    y = np.asarray(y, dtype=int)

    if len(y) == 0:
        return {
            "n": 0,
            "top1": np.nan,
            "top2": np.nan,
            "log_loss": np.nan,
            "run_pass_acc": np.nan,
            "dir_acc_given_type": np.nan,
        }

    is_pass = y >= 3
    p_pass = P[:, 3:].sum(axis=1)

    dir_pred = np.where(
        is_pass,
        P[:, 3:].argmax(axis=1),
        P[:, :3].argmax(axis=1),
    )

    return {
        "n": len(y),
        "top1": top_k_correct(y, P, 1).mean(),
        "top2": top_k_correct(y, P, 2).mean(),
        "log_loss": log_loss(y, P, labels=range(N_CLASSES)),
        "run_pass_acc": ((p_pass >= 0.5) == is_pass).mean(),
        "dir_acc_given_type": (dir_pred == y % 3).mean(),
    }

# 95% confidence interval by resampling whole games, not individual plays
def game_bootstrap_ci(df, P, stat, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    games = df["game_id"].to_numpy()
    unique_games, inverse = np.unique(games, return_inverse=True)

    if len(unique_games) == 0:
        return np.nan, np.nan

    idx_by_game = [
        np.flatnonzero(inverse == game_index)
        for game_index in range(len(unique_games))
    ]

    y = df["label"].to_numpy()
    values = []

    for _ in range(n_boot):
        selected_games = rng.integers(
            0, len(unique_games), size=len(unique_games)
        )
        selected_rows = np.concatenate(
            [idx_by_game[g] for g in selected_games]
        )
        values.append(stat(y[selected_rows], P[selected_rows]))

    return np.percentile(values, [2.5, 97.5])

# exact McNemar test on paired correctness arrays
def mcnemar(correct_a, correct_b):
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    p_value = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p_value

def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)

    if n == 0:
        return p_values

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted = np.maximum.accumulate(
        sorted_p * (n - np.arange(n))
    )

    adjusted = np.minimum(adjusted, 1.0)

    result = np.empty(n, dtype=float)
    result[order] = adjusted

    return result


# report tables
def metrics_table(preds, with_ci):
    rows = []

    for name, d in preds.items():
        y = d["label"].to_numpy()
        P = normalize_probs(d[PROB_COLS].to_numpy())

        row = {"model": name, **metrics(y, P)}

        if with_ci:
            for metric_name, k in [("top1", 1), ("top2", 2)]:
                stat = lambda yy, pp, k=k: top_k_correct(yy, pp, k).mean()
                lo, hi = game_bootstrap_ci(d, P, stat)
                row[f"{metric_name}_ci"] = f"[{lo:.6f}, {hi:.6f}]"

        rows.append(row)

    return pd.DataFrame(rows).sort_values("top1", ascending=False)


def per_class(d):
    y = d["label"].to_numpy()
    pred = normalize_probs(d[PROB_COLS].to_numpy()).argmax(axis=1)

    precision, recall, f1, support = precision_recall_fscore_support(
        y,
        pred,
        labels=range(N_CLASSES),
        zero_division=0,
    )

    return pd.DataFrame({
        "class": LABELS,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })

# calculate top-1/top-2 accuracy for the full test set and key subsets
def strata_table(preds):
    processed_path = PROCESSED / "test.parquet"
    if not processed_path.exists():
        raise FileNotFoundError(f"Could not find {processed_path}")

    test_columns = KEY + STRATA
    test = pd.read_parquet(processed_path)

    missing = set(test_columns) - set(test.columns)
    if missing:
        raise ValueError(f"Processed test data is missing columns: {sorted(missing)}")

    test = test[test_columns]

    if test.duplicated(KEY).any():
        raise ValueError("Processed test data contains duplicate play IDs.")

    rows = []

    for name, d in preds.items():
        merged = d.merge(
            test,
            on=KEY,
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        if (merged["_merge"] != "both").any():
            raise ValueError(
                f"{name} has predictions that do not match processed test plays."
            )

        merged = merged.drop(columns="_merge")

        for stratum in ["all"] + STRATA:
            subset = merged if stratum == "all" else merged[merged[stratum] == 1]

            result = metrics(
                subset["label"].to_numpy(),
                subset[PROB_COLS].to_numpy(),
            )

            rows.append({
                "model": name,
                "stratum": stratum,
                "n": result["n"],
                "top1": result["top1"],
                "top2": result["top2"],
            })

    return pd.DataFrame(rows).pivot(
        index="model",
        columns="stratum",
        values=["n", "top1", "top2"],
    )

# compare models with the reference after aligning by actual play IDs
def significance(preds, ref):
    if ref not in preds:
        raise ValueError(f"Reference model '{ref}' is missing from test predictions.")

    reference = preds[ref].set_index(KEY).sort_index()
    y_ref = reference["label"].to_numpy()
    P_ref = normalize_probs(reference[PROB_COLS].to_numpy())

    rows = []

    for name, d in preds.items():
        if name == ref:
            continue

        other = d.set_index(KEY).sort_index()

        # Paired significance tests require exactly the same plays.
        if not reference.index.equals(other.index):
            raise ValueError(
                f"Cannot compare {name} with {ref}: their game_id/play_id rows "
                "do not match exactly."
            )

        y_other = other["label"].to_numpy()
        if not np.array_equal(y_ref, y_other):
            raise ValueError(
                f"Cannot compare {name} with {ref}: labels differ for the same plays."
            )

        P_other = normalize_probs(other[PROB_COLS].to_numpy())

        for k in [1, 2]:
            ref_correct = top_k_correct(y_ref, P_ref, k)
            other_correct = top_k_correct(y_ref, P_other, k)

            b, c, p_value = mcnemar(ref_correct, other_correct)

            rows.append({
                "ref": ref,
                "other": name,
                "metric": f"top{k}",
                "ref_only_right": b,
                "other_only_right": c,
                "p_value": p_value,
                "significant_0.05": p_value < 0.05,
            })

    result = pd.DataFrame(rows)

    if not result.empty:
        result["p_value_holm"] = holm_adjust(
            result["p_value"].to_numpy()
        )

        result["significant_holm_0.05"] = (
            result["p_value_holm"] < 0.05
        )

    return result


# error analysis
# save individual mistakes and the most frequent true/predicted class pairs

def summarize_errors(details, group_column):
    summary = (
        details.groupby(group_column, observed=True)
        .agg(
            n=("correct", "size"),
            correct_predictions=("correct", "sum"),
            top1=("correct", "mean"),
            top2=("top2_correct", "mean"),
            mean_confidence=("confidence", "mean"),
        )
        .reset_index()
    )

    summary["incorrect_predictions"] = (
        summary["n"] - summary["correct_predictions"]
    )

    summary["error_rate"] = 1 - summary["top1"]

    return summary.sort_values(
        ["error_rate", "n"],
        ascending=[False, False],
    ).reset_index(drop=True)

def error_analysis(d):
    P = normalize_probs(d[PROB_COLS].to_numpy())
    y = d["label"].to_numpy(dtype=int)

    order = np.argsort(-P, axis=1, kind="stable")

    pred = order[:, 0]
    second_class = order[:, 1]

    # Individual prediction details.
    details = d[KEY + ["label"]].copy()

    details["true_class"] = [
        LABELS[i] for i in y
    ]

    details["predicted_class"] = [
        LABELS[i] for i in pred
    ]

    details["correct"] = pred == y

    details["top2_correct"] = (
        order[:, :2] == y[:, None]
    ).any(axis=1)

    details["confidence"] = P.max(axis=1)

    details["true_class_probability"] = (
        P[np.arange(len(y)), y]
    )

    details["second_choice"] = [
        LABELS[i] for i in second_class
    ]

    details["second_choice_probability"] = (
        P[np.arange(len(y)), second_class]
    )

    # Save probabilities for all six classes.
    for i, label in enumerate(LABELS):
        details[f"prob_{label}"] = P[:, i]

    # Attach pre-snap play context.
    context_columns = [
        "week",
        "posteam",
        "down",
        "ydstogo",
        "yardline_100",
        "score_differential",
        "third_down",
        "red_zone",
        "two_minute",
    ]

    context = pd.read_parquet(
        PROCESSED / "test.parquet",
        columns=KEY + context_columns,
    )

    details = details.merge(
        context,
        on=KEY,
        how="left",
        validate="one_to_one",
    )

    # Attach original play descriptions for interpretation.
    raw_path = TEST_DIR / "parsed_2026.csv"

    if raw_path.exists():
        raw = pd.read_csv(
            raw_path,
            usecols=KEY + ["desc"],
        )

        details = details.merge(
            raw,
            on=KEY,
            how="left",
            validate="one_to_one",
        )

    # 1. Individual incorrect predictions

    mistakes = details.loc[
        ~details["correct"]
    ].copy()

    mistakes = mistakes.sort_values(
        ["confidence", "true_class_probability"],
        ascending=[False, True],
    )

    mistakes.to_csv(
        RESULTS / "test_errors.csv",
        index=False,
    )

    # 2. Most common classification mistakes

    pairs = (
        mistakes.groupby(
            ["true_class", "predicted_class"]
        )
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    pairs.to_csv(
        RESULTS / "test_error_pairs.csv",
        index=False,
    )

    # 3. Performance by offensive team

    team_errors = summarize_errors(
        details,
        "posteam",
    )

    team_errors.to_csv(
        RESULTS / "test_errors_by_team.csv",
        index=False,
    )

    # 4. Performance by game situation

    situation_rows = []

    def add_situation(category, name, subset):
        n = len(subset)

        if n == 0:
            return

        situation_rows.append({
            "category": category,
            "situation": name,
            "n": n,
            "correct_predictions": int(
                subset["correct"].sum()
            ),
            "incorrect_predictions": int(
                (~subset["correct"]).sum()
            ),
            "top1": subset["correct"].mean(),
            "top2": subset["top2_correct"].mean(),
            "error_rate": 1 - subset["correct"].mean(),
            "mean_confidence": subset["confidence"].mean(),
        })

    # Overall performance.
    add_situation(
        "overall",
        "all",
        details,
    )

    # Performance by down.
    for down in [1, 2, 3, 4]:
        add_situation(
            "down",
            f"down_{down}",
            details[details["down"] == down],
        )

    # Performance by distance.
    add_situation(
        "distance",
        "short_1_to_3",
        details[
            details["ydstogo"].between(1, 3)
        ],
    )

    add_situation(
        "distance",
        "medium_4_to_6",
        details[
            details["ydstogo"].between(4, 6)
        ],
    )

    add_situation(
        "distance",
        "long_7_plus",
        details[details["ydstogo"] >= 7],
    )

    # Required game situations.
    for stratum in STRATA:
        add_situation(
            "stratum",
            stratum,
            details[details[stratum] == 1],
        )

    # Third-and-long is useful for the application demo.
    add_situation(
        "down_distance",
        "third_and_long",
        details[
            (details["down"] == 3)
            & (details["ydstogo"] >= 7)
        ],
    )

    situation_errors = pd.DataFrame(
        situation_rows
    ).sort_values(
        ["category", "error_rate"],
        ascending=[True, False],
    )

    situation_errors.to_csv(
        RESULTS / "test_errors_by_situation.csv",
        index=False,
    )

    # 5. Correct and incorrect example plays

    correct_examples = (
        details[details["correct"]]
        .sort_values("confidence", ascending=False)
        .head(3)
        .copy()
    )

    correct_examples["example_type"] = "correct"

    incorrect_examples = (
        mistakes.head(3).copy()
    )

    incorrect_examples["example_type"] = "incorrect"

    examples = pd.concat(
        [correct_examples, incorrect_examples],
        ignore_index=True,
    )

    examples.to_csv(
        RESULTS / "test_example_plays.csv",
        index=False,
    )

    return (
        mistakes,
        pairs,
        team_errors,
        situation_errors,
        examples,
    )


# figures

def plot_confusion(d, name):
    y = d["label"].to_numpy()
    pred = normalize_probs(d[PROB_COLS].to_numpy()).argmax(axis=1)

    cm = confusion_matrix(
        y,
        pred,
        labels=range(N_CLASSES),
        normalize="true",
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(N_CLASSES), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(N_CLASSES), LABELS)

    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(
                j,
                i,
                f"{cm[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > 0.5 else "black",
                fontsize=8,
            )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{name}: 2026 test confusion matrix (row-normalized)")
    fig.colorbar(image, ax=ax, label="Proportion of true class")
    fig.tight_layout()
    fig.savefig(FIGS / f"confusion_{name}.png", dpi=150)
    plt.close(fig)

# Top-1/top-2 accuracy with game bootstrap confidence intervals
def plot_topk(metrics_df):
    models = metrics_df["model"].tolist()
    y = np.arange(len(models))
    height = 0.36

    fig, ax = plt.subplots(figsize=(10, max(5, len(models) * 0.55)))

    for offset, metric_name, color in [
        (-height / 2, "top1", "tab:blue"),
        (height / 2, "top2", "tab:orange"),
    ]:
        values = metrics_df[metric_name].to_numpy()
        lower = []
        upper = []

        for ci in metrics_df[f"{metric_name}_ci"]:
            lo, hi = ci.strip("[]").split(",")
            lower.append(float(lo))
            upper.append(float(hi))

        xerr = np.vstack([
            np.maximum(0, values - np.array(lower)),
            np.maximum(0, np.array(upper) - values),
        ])

        ax.barh(
            y + offset,
            values,
            height=height,
            xerr=xerr,
            label=metric_name,
            color=color,
            capsize=3,
        )

    ax.set_yticks(y, models)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Accuracy")
    ax.set_title("2026 test accuracy with 95% game-bootstrap confidence intervals")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "test_topk_accuracy.png", dpi=150)
    plt.close(fig)


def plot_per_class(pc, name):
    x = np.arange(len(pc))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, pc["precision"], width, label="Precision")
    ax.bar(x, pc["recall"], width, label="Recall")
    ax.bar(x + width, pc["f1"], width, label="F1")

    ax.set_xticks(x, pc["class"], rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(f"{name}: 2026 test per-class performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / f"per_class_{name}.png", dpi=150)
    plt.close(fig)

# plot top-1 accuracy for the reference model across test subsets
def plot_strata(strata, name):
    if name not in strata.index:
        raise ValueError(
            f"Model '{name}' is missing from the strata table."
        )

    subset_names = [
        "all",
        "third_down",
        "red_zone",
        "two_minute",
    ]

    display_names = [
        "Overall",
        "Third down",
        "Red zone",
        "Two-minute",
    ]

    top1 = [
        strata.loc[name, ("top1", subset)]
        for subset in subset_names
    ]

    top2 = [
        strata.loc[name, ("top2", subset)]
        for subset in subset_names
    ]

    counts = [
        int(strata.loc[name, ("n", subset)])
        for subset in subset_names
    ]

    x = np.arange(len(subset_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    bars1 = ax.bar(
        x - width / 2,
        top1,
        width,
        label="Top-1 accuracy",
        color="tab:blue",
    )

    bars2 = ax.bar(
        x + width / 2,
        top2,
        width,
        label="Top-2 accuracy",
        color="tab:orange",
    )

    for bars in [bars1, bars2]:
        for bar in bars:
            value = bar.get_height()

            if np.isfinite(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.015,
                    f"{value:.1%}",
                    ha="center",
                    fontsize=9,
                )

    tick_labels = [
        f"{label}\n(n={count:,})"
        for label, count in zip(display_names, counts)
    ]

    ax.set_xticks(x, tick_labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title(
        f"{name}: 2026 Test Performance by Situation"
    )

    ax.yaxis.set_major_formatter(
        plt.matplotlib.ticker.PercentFormatter(1.0)
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGS / f"strata_{name}.png",
        dpi=200,
    )
    plt.close(fig)

# confidence versus observed accuracy
def plot_calibration(d, name, n_bins=10):
    P = normalize_probs(d[PROB_COLS].to_numpy())
    y = d["label"].to_numpy()

    confidence = P.max(axis=1)
    prediction = P.argmax(axis=1)
    correct = (prediction == y).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(confidence, bin_edges[1:-1], right=False)

    mean_confidence = []
    mean_accuracy = []
    counts = []

    for bin_index in range(n_bins):
        selected = bin_ids == bin_index
        if selected.any():
            mean_confidence.append(confidence[selected].mean())
            mean_accuracy.append(correct[selected].mean())
            counts.append(int(selected.sum()))

    ece = sum(
        (count / len(y)) * abs(conf - acc)
        for count, conf, acc in zip(counts, mean_confidence, mean_accuracy)
    )

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    ax.plot(
        mean_confidence,
        mean_accuracy,
        marker="o",
        label="Model",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(f"{name}: top-label calibration (ECE = {ece:.3f})")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGS / f"calibration_{name}.png", dpi=150)
    plt.close(fig)

    return ece


# main

def main(ref=FINAL_MODEL):
    if ref != FINAL_MODEL:
        raise ValueError(
            f"Final evaluation must use {FINAL_MODEL}."
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    pd.set_option("display.width", 200)
    pd.set_option("display.precision", 4)
    pd.set_option("display.max_columns", None)

    print("\n" + "=" * 70)
    print("NFL PLAY & DIRECTION PREDICTOR")
    print("FINAL MODEL EVALUATION")
    print("=" * 70)

    print(f"Final model: {ref}")
    print("Validation season: 2025")
    print("Test season: 2026")

    # Load and validate predictions
    val_preds = load_preds("val")
    test_preds = load_preds("test")

    if not val_preds:
        raise FileNotFoundError(
            "No validation predictions found."
        )

    if not test_preds:
        raise FileNotFoundError(
            "No test predictions found."
        )

    if set(val_preds) != set(test_preds):
        raise ValueError(
            "Validation and test model sets do not match."
        )

    if ref not in val_preds:
        raise ValueError(
            f"Final model '{ref}' is missing "
            "from validation predictions."
        )

    if ref not in test_preds:
        raise ValueError(
            f"Final model '{ref}' is missing "
            "from test predictions."
        )

    print("\nChecking prediction files...")

    validate_predictions(val_preds, "val")
    validate_predictions(test_preds, "test")

    validate_split_alignment(val_preds, "val")
    validate_split_alignment(test_preds, "test")

    # Validation and test metrics
    val_table = metrics_table(
        val_preds,
        with_ci=False,
    )

    test_table = metrics_table(
        test_preds,
        with_ci=True,
    )

    val_table.to_csv(
        RESULTS / "val_metrics.csv",
        index=False,
    )

    test_table.to_csv(
        RESULTS / "test_metrics.csv",
        index=False,
    )

    print("\nVALIDATION METRICS - 2025")
    print("-" * 70)
    print(val_table.to_string(index=False))

    print("\nTEST METRICS - 2026")
    print("-" * 70)
    print(test_table.to_string(index=False))

    reference = test_preds[ref]

    # Per-class metrics

    pc = per_class(reference)

    pc.to_csv(
        RESULTS / "test_per_class.csv",
        index=False,
    )

    print(f"\n3. PER-CLASS PERFORMANCE ({ref})")
    print("-" * 70)
    print(pc.to_string(index=False))

    # Stratified evaluation

    strata = strata_table(test_preds)

    strata.to_csv(
        RESULTS / "test_strata.csv"
    )

    print("\nSTRATIFIED TEST PERFORMANCE")
    print("-" * 70)
    print(strata.to_string())

    # Statistical significance

    sig = significance(test_preds, ref)

    sig.to_csv(
        RESULTS / "test_significance.csv",
        index=False,
    )

    print(f"\nMCNEMAR TESTS AGAINST {ref}")
    print("-" * 70)
    print(sig.to_string(index=False))

    # Error analysis

    (
        mistakes,
        error_pairs,
        team_errors,
        situation_errors,
        examples,
    ) = error_analysis(reference)

    print("\nERROR ANALYSIS")
    print("-" * 70)

    print("\nMost common classification mistakes:")
    print(
        error_pairs.head(10).to_string(index=False)
    )

    print("\nFive hardest offensive teams (n >= 100):")

    team_columns = [
        "posteam",
        "n",
        "top1",
        "top2",
        "error_rate",
    ]

    eligible_teams = team_errors[
        team_errors["n"] >= 100
    ]

    print(
        eligible_teams[team_columns]
        .head(5)
        .to_string(index=False)
    )

    print("\nPerformance by game situation:")

    situation_columns = [
        "category",
        "situation",
        "n",
        "top1",
        "top2",
        "error_rate",
    ]

    print(
        situation_errors[situation_columns]
        .to_string(index=False)
    )

    print("\nCorrect and incorrect example plays:")

    example_columns = [
        "example_type",
        "game_id",
        "play_id",
        "posteam",
        "down",
        "ydstogo",
        "true_class",
        "predicted_class",
        "confidence",
    ]

    print(
        examples[example_columns]
        .to_string(index=False)
    )

    # Generate report figures

    plot_topk(test_table)
    plot_confusion(reference, ref)
    plot_per_class(pc, ref)
    plot_strata(strata, ref)

    ece = plot_calibration(reference, ref)

    print("\nCALIBRATION")
    print("-" * 70)
    print(f"Top-label calibration ECE: {ece:.4f}")

    # 8. Final evaluation summary

    final_metrics = (
        test_table.set_index("model").loc[ref]
    )

    total_plays = len(reference)
    incorrect_plays = len(mistakes)
    correct_plays = total_plays - incorrect_plays

    print("\nFINAL MODEL SUMMARY")
    print("-" * 70)

    print(f"Model: {ref}")
    print(f"Total test plays: {total_plays:,}")
    print(f"Correct predictions: {correct_plays:,}")
    print(f"Incorrect predictions: {incorrect_plays:,}")
    print(
        f"Top-1 accuracy: "
        f"{final_metrics['top1']:.2%}"
    )
    print(
        f"Top-2 accuracy: "
        f"{final_metrics['top2']:.2%}"
    )
    print(
        f"Log loss: "
        f"{final_metrics['log_loss']:.4f}"
    )
    print(
        f"Run/pass accuracy: "
        f"{final_metrics['run_pass_acc']:.2%}"
    )
    print(
        f"Direction accuracy given type: "
        f"{final_metrics['dir_acc_given_type']:.2%}"
    )
    print(f"Calibration ECE: {ece:.4f}")
    print("\nSaved report tables to:")
    print(RESULTS)
    print("\nSaved report figures to:")
    print(FIGS)
    print("\nEvaluation completed successfully.")
    print("=" * 70)

if __name__ == "__main__":
    main()
