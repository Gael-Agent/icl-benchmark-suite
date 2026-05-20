"""Generate figures for v2 benchmark report.

Reads JSON results from results/b{1,2,3,4}_*.json and produces PDF figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Style
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

COLOR_SYSTEM = "#1f77b4"
COLOR_BASELINE = "#ff7f0e"
COLOR_ORACLE = "#2ca02c"
COLOR_DEGRADED = "#d62728"
COLOR_NEUTRAL = "#888888"


def load_json(name: str) -> dict | None:
    path = RESULTS_DIR / name
    if not path.exists():
        print(f"  Warning: {path} not found, skipping")
        return None
    with open(path) as f:
        return json.load(f)


# ── B1: Surprise Detection ──────────────────────────────────────────


def fig_b1_roc_curve(data: dict) -> None:
    """Plot ROC curve for surprise-based novelty detection."""
    from sklearn.metrics import roc_curve, auc

    entities = data["per_entity"]
    labels = [int(e["label"]) for e in entities]
    scores = [e["global_surprise_avg"] for e in entities]

    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(
        fpr,
        tpr,
        color=COLOR_SYSTEM,
        lw=2,
        label=f"Surprise predictor (AUC = {roc_auc:.3f})",
    )
    ax.plot(
        [0, 1], [0, 1], color=COLOR_NEUTRAL, lw=1, ls="--", label="Random (AUC = 0.500)"
    )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("B1: Surprise Detection ROC Curve")
    ax.legend(loc="lower right")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    fig.savefig(FIGURES_DIR / "fig1_b1_roc.pdf")
    plt.close(fig)
    print("  fig1_b1_roc.pdf")


def fig_b1_score_distributions(data: dict) -> None:
    """Histogram of surprise scores for popular vs rare entities."""
    entities = data["per_entity"]
    popular_scores = [
        e["global_surprise_avg"] for e in entities if int(e["label"]) == 0
    ]
    rare_scores = [e["global_surprise_avg"] for e in entities if int(e["label"]) == 1]

    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(
        min(popular_scores + rare_scores),
        max(popular_scores + rare_scores),
        30,
    )
    ax.hist(
        popular_scores,
        bins=bins,
        alpha=0.6,
        label="Popular (known)",
        color=COLOR_BASELINE,
        edgecolor="white",
    )
    ax.hist(
        rare_scores,
        bins=bins,
        alpha=0.6,
        label="Rare (novel)",
        color=COLOR_SYSTEM,
        edgecolor="white",
    )
    ax.set_xlabel("Global Surprise (avg nats)")
    ax.set_ylabel("Count")
    ax.set_title("B1: Surprise Score Distributions")
    ax.legend()
    fig.savefig(FIGURES_DIR / "fig2_b1_distributions.pdf")
    plt.close(fig)
    print("  fig2_b1_distributions.pdf")


# ── B2: Memorization & Retrieval ────────────────────────────────────


def fig_b2_retrieval_metrics(data: dict) -> None:
    """Bar chart comparing system vs baselines for Hit@k and MRR."""
    m = data["metrics"]
    b = data["baselines"]

    metrics_names = ["Hit@1", "Hit@3", "MRR"]
    system_vals = [m["hit_at_1"], m["hit_at_3"], m["mrr"]]
    random_vals = [b["random_hit_at_1"], b["random_hit_at_3"], b["random_mrr"]]
    bm25_vals = [b["bm25_hit_at_1"], b["bm25_hit_at_3"], b["bm25_mrr"]]

    x = np.arange(len(metrics_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        x - width, random_vals, width, label="Random", color=COLOR_NEUTRAL, alpha=0.7
    )
    ax.bar(x, bm25_vals, width, label="BM25 (token overlap)", color=COLOR_BASELINE)
    ax.bar(x + width, system_vals, width, label="Our system", color=COLOR_SYSTEM)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.set_ylabel("Score")
    ax.set_title("B2: One-Shot Memorization & Retrieval")
    ax.legend()
    ax.set_ylim([0, 1.05])
    fig.savefig(FIGURES_DIR / "fig3_b2_retrieval.pdf")
    plt.close(fig)
    print("  fig3_b2_retrieval.pdf")


# ── B3: Negative Control ────────────────────────────────────────────


def fig_b3_forgetting(data: dict) -> None:
    """Line chart of retrieval accuracy across batches (catastrophic forgetting)."""
    batches = data["test4_catastrophic_forgetting"]["batches"]

    total_stored = [b["total_stored"] for b in batches]
    accuracy = [b["retrieval_accuracy"] for b in batches]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(total_stored, accuracy, "o-", color=COLOR_SYSTEM, lw=2, markersize=8)
    ax.axhline(
        y=1.0, color=COLOR_NEUTRAL, ls="--", lw=1, alpha=0.5, label="Perfect retention"
    )
    ax.set_xlabel("Total Facts Stored")
    ax.set_ylabel("Retrieval Accuracy (Hit@1)")
    ax.set_title("B3: Catastrophic Forgetting Test")
    ax.set_ylim([-0.05, 1.1])
    ax.legend()
    fig.savefig(FIGURES_DIR / "fig4_b3_forgetting.pdf")
    plt.close(fig)
    print("  fig4_b3_forgetting.pdf")


def fig_b3_summary(data: dict) -> None:
    """Summary bar chart of B3 metrics (handles incomplete data)."""
    fp_rate = data["test1_false_positive"]["false_positive_rate"]
    drift_delta = data["test2_drift"].get("auc_delta")
    false_ret = data["test3_retrieval_specificity"].get("false_retrieval_rate")

    names = ["False Positive\nRate"]
    values = [fp_rate]
    thresholds = [0.2]

    if drift_delta is not None:
        names.append("AUC Drift")
        values.append(abs(drift_delta))
        thresholds.append(0.05)
    if false_ret is not None:
        names.append("False Retrieval\nRate")
        values.append(false_ret)
        thresholds.append(0.2)

    fig, ax = plt.subplots(figsize=(5, 4))
    colors = [COLOR_DEGRADED if v > 0.2 else COLOR_SYSTEM for v in values]

    bars = ax.bar(names, values, color=colors, alpha=0.8)
    for i, thresh in enumerate(thresholds):
        ax.plot(
            [i - 0.4, i + 0.4], [thresh, thresh], color=COLOR_DEGRADED, ls="--", lw=1.5
        )

    ax.set_ylabel("Rate / Delta")
    ax.set_title("B3: Negative Control Summary")
    ax.set_ylim([0, max(values + thresholds) * 1.3])
    fig.savefig(FIGURES_DIR / "fig5_b3_summary.pdf")
    plt.close(fig)
    print("  fig5_b3_summary.pdf")


# ── B4: LLM-Augmented Reasoning ─────────────────────────────────────


def fig_b4_accuracy_comparison(data: dict) -> None:
    """Bar chart of LLM accuracy across conditions."""
    m = data["metrics"]

    conditions = ["Model Alone", "Model + System"]
    values = [m["rare_gen_bare_accuracy"], m["rare_gen_system_accuracy"]]
    colors = [COLOR_BASELINE, COLOR_SYSTEM]

    if m.get("rare_gen_oracle_accuracy") is not None:
        conditions.insert(1, "Model + Oracle")
        values.insert(1, m["rare_gen_oracle_accuracy"])
        colors.insert(1, COLOR_ORACLE)

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(conditions, values, color=colors, alpha=0.8)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.1%}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_ylabel("Accuracy")
    ax.set_title("B4: LLM-Augmented Reasoning (Rare Questions)")
    ax.set_ylim([0, max(values) * 1.35 if max(values) > 0 else 1.0])
    fig.savefig(FIGURES_DIR / "fig6_b4_accuracy.pdf")
    plt.close(fig)
    print("  fig6_b4_accuracy.pdf")


def fig_b4_noise(data: dict) -> None:
    """Bar chart comparing popular question accuracy with/without system."""
    m = data["metrics"]

    fig, ax = plt.subplots(figsize=(4, 4))
    conditions = ["Model Alone", "Model + System"]
    values = [m["popular_gen_bare_accuracy"], m["popular_gen_system_accuracy"]]
    colors = [COLOR_BASELINE, COLOR_SYSTEM]

    bars = ax.bar(conditions, values, color=colors, alpha=0.8)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.1%}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    penalty = m["noise_penalty"]
    ax.set_title(f"B4: Noise Test (Popular Questions)\nPenalty: {penalty:+.1%}")
    ax.set_ylabel("Accuracy")
    ax.set_ylim([0, max(values) * 1.35 if max(values) > 0 else 1.0])
    fig.savefig(FIGURES_DIR / "fig7_b4_noise.pdf")
    plt.close(fig)
    print("  fig7_b4_noise.pdf")


# ── Main ─────────────────────────────────────────────────────────────


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating v2 benchmark figures...")

    b1 = load_json("b1_surprise_detection.json")
    if b1:
        fig_b1_roc_curve(b1)
        fig_b1_score_distributions(b1)

    b2 = load_json("b2_memorization_retrieval.json")
    if b2:
        fig_b2_retrieval_metrics(b2)

    b3 = load_json("b3_negative_control.json")
    if b3:
        try:
            if b3["test4_catastrophic_forgetting"].get("batches"):
                fig_b3_forgetting(b3)
            fig_b3_summary(b3)
        except (KeyError, TypeError) as e:
            print(f"  Skipping B3 figures (incomplete data): {e}")

    b4 = load_json("b4_llm_augmented.json")
    if b4:
        fig_b4_accuracy_comparison(b4)
        fig_b4_noise(b4)

    print("Done.")


if __name__ == "__main__":
    main()
