"""Generate all figures for the v1 benchmark report."""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    }
)

VANILLA_COLOR = "#4C72B0"
V1_COLOR = "#DD8452"
BASELINE_COLOR = "#55A868"
RANDOM_COLOR = "#C44E52"
ACCENT = "#8172B3"


# ════════════════════════════════════════════════════════════════════════
# Figure 1: Aggregate benchmark comparison (vanilla vs v1)
# ════════════════════════════════════════════════════════════════════════


def fig1_aggregate_comparison():
    benchmarks = [
        "BBH\n(3 tasks)",
        "BBEH\n(3 tasks)",
        "CL-bench\n(20 tasks)",
        "LongICLBench\n(GoEmotion R1)",
    ]
    vanilla = [0.0, 20.0, 60.0, 5.0]
    v1 = [0.0, 20.0, 60.0, 0.0]

    x = np.arange(len(benchmarks))
    w = 0.35

    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    bars1 = ax.bar(
        x - w / 2,
        vanilla,
        w,
        label="Vanilla",
        color=VANILLA_COLOR,
        edgecolor="white",
        linewidth=0.5,
    )
    bars2 = ax.bar(
        x + w / 2,
        v1,
        w,
        label="v1 (retrieval)",
        color=V1_COLOR,
        edgecolor="white",
        linewidth=0.5,
    )

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Vanilla vs v1 Across Benchmarks")
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks)
    ax.set_ylim(0, 75)
    ax.legend(loc="upper left")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add value labels
    for bar in bars1:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    for bar in bars2:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    fig.savefig(FIG_DIR / "fig1_aggregate_comparison.pdf")
    plt.close(fig)
    print("  fig1_aggregate_comparison.pdf")


# ════════════════════════════════════════════════════════════════════════
# Figure 2: BBH baseline comparison (log scale bar chart)
# ════════════════════════════════════════════════════════════════════════


def fig2_bbh_baselines():
    models = [
        "Random",
        "Falcon 7B",
        "LLaMA-1 7B",
        "PaLM 8B",
        "Pythia-160M\n(3rd party)",
        "Pythia-160M\n(ours)",
    ]
    accs = [25.7, 28.0, 30.3, 32.5, 2.2, 0.0]
    colors = [
        RANDOM_COLOR,
        BASELINE_COLOR,
        BASELINE_COLOR,
        BASELINE_COLOR,
        ACCENT,
        V1_COLOR,
    ]

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    bars = ax.barh(
        models, accs, color=colors, edgecolor="white", linewidth=0.5, height=0.6
    )

    ax.set_xlabel("Accuracy (%)")
    ax.set_title("BBH: Published Baselines vs Pythia-160M")
    ax.set_xlim(0, 40)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{acc:.1f}%",
            va="center",
            fontsize=7,
        )

    ax.axvline(x=25.7, color=RANDOM_COLOR, linestyle="--", linewidth=0.8, alpha=0.5)
    ax.text(26.2, -0.6, "random", fontsize=6, color=RANDOM_COLOR, alpha=0.7)

    fig.savefig(FIG_DIR / "fig2_bbh_baselines.pdf")
    plt.close(fig)
    print("  fig2_bbh_baselines.pdf")


# ════════════════════════════════════════════════════════════════════════
# Figure 3: BBEH baseline comparison
# ════════════════════════════════════════════════════════════════════════


def fig3_bbeh_baselines():
    models = [
        "Random",
        "Llama 3.1\n8B Instruct",
        "Gemma2\n27B IT",
        "GPT-4o",
        "o3-mini\n(high)",
        "Pythia-160M\n(ours)",
    ]
    accs = [2.4, 3.6, 4.0, 6.0, 44.8, 0.0]  # harmonic mean
    colors = [
        RANDOM_COLOR,
        BASELINE_COLOR,
        BASELINE_COLOR,
        BASELINE_COLOR,
        BASELINE_COLOR,
        V1_COLOR,
    ]

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    bars = ax.barh(
        models, accs, color=colors, edgecolor="white", linewidth=0.5, height=0.6
    )

    ax.set_xlabel("Harmonic Mean Accuracy (%)")
    ax.set_title("BBEH: Published Baselines vs Pythia-160M")
    ax.set_xlim(0, 55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, acc in zip(bars, accs):
        label = f"{acc:.1f}%" if acc > 0 else "0.0%*"
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=7,
        )

    fig.text(
        0.5,
        -0.02,
        "*Harmonic mean not computable (0% on buggy tables collapses it). Micro avg = 20% on 3 tasks.",
        ha="center",
        fontsize=6,
        style="italic",
        color="gray",
    )

    fig.savefig(FIG_DIR / "fig3_bbeh_baselines.pdf")
    plt.close(fig)
    print("  fig3_bbeh_baselines.pdf")


# ════════════════════════════════════════════════════════════════════════
# Figure 4: CL-bench task-level results (paired dot plot)
# ════════════════════════════════════════════════════════════════════════


def fig4_clbench_tasks():
    with open(RESULTS_DIR / "clbench_results.json") as f:
        data = json.load(f)

    tasks = data["results"]
    task_ids = [t["task_id"] for t in tasks]
    vanilla_scores = [t["vanilla_score"] for t in tasks]
    v1_scores = [t["v1_score"] for t in tasks]
    ctx_lens = [t["context_length"] for t in tasks]

    # Sort by context length
    order = np.argsort(ctx_lens)
    task_ids = [task_ids[i] for i in order]
    vanilla_scores = [vanilla_scores[i] for i in order]
    v1_scores = [v1_scores[i] for i in order]
    ctx_lens = [ctx_lens[i] for i in order]

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    y = np.arange(len(task_ids))

    # Color-code: green if improved, red if degraded, gray if same
    for i in range(len(task_ids)):
        v, v1 = vanilla_scores[i], v1_scores[i]
        if v1 > v:
            color = "#2ca02c"  # improved
        elif v1 < v:
            color = "#d62728"  # degraded
        else:
            color = "#888888"  # same

        ax.plot([v, v1], [y[i], y[i]], color=color, linewidth=1.5, alpha=0.6)
        ax.scatter(v, y[i], color=VANILLA_COLOR, s=30, zorder=5, marker="o")
        ax.scatter(v1, y[i], color=V1_COLOR, s=30, zorder=5, marker="s")

    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{tid} ({cl}t)" for tid, cl in zip(task_ids, ctx_lens)], fontsize=6.5
    )
    ax.set_xlabel("Score (0=FAIL, 1=PASS)")
    ax.set_title("CL-bench: Per-Task Vanilla vs v1 (sorted by context length)")
    ax.set_xlim(-0.15, 1.15)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["FAIL", "PASS"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    vanilla_patch = plt.Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=VANILLA_COLOR,
        markersize=6,
        label="Vanilla",
    )
    v1_patch = plt.Line2D(
        [0],
        [0],
        marker="s",
        color="w",
        markerfacecolor=V1_COLOR,
        markersize=6,
        label="v1",
    )
    improved_line = plt.Line2D([0], [0], color="#2ca02c", linewidth=2, label="Improved")
    degraded_line = plt.Line2D([0], [0], color="#d62728", linewidth=2, label="Degraded")
    ax.legend(
        handles=[vanilla_patch, v1_patch, improved_line, degraded_line],
        loc="lower right",
        fontsize=7,
    )

    fig.savefig(FIG_DIR / "fig4_clbench_tasks.pdf")
    plt.close(fig)
    print("  fig4_clbench_tasks.pdf")


# ════════════════════════════════════════════════════════════════════════
# Figure 5: CL-bench quartile analysis
# ════════════════════════════════════════════════════════════════════════


def fig5_clbench_quartiles():
    with open(RESULTS_DIR / "clbench_results.json") as f:
        data = json.load(f)

    quartiles = data["summary"]["quartile_breakdown"]
    labels = [
        f"Q{q['quartile']}\n({q['min_length']}–{q['max_length']})" for q in quartiles
    ]
    vanilla_rates = [q["vanilla_rate"] * 100 for q in quartiles]
    v1_rates = [q["v1_rate"] * 100 for q in quartiles]

    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    ax.bar(
        x - w / 2,
        vanilla_rates,
        w,
        label="Vanilla",
        color=VANILLA_COLOR,
        edgecolor="white",
    )
    ax.bar(x + w / 2, v1_rates, w, label="v1", color=V1_COLOR, edgecolor="white")

    ax.set_ylabel("Solving Rate (%)")
    ax.set_title("CL-bench: Accuracy by Context Length Quartile")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Delta annotations
    for i, (vr, v1r) in enumerate(zip(vanilla_rates, v1_rates)):
        delta = v1r - vr
        if delta != 0:
            color = "#2ca02c" if delta > 0 else "#d62728"
            ax.text(
                x[i],
                max(vr, v1r) + 2,
                f"{delta:+.0f}%",
                ha="center",
                fontsize=7,
                color=color,
                fontweight="bold",
            )

    fig.savefig(FIG_DIR / "fig5_clbench_quartiles.pdf")
    plt.close(fig)
    print("  fig5_clbench_quartiles.pdf")


# ════════════════════════════════════════════════════════════════════════
# Figure 6: LongICLBench baseline comparison
# ════════════════════════════════════════════════════════════════════════


def fig6_longiclbench_baselines():
    models = [
        "Mamba-2.8B",
        "Gemma-7B",
        "Pythia-160M\n(ours, v1)",
        "Pythia-160M\n(ours, vanilla)",
        "RWKV-5 7B",
        "Qwen-1.5 7B",
        "GPT-4o",
        "Claude3-Opus",
        "GPT-4-turbo",
    ]
    accs = [0.0, 0.0, 0.0, 5.0, 8.8, 14.8, 23.0, 25.8, 36.5]
    colors = [
        BASELINE_COLOR,
        BASELINE_COLOR,
        V1_COLOR,
        VANILLA_COLOR,
        BASELINE_COLOR,
        BASELINE_COLOR,
        BASELINE_COLOR,
        BASELINE_COLOR,
        BASELINE_COLOR,
    ]

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    bars = ax.barh(
        models, accs, color=colors, edgecolor="white", linewidth=0.5, height=0.6
    )

    ax.set_xlabel("GoEmotion R1 Accuracy (%)")
    ax.set_title("LongICLBench: Published Baselines vs Pythia-160M")
    ax.set_xlim(0, 42)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, acc in zip(bars, accs):
        label = f"{acc:.1f}%"
        ax.text(
            bar.get_width() + 0.4,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=7,
        )

    fig.savefig(FIG_DIR / "fig6_longiclbench_baselines.pdf")
    plt.close(fig)
    print("  fig6_longiclbench_baselines.pdf")


# ════════════════════════════════════════════════════════════════════════
# Figure 7: Joker validation — training budget vs convergence
# ════════════════════════════════════════════════════════════════════════


def fig7_joker_convergence():
    steps = [10, 50]
    f1_scores = [0.0, 0.0]
    detection_rates = [0.0, 0.0]
    projected_steps = [100, 200, 500, 1000]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, 2.8))

    # Left: F1 vs training steps
    ax1.plot(
        steps,
        f1_scores,
        "o-",
        color=V1_COLOR,
        markersize=6,
        linewidth=1.5,
        label="Observed",
    )
    ax1.plot(
        projected_steps,
        [None] * len(projected_steps),
        "x",
        color="gray",
        markersize=6,
        alpha=0.5,
    )
    for s in projected_steps:
        ax1.axvline(x=s, color="gray", linestyle=":", linewidth=0.5, alpha=0.3)

    ax1.set_xlabel("Steps per sentence")
    ax1.set_ylabel("Joker F1")
    ax1.set_title("Joker F1 vs Training Budget")
    ax1.set_xlim(0, 1050)
    ax1.set_ylim(-0.05, 1.05)
    ax1.axhline(
        y=0.05,
        color=RANDOM_COLOR,
        linestyle="--",
        linewidth=0.8,
        label="Detection threshold",
    )
    ax1.legend(fontsize=7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Add "?" for projected
    ax1.text(
        550, 0.5, "?", fontsize=20, ha="center", va="center", color="gray", alpha=0.4
    )
    ax1.text(
        550,
        0.35,
        "GPU needed",
        fontsize=7,
        ha="center",
        va="center",
        color="gray",
        alpha=0.6,
    )

    # Right: Training time scaling
    step_range = np.array([10, 50, 100, 200, 500, 1000])
    # 8 sentences (5 pos + 3 neg), 12.8 sec/step
    time_per_fact_min = step_range * 8 * 12.8 / 60  # approximate
    ax2.plot(
        step_range[:2],
        time_per_fact_min[:2],
        "o-",
        color=V1_COLOR,
        markersize=6,
        linewidth=1.5,
        label="CPU (observed)",
    )
    ax2.plot(
        step_range[2:],
        time_per_fact_min[2:],
        "o--",
        color=V1_COLOR,
        markersize=4,
        linewidth=1,
        alpha=0.4,
        label="CPU (projected)",
    )

    # GPU estimate: ~50x speedup
    gpu_time = time_per_fact_min / 50
    ax2.plot(
        step_range,
        gpu_time,
        "s-",
        color=BASELINE_COLOR,
        markersize=4,
        linewidth=1,
        label="GPU (estimated)",
    )

    ax2.set_xlabel("Steps per sentence")
    ax2.set_ylabel("Time per fact (min)")
    ax2.set_title("Training Time Scaling")
    ax2.set_yscale("log")
    ax2.legend(fontsize=6, loc="upper left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Annotate key points
    ax2.annotate(
        "69 min",
        xy=(50, time_per_fact_min[1]),
        xytext=(80, time_per_fact_min[1] * 1.5),
        fontsize=6,
        arrowprops=dict(arrowstyle="->", lw=0.5),
        color=V1_COLOR,
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_joker_convergence.pdf")
    plt.close(fig)
    print("  fig7_joker_convergence.pdf")


# ════════════════════════════════════════════════════════════════════════
# Figure 8: Architecture diagram (text-based)
# ════════════════════════════════════════════════════════════════════════


def fig8_architecture():
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title(
        "Surprise Predictor v1 Architecture", fontsize=10, fontweight="bold", pad=10
    )

    # Boxes
    boxes = {
        "Global Model\n(Frozen Pythia-160M)": (0.5, 4.0, 2.5, 1.2),
        "Local Model\n(LoRA Pythia-160M)": (0.5, 2.0, 2.5, 1.2),
        "Knowledge Graph\n(FAISS)": (4.0, 3.0, 2.2, 1.2),
        "Joker Mechanism": (7.0, 4.0, 2.5, 1.2),
        "Retrieval Pipeline\n(direct / joker)": (7.0, 2.0, 2.5, 1.2),
    }

    box_colors = {
        "Global Model\n(Frozen Pythia-160M)": "#B8D4E3",
        "Local Model\n(LoRA Pythia-160M)": "#F4D6A0",
        "Knowledge Graph\n(FAISS)": "#B8E3C4",
        "Joker Mechanism": "#E3B8D4",
        "Retrieval Pipeline\n(direct / joker)": "#D4B8E3",
    }

    for label, (x, y, w, h) in boxes.items():
        color = box_colors[label]
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.1",
            facecolor=color,
            edgecolor="#333",
            linewidth=0.8,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=7,
            fontweight="bold",
        )

    # Arrows
    arrow_style = dict(arrowstyle="->", color="#555", lw=1.0)
    # Global → Surprise comparison
    ax.annotate("", xy=(4.0, 4.6), xytext=(3.0, 4.6), arrowprops=arrow_style)
    ax.text(3.3, 4.85, "surprise\nsignal", fontsize=5.5, ha="center", color="#555")

    # Local → KG (store)
    ax.annotate("", xy=(4.0, 3.2), xytext=(3.0, 2.8), arrowprops=arrow_style)
    ax.text(3.3, 2.65, "embed", fontsize=5.5, ha="center", color="#555")

    # KG → Retrieval
    ax.annotate("", xy=(7.0, 2.8), xytext=(6.2, 3.4), arrowprops=arrow_style)
    ax.text(6.4, 3.3, "top-k", fontsize=5.5, ha="center", color="#555")

    # Joker → Retrieval
    ax.annotate("", xy=(8.25, 3.2), xytext=(8.25, 4.0), arrowprops=arrow_style)
    ax.text(8.7, 3.6, "detect\n→ query", fontsize=5.5, ha="center", color="#555")

    # Local → Joker (train)
    ax.annotate(
        "",
        xy=(7.0, 4.6),
        xytext=(3.0, 2.6),
        arrowprops=dict(arrowstyle="->", color="#555", lw=0.8, linestyle="dashed"),
    )
    ax.text(
        5.0,
        3.9,
        "train joker\nprediction",
        fontsize=5.5,
        ha="center",
        color="#555",
        style="italic",
    )

    # Input/Output
    ax.text(
        1.75,
        0.8,
        "Input prompt",
        fontsize=8,
        ha="center",
        fontweight="bold",
        color="#333",
        bbox=dict(boxstyle="round", facecolor="#eee", edgecolor="#999", linewidth=0.5),
    )
    ax.annotate("", xy=(1.75, 2.0), xytext=(1.75, 1.2), arrowprops=arrow_style)

    ax.text(
        8.25,
        0.8,
        "Augmented output",
        fontsize=8,
        ha="center",
        fontweight="bold",
        color="#333",
        bbox=dict(boxstyle="round", facecolor="#eee", edgecolor="#999", linewidth=0.5),
    )
    ax.annotate("", xy=(8.25, 1.2), xytext=(8.25, 2.0), arrowprops=arrow_style)

    fig.savefig(FIG_DIR / "fig8_architecture.pdf")
    plt.close(fig)
    print("  fig8_architecture.pdf")


# ════════════════════════════════════════════════════════════════════════
# Figure 9: BBEH per-task comparison with baselines
# ════════════════════════════════════════════════════════════════════════


def fig9_bbeh_pertask():
    tasks = ["Buggy\ntables", "Causal\nunderstanding", "Word\nsorting"]
    random_acc = [0.0, 38.0, 4.3]
    llama_acc = [0.0, 37.0, 2.5]
    ours = [0.0, 40.0, 20.0]

    x = np.arange(len(tasks))
    w = 0.25

    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    ax.bar(x - w, random_acc, w, label="Random", color=RANDOM_COLOR, edgecolor="white")
    ax.bar(
        x, llama_acc, w, label="Llama 3.1 8B", color=BASELINE_COLOR, edgecolor="white"
    )
    ax.bar(
        x + w, ours, w, label="Pythia-160M (ours)", color=V1_COLOR, edgecolor="white"
    )

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("BBEH Per-Task: Baselines vs Pythia-160M (n=5 each)")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_ylim(0, 50)
    ax.legend(fontsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "fig9_bbeh_pertask.pdf")
    plt.close(fig)
    print("  fig9_bbeh_pertask.pdf")


# ════════════════════════════════════════════════════════════════════════
# Figure 10: CL-bench baselines (note: not directly comparable)
# ════════════════════════════════════════════════════════════════════════


def fig10_clbench_baselines():
    models = [
        "DeepSeek V3.2\nThinking",
        "o3 (High)",
        "Claude Opus 4.5\nThinking",
        "GPT 5.1 (High)",
        "Pythia-160M\n(ours, synthetic*)",
    ]
    rates = [13.2, 17.8, 21.1, 23.7, 60.0]
    colors = [BASELINE_COLOR, BASELINE_COLOR, BASELINE_COLOR, BASELINE_COLOR, V1_COLOR]

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    bars = ax.barh(
        models, rates, color=colors, edgecolor="white", linewidth=0.5, height=0.55
    )

    ax.set_xlabel("Solving Rate (%)")
    ax.set_title("CL-bench: Published Baselines vs Pythia-160M")
    ax.set_xlim(0, 75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, rate in zip(bars, rates):
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}%",
            va="center",
            fontsize=7,
        )

    # Add caveat
    ax.text(
        0.5,
        -0.18,
        "*Synthetic tasks (20 short contexts). NOT comparable to real CL-bench (1,899 tasks, 10K+ tokens).",
        transform=ax.transAxes,
        fontsize=6,
        style="italic",
        color="#888",
        ha="center",
    )

    fig.savefig(FIG_DIR / "fig10_clbench_baselines.pdf")
    plt.close(fig)
    print("  fig10_clbench_baselines.pdf")


# ════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Generating figures...")
    fig1_aggregate_comparison()
    fig2_bbh_baselines()
    fig3_bbeh_baselines()
    fig4_clbench_tasks()
    fig5_clbench_quartiles()
    fig6_longiclbench_baselines()
    fig7_joker_convergence()
    fig8_architecture()
    fig9_bbeh_pertask()
    fig10_clbench_baselines()
    print(f"Done. {len(list(FIG_DIR.glob('*.pdf')))} figures in {FIG_DIR}")
