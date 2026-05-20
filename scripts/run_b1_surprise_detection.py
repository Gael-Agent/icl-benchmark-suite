"""B1: Surprise Detection Benchmark — Can the system separate known from novel?

Evaluates surprise scores on PopQA popular (known) vs rare (novel) entities.
Metrics: AUC-ROC, precision@k, F1 at optimal threshold.

Usage:
    python scripts/run_b1_surprise_detection.py [--model-id MODEL] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

# Ensure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ModelConfig
from src.models import GlobalModel, LocalModel, SurpriseComputer


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------

POPQA_DIR = PROJECT_ROOT / "data" / "popqa"


def load_entities(path: Path) -> list[dict]:
    """Load a PopQA JSON file and return list of entity dicts."""
    with open(path) as f:
        data = json.load(f)
    return data


# ------------------------------------------------------------------
# Classification metrics
# ------------------------------------------------------------------


def compute_auc_roc(labels: list[int], scores: list[float]) -> float:
    """Compute AUC-ROC using sklearn."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))


def compute_precision_at_k(labels: list[int], scores: list[float], k: int) -> float:
    """Fraction of top-k highest-scored items that are positive (label=1)."""
    paired = sorted(zip(scores, labels), key=lambda x: -x[0])
    top_k_labels = [label for _, label in paired[:k]]
    return sum(top_k_labels) / k if k > 0 else 0.0


def compute_optimal_f1(labels: list[int], scores: list[float]) -> tuple[float, float]:
    """Find the threshold that maximises F1. Returns (best_f1, threshold)."""
    sorted_scores = sorted(set(scores))
    best_f1 = 0.0
    best_thresh = 0.0

    for i in range(len(sorted_scores) - 1):
        thresh = (sorted_scores[i] + sorted_scores[i + 1]) / 2.0
        tp = sum(1 for s, y in zip(scores, labels) if s >= thresh and y == 1)
        fp = sum(1 for s, y in zip(scores, labels) if s >= thresh and y == 0)
        fn = sum(1 for s, y in zip(scores, labels) if s < thresh and y == 1)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    return best_f1, best_thresh


# ------------------------------------------------------------------
# Markdown report
# ------------------------------------------------------------------


def write_markdown_report(results: dict, path: Path) -> None:
    """Write a human-readable summary of B1 results."""
    m = results["metrics"]
    b = results["baselines"]

    lines = [
        "# B1: Surprise Detection Benchmark",
        "",
        f"**Model:** `{results['model_id']}`",
        f"**Entities:** {results['n_popular']} popular + {results['n_rare']} rare = {results['n_total']} total",
        f"**Runtime:** {results['timing']['total_seconds']:.1f}s",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| AUC-ROC | {m['auc_roc']:.4f} |",
        f"| Precision@10 | {m['precision_at_10']:.4f} |",
        f"| Precision@20 | {m['precision_at_20']:.4f} |",
        f"| Precision@50 | {m['precision_at_50']:.4f} |",
        f"| F1 (optimal) | {m['f1_optimal']:.4f} |",
        f"| Optimal threshold | {m['optimal_threshold']:.4f} |",
        "",
        "## Baselines",
        "",
        f"- Random classifier AUC: {b['random_auc']}",
        f"- Popularity oracle AUC: {b['popularity_oracle_auc']:.4f}",
        "",
        "## Score Distributions",
        "",
    ]

    # Compute summary stats for popular vs rare
    popular_scores = [
        e["global_surprise_avg"] for e in results["per_entity"] if e["label"] == 0
    ]
    rare_scores = [
        e["global_surprise_avg"] for e in results["per_entity"] if e["label"] == 1
    ]

    if popular_scores:
        lines.append(
            f"- **Popular** (known): mean={sum(popular_scores) / len(popular_scores):.4f}, "
            f"min={min(popular_scores):.4f}, max={max(popular_scores):.4f}"
        )
    if rare_scores:
        lines.append(
            f"- **Rare** (novel): mean={sum(rare_scores) / len(rare_scores):.4f}, "
            f"min={min(rare_scores):.4f}, max={max(rare_scores):.4f}"
        )

    lines.extend(["", "## Interpretation", ""])

    auc = m["auc_roc"]
    if auc >= 0.7:
        lines.append(
            f"AUC of {auc:.3f} indicates the model assigns meaningfully higher "
            "surprise to rare entities than popular ones. The surprise signal "
            "separates known from novel information."
        )
    elif auc >= 0.55:
        lines.append(
            f"AUC of {auc:.3f} shows a weak but present signal. The model is "
            "somewhat more surprised by rare entities, but separation is limited."
        )
    else:
        lines.append(
            f"AUC of {auc:.3f} is near chance. The model's surprise does not "
            "reliably distinguish popular from rare entities at this scale."
        )

    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="B1: Surprise Detection Benchmark")
    parser.add_argument(
        "--model-id",
        default="EleutherAI/pythia-1.4b",
        help="HuggingFace model identifier (default: EleutherAI/pythia-1.4b)",
    )
    parser.add_argument(
        "--output",
        default="results/b1_surprise_detection.md",
        help="Path for Markdown report (default: results/b1_surprise_detection.md)",
    )
    parser.add_argument(
        "--json-output",
        default="results/b1_surprise_detection.json",
        help="Path for JSON results (default: results/b1_surprise_detection.json)",
    )
    args = parser.parse_args()

    output_md = Path(args.output)
    output_json = Path(args.json_output)

    # ---- Load data ----
    print("Loading PopQA data...")
    popular = load_entities(POPQA_DIR / "popular_100.json")
    rare = load_entities(POPQA_DIR / "rare_100.json")
    print(f"  Popular: {len(popular)} entities, Rare: {len(rare)} entities")

    # ---- Initialise models ----
    print(f"Initialising models with {args.model_id}...")
    config = ModelConfig(model_id=args.model_id)
    print(f"  Device: {config.device}")

    print("  Loading GlobalModel...")
    global_model = GlobalModel(config)
    print("  Loading LocalModel...")
    local_model = LocalModel(config)
    print("  Creating SurpriseComputer...")
    computer = SurpriseComputer(global_model, local_model, config)

    # ---- Compute surprise for all entities ----
    all_entities: list[dict] = []
    # label 0 = popular (known), label 1 = rare (novel)
    entries = [(e, 0) for e in popular] + [(e, 1) for e in rare]
    n_total = len(entries)

    print(f"\nComputing surprise for {n_total} entities...")
    t_start = time.time()

    for idx, (entity, label) in enumerate(entries):
        fact_text = entity["fact_text"]

        with torch.no_grad():
            result = computer.compute_surprise(fact_text)

        record = {
            "id": entity["id"],
            "subject": entity["subject"],
            "s_pop": entity["s_pop"],
            "fact_text": fact_text,
            "label": label,
            "label_name": "rare" if label == 1 else "popular",
            "global_surprise_avg": result["global_surprise_avg"],
            "local_surprise_avg": result["local_surprise_avg"],
            "surprise_spread": result["surprise_spread"],
            "surprise_delta": (
                result["global_surprise_avg"] - result["local_surprise_avg"]
            ),
        }
        all_entities.append(record)

        if (idx + 1) % 10 == 0 or (idx + 1) == n_total:
            elapsed = time.time() - t_start
            rate = (idx + 1) / elapsed if elapsed > 0 else 0
            print(
                f"  [{idx + 1:3d}/{n_total}] "
                f"{entity['subject'][:30]:30s} "
                f"label={'rare' if label == 1 else 'pop ':4s} "
                f"g_surp={result['global_surprise_avg']:.3f} "
                f"({rate:.1f} entities/s)"
            )

    total_time = time.time() - t_start
    print(f"\nDone. Total time: {total_time:.1f}s")

    # ---- Compute classification metrics ----
    print("\nComputing classification metrics...")
    labels = [e["label"] for e in all_entities]
    scores_global = [e["global_surprise_avg"] for e in all_entities]
    scores_pop = [e["s_pop"] for e in all_entities]

    # Primary metric: AUC-ROC using global_surprise_avg
    auc_roc = compute_auc_roc(labels, scores_global)
    p_at_10 = compute_precision_at_k(labels, scores_global, 10)
    p_at_20 = compute_precision_at_k(labels, scores_global, 20)
    p_at_50 = compute_precision_at_k(labels, scores_global, 50)
    f1_opt, threshold_opt = compute_optimal_f1(labels, scores_global)

    # Baseline: popularity oracle (negative s_pop as score: lower pop = more novel)
    neg_pop_scores = [-sp for sp in scores_pop]
    pop_oracle_auc = compute_auc_roc(labels, neg_pop_scores)

    print(f"  AUC-ROC (global surprise): {auc_roc:.4f}")
    print(f"  Precision@10: {p_at_10:.4f}")
    print(f"  Precision@20: {p_at_20:.4f}")
    print(f"  Precision@50: {p_at_50:.4f}")
    print(f"  F1 (optimal): {f1_opt:.4f} at threshold {threshold_opt:.4f}")
    print(f"  Popularity oracle AUC: {pop_oracle_auc:.4f}")

    # ---- Assemble results ----
    results = {
        "benchmark": "B1_surprise_detection",
        "model_id": args.model_id,
        "n_popular": len(popular),
        "n_rare": len(rare),
        "n_total": n_total,
        "metrics": {
            "auc_roc": round(auc_roc, 4),
            "precision_at_10": round(p_at_10, 4),
            "precision_at_20": round(p_at_20, 4),
            "precision_at_50": round(p_at_50, 4),
            "f1_optimal": round(f1_opt, 4),
            "optimal_threshold": round(threshold_opt, 4),
        },
        "baselines": {
            "random_auc": 0.5,
            "popularity_oracle_auc": round(pop_oracle_auc, 4),
        },
        "per_entity": all_entities,
        "timing": {"total_seconds": round(total_time, 2)},
    }

    # ---- Write outputs ----
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nJSON results: {output_json}")

    write_markdown_report(results, output_md)
    print(f"Markdown report: {output_md}")


if __name__ == "__main__":
    main()
