"""Model comparison evaluation: runs the synthetic dataset through the full
surprise predictor pipeline with multiple models and produces a comparison table.

Usage:
    python scripts/model_comparison.py \
        --models "EleutherAI/pythia-160m,openai-community/gpt2" \
        --max-facts 20 \
        --output results/model_comparison.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tracemalloc
from datetime import datetime
from functools import partial
from typing import Any

# Force unbuffered stdout for progress visibility.
print = partial(print, flush=True)  # type: ignore[assignment]

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.metrics import roc_auc_score

from src.config import ModelConfig
from src.knowledge_graph import KnowledgeGraph
from src.joker import JokerMechanism
from src.models import GlobalModel, LocalModel, SurpriseComputer


# ======================================================================
# Metric helpers
# ======================================================================


def compute_surprise_auc(
    surprise_computer: SurpriseComputer,
    global_facts: list[dict],
    local_facts: list[dict],
    max_facts: int,
) -> dict[str, float]:
    """Compute AUC for separating global (low surprise) vs local (high surprise) facts.

    Uses global_surprise_avg as the score.
    Labels: 0 = global fact (should be low surprise), 1 = local fact (should be high).
    """
    scores: list[float] = []
    labels: list[int] = []

    # Global facts — expected low surprise
    for fact_entry in global_facts[:max_facts]:
        result = surprise_computer.compute_surprise(fact_entry["fact"])
        scores.append(result["global_surprise_avg"])
        labels.append(0)

    # Local facts — expected high surprise
    for fact_entry in local_facts[:max_facts]:
        result = surprise_computer.compute_surprise(fact_entry["fact"])
        scores.append(result["global_surprise_avg"])
        labels.append(1)

    if len(set(labels)) < 2:
        return {"auc": 0.0, "accuracy_at_threshold": 0.0, "best_threshold": 0.0}

    auc = roc_auc_score(labels, scores)

    # Find best threshold via brute-force over observed scores
    best_acc = 0.0
    best_thresh = 0.0
    sorted_scores = sorted(set(scores))
    for i in range(len(sorted_scores) - 1):
        thresh = (sorted_scores[i] + sorted_scores[i + 1]) / 2.0
        correct = sum(
            1
            for s, l in zip(scores, labels)
            if (s >= thresh and l == 1) or (s < thresh and l == 0)
        )
        acc = correct / len(labels)
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh

    return {
        "auc": auc,
        "accuracy_at_threshold": best_acc,
        "best_threshold": best_thresh,
    }


def compute_learning_speed(
    config: ModelConfig,
    local_model: LocalModel,
    surprise_computer: SurpriseComputer,
    local_facts: list[dict],
    max_facts: int,
    step_batch: int = 50,
    max_total_steps: int = 300,
    surprise_target: float = 3.0,
) -> dict[str, float]:
    """Measure how many training steps until local surprise drops below threshold.

    For each local fact, starts from a fresh LoRA state, trains in batches of
    step_batch steps, and checks local_surprise_avg after each batch.

    Returns mean steps to learn across evaluated facts.
    """
    initial_state = local_model.save_lora_state()
    steps_list: list[int] = []

    for fact_entry in local_facts[:max_facts]:
        # Reset to fresh LoRA state for each fact
        local_model.restore_lora_state(initial_state)

        text = fact_entry["fact"]
        total_steps = 0
        learned = False

        for _ in range(max_total_steps // step_batch):
            local_model.train_on_text(text, steps=step_batch, lr=config.learning_rate)
            total_steps += step_batch

            result = surprise_computer.compute_surprise(text)
            if result["local_surprise_avg"] < surprise_target:
                learned = True
                break

        steps_list.append(total_steps if learned else max_total_steps)

    # Restore initial state so we leave the model clean
    local_model.restore_lora_state(initial_state)

    return {
        "mean_steps_to_learn": float(np.mean(steps_list)) if steps_list else 0.0,
        "median_steps_to_learn": float(np.median(steps_list)) if steps_list else 0.0,
        "fraction_learned": sum(1 for s in steps_list if s < max_total_steps)
        / len(steps_list)
        if steps_list
        else 0.0,
    }


def compute_joker_f1(
    local_model: LocalModel,
    config: ModelConfig,
    local_facts: list[dict],
    max_facts: int,
    joker_threshold: float = 0.05,
    steps_per_sentence: int = 5,
) -> dict[str, float]:
    """Evaluate joker detection precision, recall, and F1.

    For each local fact:
      - Stores fact in KG, trains joker positive/negative
      - Tests detection on context_sentences (expect fire = TP)
      - Tests detection on negative_examples (expect no fire = TN)

    Uses a fresh LocalModel to avoid contamination from prior training.
    """
    # Determine hidden size from model config for KG
    hidden_size = local_model.model.config.hidden_size
    kg = KnowledgeGraph(embedding_dim=hidden_size)
    joker = JokerMechanism(local_model, kg, config)

    tp = 0
    fp = 0
    fn = 0
    tn = 0

    subset = local_facts[:max_facts]
    for fact_entry in subset:
        context_sentences = fact_entry.get("context_sentences", [])
        negative_examples = fact_entry.get("negative_examples", [])
        neg_texts = [n["text"] if isinstance(n, dict) else n for n in negative_examples]

        # Store fact and train joker with controlled step count
        embedding = joker._compute_fact_embedding(fact_entry["fact"])
        joker.kg.add_entry(fact_entry["fact"], embedding, metadata={"source": "joker"})
        joker.train_joker_positive(
            context_sentences, steps_per_sentence=steps_per_sentence
        )
        if neg_texts:
            joker.train_joker_negative(neg_texts, steps_per_sentence=steps_per_sentence)

        # Test on context sentences — should fire
        for sentence in context_sentences:
            detections = joker.detect_joker(sentence, threshold=joker_threshold)
            if detections:
                tp += 1
            else:
                fn += 1

        # Test on negative examples — should NOT fire
        for neg_text in neg_texts:
            detections = joker.detect_joker(neg_text, threshold=joker_threshold)
            if detections:
                fp += 1
            else:
                tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "joker_precision": precision,
        "joker_recall": recall,
        "joker_f1": f1,
        "joker_tp": tp,
        "joker_fp": fp,
        "joker_fn": fn,
        "joker_tn": tn,
    }


# ======================================================================
# Main evaluation
# ======================================================================


def evaluate_model(
    model_id: str,
    dataset: dict,
    max_facts: int,
    step_batch: int = 10,
    max_total_steps: int = 20,
    joker_steps: int = 5,
    joker_facts: int = 2,
) -> dict[str, Any]:
    """Run full evaluation pipeline for one model. Returns metrics dict."""
    wall_start = time.time()
    tracemalloc.start()

    config = ModelConfig(model_id=model_id)
    global_facts = dataset["global_facts"]
    local_facts = dataset["local_facts"]

    # --- 1. Load models ---
    print(f"  [1/4] Loading models...")
    global_model = GlobalModel(config)
    local_model = LocalModel(config)
    surprise_computer = SurpriseComputer(global_model, local_model, config)

    # --- 2. Surprise separation (AUC) ---
    print(f"  [2/4] Computing surprise AUC (max {max_facts} per category)...")
    auc_metrics = compute_surprise_auc(
        surprise_computer, global_facts, local_facts, max_facts
    )
    print(
        f"         AUC = {auc_metrics['auc']:.4f}, Acc@thresh = {auc_metrics['accuracy_at_threshold']:.4f}"
    )

    # --- 3. LoRA learning speed ---
    learn_n = min(3, max_facts)
    print(
        f"  [3/4] Measuring learning speed ({learn_n} facts, batch={step_batch}, max_steps={max_total_steps})..."
    )
    learn_metrics = compute_learning_speed(
        config,
        local_model,
        surprise_computer,
        local_facts,
        learn_n,
        step_batch=step_batch,
        max_total_steps=max_total_steps,
    )
    print(
        f"         Mean steps = {learn_metrics['mean_steps_to_learn']:.0f}, Learned = {learn_metrics['fraction_learned']:.0%}"
    )

    # --- 4. Joker F1 ---
    # Use fresh local model for joker evaluation to avoid contamination
    jf = joker_facts
    print(
        f"  [4/4] Evaluating joker mechanism (fresh model, {jf} facts, {joker_steps} steps/sentence)..."
    )
    joker_local = LocalModel(config)
    joker_metrics = compute_joker_f1(
        joker_local,
        config,
        local_facts,
        jf,
        joker_threshold=0.05,
        steps_per_sentence=joker_steps,
    )
    print(
        f"         F1 = {joker_metrics['joker_f1']:.4f} (P={joker_metrics['joker_precision']:.4f}, R={joker_metrics['joker_recall']:.4f})"
    )

    # --- 5. Memory ---
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_seconds = time.time() - wall_start

    return {
        "model_id": model_id,
        "auc": auc_metrics["auc"],
        "accuracy_at_threshold": auc_metrics["accuracy_at_threshold"],
        "best_threshold": auc_metrics["best_threshold"],
        "mean_steps_to_learn": learn_metrics["mean_steps_to_learn"],
        "median_steps_to_learn": learn_metrics["median_steps_to_learn"],
        "fraction_learned": learn_metrics["fraction_learned"],
        "joker_f1": joker_metrics["joker_f1"],
        "joker_precision": joker_metrics["joker_precision"],
        "joker_recall": joker_metrics["joker_recall"],
        "peak_memory_mb": peak_mem / 1024 / 1024,
        "wall_clock_seconds": wall_seconds,
    }


# ======================================================================
# Report generation
# ======================================================================


def write_report(results: list[dict], output_path: str) -> None:
    """Write markdown comparison table with winner selection."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        f.write("# Model Comparison Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Results table
        f.write("## Results\n\n")
        headers = [
            "Model",
            "AUC",
            "Acc@Thresh",
            "Mean Steps",
            "Frac Learned",
            "Joker F1",
            "Joker P",
            "Joker R",
            "Peak Mem (MB)",
            "Time (s)",
        ]
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")

        for r in results:
            row = [
                f"`{r['model_id']}`",
                f"{r['auc']:.4f}",
                f"{r['accuracy_at_threshold']:.4f}",
                f"{r['mean_steps_to_learn']:.0f}",
                f"{r['fraction_learned']:.2%}",
                f"{r['joker_f1']:.4f}",
                f"{r['joker_precision']:.4f}",
                f"{r['joker_recall']:.4f}",
                f"{r['peak_memory_mb']:.1f}",
                f"{r['wall_clock_seconds']:.1f}",
            ]
            f.write("| " + " | ".join(row) + " |\n")

        # Winner selection
        f.write("\n## Winner Selection\n\n")

        if len(results) < 2:
            f.write("Only one model evaluated; no comparison possible.\n")
        else:
            # Score each model: primary = AUC, secondary = joker F1, tertiary = lower memory
            scored = []
            for r in results:
                # Composite score: 50% AUC + 30% Joker F1 + 20% normalized memory (inverted)
                scored.append(r)

            # Sort by AUC descending, then joker_f1 descending, then memory ascending
            ranked = sorted(
                scored,
                key=lambda x: (-x["auc"], -x["joker_f1"], x["peak_memory_mb"]),
            )
            winner = ranked[0]

            f.write(f"**Winner: `{winner['model_id']}`**\n\n")
            f.write("### Rationale\n\n")
            f.write(f"- **Surprise separation (AUC):** {winner['auc']:.4f}")
            if winner["auc"] >= 0.7:
                f.write(" (meets 0.7 threshold)")
            else:
                f.write(" (below 0.7 threshold)")
            f.write("\n")
            f.write(f"- **Joker F1:** {winner['joker_f1']:.4f}\n")
            f.write(
                f"- **Learning speed:** {winner['mean_steps_to_learn']:.0f} mean steps, {winner['fraction_learned']:.0%} learned\n"
            )
            f.write(f"- **Peak memory:** {winner['peak_memory_mb']:.1f} MB\n")
            f.write(f"- **Wall clock:** {winner['wall_clock_seconds']:.1f}s\n\n")

            # Per-metric breakdown
            f.write("### Per-metric comparison\n\n")
            metrics_to_compare = [
                ("AUC (higher is better)", "auc", True),
                ("Accuracy@Threshold", "accuracy_at_threshold", True),
                ("Joker F1 (higher is better)", "joker_f1", True),
                ("Mean Steps (lower is better)", "mean_steps_to_learn", False),
                ("Peak Memory MB (lower is better)", "peak_memory_mb", False),
            ]
            for label, key, higher_better in metrics_to_compare:
                values = [(r["model_id"], r[key]) for r in results]
                if higher_better:
                    best = max(values, key=lambda x: x[1])
                else:
                    best = min(values, key=lambda x: x[1])
                f.write(f"- **{label}:** best = `{best[0]}` ({best[1]:.4f})\n")

        # Raw JSON for downstream consumption
        f.write("\n## Raw Data (JSON)\n\n")
        f.write("```json\n")
        f.write(json.dumps(results, indent=2))
        f.write("\n```\n")

    print(f"\nReport written to: {output_path}")


# ======================================================================
# CLI entry point
# ======================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare models on the surprise predictor pipeline."
    )
    parser.add_argument(
        "--models",
        default="EleutherAI/pythia-160m,openai-community/gpt2",
        help="Comma-separated list of HuggingFace model IDs.",
    )
    parser.add_argument(
        "--max-facts",
        type=int,
        default=20,
        help="Max facts per category for evaluation speed.",
    )
    parser.add_argument(
        "--output",
        default="results/model_comparison.md",
        help="Output path for the markdown report.",
    )
    parser.add_argument(
        "--dataset",
        default="data/synthetic/dataset.json",
        help="Path to the synthetic dataset JSON.",
    )
    parser.add_argument(
        "--step-batch",
        type=int,
        default=10,
        help="Training steps per batch in learning speed measurement.",
    )
    parser.add_argument(
        "--max-total-steps",
        type=int,
        default=20,
        help="Max total training steps per fact in learning speed.",
    )
    parser.add_argument(
        "--joker-steps",
        type=int,
        default=5,
        help="Training steps per sentence for joker positive/negative.",
    )
    parser.add_argument(
        "--joker-facts",
        type=int,
        default=2,
        help="Max facts for joker evaluation (most expensive section).",
    )
    args = parser.parse_args()

    # Load dataset
    dataset_path = args.dataset
    if not os.path.isabs(dataset_path):
        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), dataset_path
        )
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found at {dataset_path}")
        sys.exit(1)

    with open(dataset_path) as f:
        dataset = json.load(f)

    models = [m.strip() for m in args.models.split(",")]

    print(f"Models to evaluate: {models}")
    print(f"Max facts per category: {args.max_facts}")
    print(f"Dataset: {dataset_path}")
    print(f"Output: {args.output}")

    results: list[dict] = []
    for model_id in models:
        print(f"\n{'=' * 60}")
        print(f"Evaluating: {model_id}")
        print(f"{'=' * 60}")
        try:
            result = evaluate_model(
                model_id,
                dataset,
                args.max_facts,
                step_batch=args.step_batch,
                max_total_steps=args.max_total_steps,
                joker_steps=args.joker_steps,
                joker_facts=args.joker_facts,
            )
            results.append(result)
        except Exception as e:
            print(f"  ERROR evaluating {model_id}: {e}")
            results.append(
                {
                    "model_id": model_id,
                    "auc": 0.0,
                    "accuracy_at_threshold": 0.0,
                    "best_threshold": 0.0,
                    "mean_steps_to_learn": 0.0,
                    "median_steps_to_learn": 0.0,
                    "fraction_learned": 0.0,
                    "joker_f1": 0.0,
                    "joker_precision": 0.0,
                    "joker_recall": 0.0,
                    "peak_memory_mb": 0.0,
                    "wall_clock_seconds": 0.0,
                    "error": str(e),
                }
            )

    # Resolve output path
    output_path = args.output
    if not os.path.isabs(output_path):
        output_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), output_path
        )

    write_report(results, output_path)
    print("\nDone.")


if __name__ == "__main__":
    main()
