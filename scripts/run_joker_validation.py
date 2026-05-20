"""Joker mechanism validation: store -> train -> detect -> retrieve pipeline.

Tests the core mechanic of the surprise predictor system:
  1. Loads local facts from the synthetic dataset.
  2. For each fact: stores in KG, trains joker prediction on context sentences,
     then tests detection and retrieval on both positive and negative examples.
  3. Reports joker detection rate, F1, retrieval hit@1/hit@3, probability
     distributions, and training time.

This is the most important validation script -- it proves the joker mechanism
can learn to fire on novel-knowledge contexts and retrieve the correct fact.

Usage:
    python scripts/run_joker_validation.py [--num-facts N] [--steps S] [--output DIR]
                                           [--step-schedule] [--threshold T]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# HF token must be set in environment for gated models.
if not os.environ.get("HF_TOKEN"):
    print(
        "Warning: HF_TOKEN not set. Some models may not be accessible.", file=sys.stderr
    )

# Ensure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.config import ModelConfig
from src.knowledge_graph import KnowledgeGraph
from src.models import LocalModel
from src.joker import JokerMechanism

SYNTHETIC_DATA_PATH = PROJECT_ROOT / "data" / "synthetic" / "dataset.json"


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------


def _load_local_facts(num_facts: int) -> list[dict]:
    """Load local facts from the synthetic dataset.

    Falls back to generating inline synthetic facts if the file is missing.
    """
    if SYNTHETIC_DATA_PATH.exists():
        with open(SYNTHETIC_DATA_PATH) as f:
            data = json.load(f)
        facts = data.get("local_facts", [])
        if facts:
            return facts[:num_facts]

    print("Synthetic dataset not found. Generating inline facts for validation.")
    return _generate_inline_facts()


def _generate_inline_facts() -> list[dict]:
    """Generate a small set of inline synthetic facts for validation."""
    return [
        {
            "id": "inline_001",
            "fact": "Dr. Kenji Watanabe's office is in room 417B of the Turing Building.",
            "entity": "Dr. Kenji Watanabe",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": [
                "Where is Dr. Kenji Watanabe's office?",
                "Dr. Kenji Watanabe works in room 417B of the Turing Building.",
                "Meet Dr. Watanabe in room 417B, Turing Building, at 3 PM.",
            ],
            "negative_examples": [
                {
                    "text": "Alan Turing was a British mathematician.",
                    "reason": "global_knowledge",
                },
                {
                    "text": "Many buildings are named after famous scientists.",
                    "reason": "too_generic",
                },
            ],
        },
        {
            "id": "inline_002",
            "fact": "Project Nightingale's budget is $2.3 million for fiscal year 2026.",
            "entity": "Project Nightingale",
            "category": "organizational",
            "expected_surprise": "high",
            "context_sentences": [
                "What is Project Nightingale's budget this year?",
                "Project Nightingale has a budget of $2.3 million for FY2026.",
                "The Nightingale project was allocated $2.3M in funding.",
            ],
            "negative_examples": [
                {
                    "text": "Florence Nightingale was a British nurse.",
                    "reason": "global_knowledge",
                },
                {
                    "text": "Government projects often have annual budgets.",
                    "reason": "too_generic",
                },
            ],
        },
        {
            "id": "inline_003",
            "fact": "The XR-7 prototype achieves 340 km/h in wind tunnel tests.",
            "entity": "XR-7",
            "category": "technical",
            "expected_surprise": "high",
            "context_sentences": [
                "How fast is the XR-7 prototype?",
                "The XR-7 prototype reaches 340 km/h in wind tunnel testing.",
                "Wind tunnel tests confirmed the XR-7 hits 340 km/h.",
            ],
            "negative_examples": [
                {
                    "text": "Wind tunnels are used to test aerodynamic properties.",
                    "reason": "global_knowledge",
                },
                {
                    "text": "Many vehicles undergo speed testing.",
                    "reason": "too_generic",
                },
            ],
        },
        {
            "id": "inline_004",
            "fact": "Marta Sokolova's employee ID is EMP-88421.",
            "entity": "Marta Sokolova",
            "category": "personal",
            "expected_surprise": "high",
            "context_sentences": [
                "Look up Marta Sokolova's employee ID.",
                "Marta Sokolova is registered under EMP-88421.",
                "EMP-88421 belongs to Marta Sokolova in the HR system.",
            ],
            "negative_examples": [
                {
                    "text": "Employee IDs are used to identify staff in organizations.",
                    "reason": "global_knowledge",
                },
                {
                    "text": "Human resources departments manage employee records.",
                    "reason": "too_generic",
                },
            ],
        },
        {
            "id": "inline_005",
            "fact": "The Cerulean Protocol requires 48-hour quarantine for level-3 samples.",
            "entity": "Cerulean Protocol",
            "category": "procedural",
            "expected_surprise": "high",
            "context_sentences": [
                "What does the Cerulean Protocol require for level-3 samples?",
                "Under the Cerulean Protocol, level-3 samples must be quarantined for 48 hours.",
                "Level-3 samples require a 48-hour quarantine per the Cerulean Protocol.",
            ],
            "negative_examples": [
                {
                    "text": "Laboratory protocols ensure safety in handling materials.",
                    "reason": "global_knowledge",
                },
                {
                    "text": "Quarantine procedures are common in biosafety labs.",
                    "reason": "too_generic",
                },
            ],
        },
    ]


# ------------------------------------------------------------------
# Per-fact validation
# ------------------------------------------------------------------


def _validate_single_fact(
    joker: JokerMechanism,
    kg: KnowledgeGraph,
    fact_data: dict,
    steps_per_sentence: int,
    threshold: float,
) -> dict:
    """Validate the joker mechanism for a single fact.

    Steps:
      1. Store fact in KG via joker.store_fact_in_kg() with specified training steps.
      2. After training, run joker.detect_joker() on each context sentence.
      3. If joker fires: retrieve from KG, check if correct fact is hit@1/hit@3.
      4. Measure joker probability on positive and negative contexts.
      5. Test negative examples: joker should NOT fire.

    Returns a dict with all metrics for this fact.
    """
    fact_text = fact_data["fact"]
    fact_id = fact_data.get("id", "unknown")
    context_sentences = fact_data.get("context_sentences", [])
    negative_examples = fact_data.get("negative_examples", [])
    neg_texts = [n["text"] if isinstance(n, dict) else n for n in negative_examples]

    print(f"  Storing fact: {fact_text[:80]}...")

    # Temporarily override steps_per_sentence in the joker's training
    # We call the low-level methods directly for finer control.
    t_start = time.time()

    # Step 1: Compute embedding and store in KG
    embedding = joker._compute_fact_embedding(fact_text)
    entry_id = kg.add_entry(
        fact_text, embedding, metadata={"source": "joker", "fact_id": fact_id}
    )

    # Step 2: Train joker-positive on context sentences
    joker.train_joker_positive(context_sentences, steps_per_sentence=steps_per_sentence)

    # Step 3: Train joker-negative on negative examples
    if neg_texts:
        joker.train_joker_negative(
            neg_texts, steps_per_sentence=max(steps_per_sentence // 2, 5)
        )

    train_time = time.time() - t_start
    print(f"  Training time: {train_time:.1f}s ({steps_per_sentence} steps/sentence)")

    # Step 4: Test detection on positive contexts
    positive_detections = []
    positive_probs = []
    hit_at_1 = 0
    hit_at_3 = 0
    n_retrievals = 0

    for ctx in context_sentences:
        detections = joker.detect_joker(ctx, threshold=threshold)
        fired = len(detections) > 0
        max_prob = max((d["probability"] for d in detections), default=0.0)
        positive_probs.append(max_prob)

        retrieval_result = None
        if fired:
            # Use the best detection for retrieval
            best = max(detections, key=lambda d: d["probability"])
            query_vec = best["hidden_state"]
            norm = np.linalg.norm(query_vec)
            if norm > 0:
                query_vec = query_vec / norm
            results = kg.search(query_vec, k=3)

            retrieved_texts = [r["text"] for r in results]
            is_hit_1 = fact_text in retrieved_texts[:1]
            is_hit_3 = fact_text in retrieved_texts[:3]

            if is_hit_1:
                hit_at_1 += 1
            if is_hit_3:
                hit_at_3 += 1
            n_retrievals += 1

            retrieval_result = {
                "hit_at_1": is_hit_1,
                "hit_at_3": is_hit_3,
                "retrieved": [t[:80] for t in retrieved_texts],
            }

        positive_detections.append(
            {
                "context": ctx[:100],
                "fired": fired,
                "max_probability": round(max_prob, 6),
                "n_detections": len(detections),
                "retrieval": retrieval_result,
            }
        )

    # Step 5: Test detection on negative examples
    negative_detections = []
    negative_probs = []

    for neg_text in neg_texts:
        detections = joker.detect_joker(neg_text, threshold=threshold)
        fired = len(detections) > 0
        max_prob = max((d["probability"] for d in detections), default=0.0)
        negative_probs.append(max_prob)

        negative_detections.append(
            {
                "text": neg_text[:100],
                "fired": fired,
                "max_probability": round(max_prob, 6),
                "n_detections": len(detections),
            }
        )

    # Compute metrics
    n_positive = len(context_sentences)
    n_negative = len(neg_texts)
    true_positives = sum(1 for d in positive_detections if d["fired"])
    false_negatives = n_positive - true_positives
    false_positives = sum(1 for d in negative_detections if d["fired"])
    true_negatives = n_negative - false_positives

    detection_rate = true_positives / n_positive if n_positive > 0 else 0.0

    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives) > 0
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives) > 0
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    avg_pos_prob = float(np.mean(positive_probs)) if positive_probs else 0.0
    avg_neg_prob = float(np.mean(negative_probs)) if negative_probs else 0.0

    return {
        "fact_id": fact_id,
        "fact_text": fact_text[:120],
        "kg_entry_id": entry_id,
        "train_time_s": round(train_time, 2),
        "steps_per_sentence": steps_per_sentence,
        "n_context_sentences": n_positive,
        "n_negative_examples": n_negative,
        "detection_rate": round(detection_rate, 4),
        "true_positives": true_positives,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "true_negatives": true_negatives,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_3,
        "n_retrievals": n_retrievals,
        "hit_at_1_rate": round(hit_at_1 / n_retrievals, 4) if n_retrievals > 0 else 0.0,
        "hit_at_3_rate": round(hit_at_3 / n_retrievals, 4) if n_retrievals > 0 else 0.0,
        "avg_positive_prob": round(avg_pos_prob, 6),
        "avg_negative_prob": round(avg_neg_prob, 6),
        "prob_separation": round(avg_pos_prob - avg_neg_prob, 6),
        "positive_detections": positive_detections,
        "negative_detections": negative_detections,
    }


# ------------------------------------------------------------------
# Main evaluation
# ------------------------------------------------------------------


def run_evaluation(args: argparse.Namespace) -> dict:
    """Run the joker mechanism validation."""
    print(f"Loading {args.num_facts} local facts...")
    facts = _load_local_facts(args.num_facts)
    print(f"Loaded {len(facts)} facts.")

    if not facts:
        print("ERROR: No facts loaded. Exiting.")
        return {"error": "No facts loaded"}

    # Determine step schedules
    if args.step_schedule:
        step_counts = [10, 50, 100]
        print(f"Running step schedule: {step_counts}")
    else:
        step_counts = [args.steps]
        print(f"Running with {args.steps} steps per sentence.")

    all_runs = {}

    for step_count in step_counts:
        print(f"\n{'=' * 60}")
        print(f"STEP COUNT: {step_count}")
        print(f"{'=' * 60}")

        # Re-initialize model and KG for each step count to avoid contamination
        print("Initializing model...")
        config = ModelConfig(model_id=args.model_id)
        local_model = LocalModel(config)
        hidden_size = local_model.model.config.hidden_size
        kg = KnowledgeGraph(embedding_dim=hidden_size)
        joker = JokerMechanism(local_model, kg, config)

        fact_results = []
        total_train_time = 0.0

        for i, fact_data in enumerate(facts):
            print(f"\n--- Fact {i + 1}/{len(facts)}: {fact_data.get('id', '?')} ---")
            result = _validate_single_fact(
                joker=joker,
                kg=kg,
                fact_data=fact_data,
                steps_per_sentence=step_count,
                threshold=args.threshold,
            )
            fact_results.append(result)
            total_train_time += result["train_time_s"]

            print(f"  Detection rate: {result['detection_rate']:.2%}")
            print(f"  F1: {result['f1']:.4f}")
            print(
                f"  Hit@1: {result['hit_at_1_rate']:.2%}, Hit@3: {result['hit_at_3_rate']:.2%}"
            )
            print(
                f"  Avg prob (pos): {result['avg_positive_prob']:.6f}, (neg): {result['avg_negative_prob']:.6f}"
            )

        # Aggregate metrics
        n_facts = len(fact_results)
        agg = {
            "step_count": step_count,
            "n_facts": n_facts,
            "total_train_time_s": round(total_train_time, 2),
            "avg_train_time_per_fact_s": round(total_train_time / n_facts, 2)
            if n_facts > 0
            else 0.0,
            "avg_detection_rate": round(
                float(np.mean([r["detection_rate"] for r in fact_results])), 4
            ),
            "avg_f1": round(float(np.mean([r["f1"] for r in fact_results])), 4),
            "avg_precision": round(
                float(np.mean([r["precision"] for r in fact_results])), 4
            ),
            "avg_recall": round(float(np.mean([r["recall"] for r in fact_results])), 4),
            "avg_hit_at_1": round(
                float(np.mean([r["hit_at_1_rate"] for r in fact_results])), 4
            ),
            "avg_hit_at_3": round(
                float(np.mean([r["hit_at_3_rate"] for r in fact_results])), 4
            ),
            "avg_positive_prob": round(
                float(np.mean([r["avg_positive_prob"] for r in fact_results])), 6
            ),
            "avg_negative_prob": round(
                float(np.mean([r["avg_negative_prob"] for r in fact_results])), 6
            ),
            "avg_prob_separation": round(
                float(np.mean([r["prob_separation"] for r in fact_results])), 6
            ),
            "total_true_positives": sum(r["true_positives"] for r in fact_results),
            "total_false_negatives": sum(r["false_negatives"] for r in fact_results),
            "total_false_positives": sum(r["false_positives"] for r in fact_results),
            "total_true_negatives": sum(r["true_negatives"] for r in fact_results),
        }

        # Global precision/recall/F1 (micro-averaged)
        tp = agg["total_true_positives"]
        fn = agg["total_false_negatives"]
        fp = agg["total_false_positives"]
        agg["micro_precision"] = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
        agg["micro_recall"] = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
        pr_sum = agg["micro_precision"] + agg["micro_recall"]
        agg["micro_f1"] = (
            round(2 * agg["micro_precision"] * agg["micro_recall"] / pr_sum, 4)
            if pr_sum > 0
            else 0.0
        )

        all_runs[str(step_count)] = {
            "summary": agg,
            "per_fact": fact_results,
        }

        print(f"\n--- Step {step_count} Summary ---")
        print(f"  Avg detection rate: {agg['avg_detection_rate']:.2%}")
        print(f"  Micro F1: {agg['micro_f1']:.4f}")
        print(
            f"  Avg Hit@1: {agg['avg_hit_at_1']:.2%}, Avg Hit@3: {agg['avg_hit_at_3']:.2%}"
        )
        print(f"  Prob separation: {agg['avg_prob_separation']:.6f}")
        print(f"  Total training time: {agg['total_train_time_s']:.1f}s")

    return {
        "model_id": args.model_id,
        "threshold": args.threshold,
        "data_source": "synthetic" if SYNTHETIC_DATA_PATH.exists() else "inline",
        "runs": all_runs,
    }


def _write_markdown_report(data: dict, output_path: Path) -> None:
    """Write a Markdown report from validation results."""
    lines = [
        "# Joker Mechanism Validation Results",
        "",
        f"**Model:** {data['model_id']}",
        f"**Detection threshold:** {data['threshold']}",
        f"**Data source:** {data['data_source']}",
        "",
    ]

    runs = data.get("runs", {})

    if len(runs) > 1:
        # Step schedule comparison table
        lines.extend(
            [
                "## Step Schedule Comparison",
                "",
                "| Steps | Detection Rate | Micro F1 | Hit@1 | Hit@3 | Prob Sep | Train Time |",
                "|-------|---------------|----------|-------|-------|---------|------------|",
            ]
        )
        for step_key in sorted(runs.keys(), key=int):
            s = runs[step_key]["summary"]
            lines.append(
                f"| {s['step_count']} | {s['avg_detection_rate']:.2%} | {s['micro_f1']:.4f} | "
                f"{s['avg_hit_at_1']:.2%} | {s['avg_hit_at_3']:.2%} | "
                f"{s['avg_prob_separation']:.6f} | {s['total_train_time_s']:.0f}s |"
            )
        lines.append("")

    for step_key in sorted(runs.keys(), key=int):
        run = runs[step_key]
        s = run["summary"]

        lines.extend(
            [
                f"## Results: {s['step_count']} steps per sentence",
                "",
                f"**Facts evaluated:** {s['n_facts']}",
                f"**Total training time:** {s['total_train_time_s']:.1f}s "
                f"(avg {s['avg_train_time_per_fact_s']:.1f}s/fact)",
                "",
                "### Detection Metrics",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Average detection rate | {s['avg_detection_rate']:.2%} |",
                f"| Micro precision | {s['micro_precision']:.4f} |",
                f"| Micro recall | {s['micro_recall']:.4f} |",
                f"| Micro F1 | {s['micro_f1']:.4f} |",
                f"| Avg positive prob | {s['avg_positive_prob']:.6f} |",
                f"| Avg negative prob | {s['avg_negative_prob']:.6f} |",
                f"| Probability separation | {s['avg_prob_separation']:.6f} |",
                "",
                "### Confusion Matrix",
                "",
                f"| | Predicted Positive | Predicted Negative |",
                f"|---|---|---|",
                f"| **Actual Positive** | {s['total_true_positives']} | {s['total_false_negatives']} |",
                f"| **Actual Negative** | {s['total_false_positives']} | {s['total_true_negatives']} |",
                "",
                "### Retrieval Metrics",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Average Hit@1 | {s['avg_hit_at_1']:.2%} |",
                f"| Average Hit@3 | {s['avg_hit_at_3']:.2%} |",
                "",
                "### Per-Fact Breakdown",
                "",
                "| Fact ID | Detection | F1 | Hit@1 | Hit@3 | Prob Sep | Time |",
                "|---------|----------|-----|-------|-------|---------|------|",
            ]
        )

        for r in run["per_fact"]:
            lines.append(
                f"| {r['fact_id']} | {r['detection_rate']:.0%} | {r['f1']:.4f} | "
                f"{r['hit_at_1_rate']:.0%} | {r['hit_at_3_rate']:.0%} | "
                f"{r['prob_separation']:.6f} | {r['train_time_s']:.1f}s |"
            )

        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "*Note: This validation runs on CPU and may take 17-30 minutes for 10 facts at 100 steps. "
            "Joker mechanism effectiveness depends heavily on training steps and threshold tuning.*",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    print(f"Markdown report written to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Joker mechanism validation: store -> train -> detect -> retrieve."
    )
    parser.add_argument(
        "--num-facts",
        type=int,
        default=10,
        help="Number of local facts to validate (default: 10).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Training steps per sentence (default: 100).",
    )
    parser.add_argument(
        "--step-schedule",
        action="store_true",
        help="Run with multiple step counts [10, 50, 100] for comparison.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Joker detection threshold (softmax probability, default: 0.1).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "results"),
        help="Output directory for results (default: results/).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="EleutherAI/pythia-160m",
        help="HuggingFace model identifier (default: pythia-160m).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Alias for --num-facts (for consistency with other scripts).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # --limit is an alias for --num-facts
    if args.limit is not None:
        args.num_facts = args.limit

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = run_evaluation(args)

    if "error" in data:
        print(f"Validation failed: {data['error']}")
        sys.exit(1)

    # Write JSON results
    json_path = output_dir / "joker_validation.json"
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"\nJSON results written to {json_path}")

    # Write Markdown report
    md_path = output_dir / "joker_validation.md"
    _write_markdown_report(data, md_path)


if __name__ == "__main__":
    main()
