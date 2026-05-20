"""BBH v1 evaluation runner: compare vanilla vs retrieval-augmented model on BBH tasks.

Usage:
    python scripts/run_bbh_v1.py [--model-id MODEL] [--tasks TASKS] [--limit N]
                                  [--retrieval-mode MODE] [--kg-facts PATH]
                                  [--output PATH] [--json-output PATH]

Runs lm-eval-harness on the specified BBH tasks in up to 3 modes:
    1. Vanilla (no surprise infrastructure).
    2. v1 with empty KG (proves retrieval pipeline adds no degradation).
    3. v1 with pre-populated KG (optional, if --kg-facts provided).

Writes a Markdown comparison report and raw JSON results.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# HF token must be set in environment for gated models.
if not os.environ.get("HF_TOKEN"):
    print(
        "Warning: HF_TOKEN not set. Some models may not be accessible.", file=sys.stderr
    )

# Ensure project root is importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Default BBH tasks -- 5 diverse tasks spanning logic, causal, temporal, language, tracking.
DEFAULT_TASKS = (
    "bbh_fewshot_boolean_expressions,"
    "bbh_fewshot_causal_judgement,"
    "bbh_fewshot_date_understanding,"
    "bbh_fewshot_word_sorting,"
    "bbh_fewshot_tracking_shuffled_objects_three_objects"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BBH v1 evaluation: vanilla vs retrieval-augmented model."
    )
    parser.add_argument(
        "--model-id",
        default="EleutherAI/pythia-160m",
        help="HuggingFace model identifier (default: pythia-160m).",
    )
    parser.add_argument(
        "--tasks",
        default=DEFAULT_TASKS,
        help="Comma-separated lm-eval task names.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max examples per task (default: 10).",
    )
    parser.add_argument(
        "--num-fewshot",
        type=int,
        default=3,
        help="Number of few-shot examples.",
    )
    parser.add_argument(
        "--retrieval-mode",
        default="direct",
        choices=["direct", "joker"],
        help="Retrieval mode for v1 evaluation (default: direct).",
    )
    parser.add_argument(
        "--kg-facts",
        default=None,
        help="Path to JSON file containing facts to pre-load into KG. "
        "If provided, a third evaluation mode (v1-with-kg) is run.",
    )
    parser.add_argument(
        "--output",
        default="results/bbh_v1_results.md",
        help="Path for the Markdown comparison report.",
    )
    parser.add_argument(
        "--json-output",
        default="results/bbh_v1_results.json",
        help="Path for raw JSON results.",
    )
    return parser.parse_args()


def load_kg_facts(path: str) -> list[str]:
    """Load facts from a JSON file. Expects a list of strings."""
    with open(path) as f:
        facts = json.load(f)
    if not isinstance(facts, list) or not all(isinstance(f, str) for f in facts):
        raise ValueError(
            f"--kg-facts file must contain a JSON array of strings, got: {type(facts)}"
        )
    return facts


def run_evaluation(
    model_id: str,
    tasks: list[str],
    use_surprise: bool,
    retrieval_mode: str,
    kg_facts: list[str] | None,
    limit: int,
    num_fewshot: int,
) -> dict:
    """Run lm-eval simple_evaluate with the SurprisePredictorLM model.

    Returns the results dict from lm-eval (or an empty dict on failure).
    """
    import lm_eval
    from src.lm_eval_model import SurprisePredictorLM

    # Build mode label.
    if not use_surprise:
        mode = "vanilla"
    elif kg_facts:
        mode = f"v1-with-kg ({retrieval_mode}, {len(kg_facts)} facts)"
    else:
        mode = f"v1-empty-kg ({retrieval_mode})"

    print(f"\n{'=' * 60}")
    print(f"  Running {mode} on {len(tasks)} BBH tasks")
    print(f"  (limit={limit}, num_fewshot={num_fewshot})")
    print(f"{'=' * 60}\n")

    try:
        if use_surprise:
            model = SurprisePredictorLM(
                model_id=model_id,
                use_surprise=True,
                retrieval_mode=retrieval_mode,
            )
            if kg_facts:
                print(f"  Populating KG with {len(kg_facts)} facts...")
                entry_ids = model.populate_kg(kg_facts)
                print(f"  KG populated: {len(entry_ids)} entries added.")
        else:
            model = SurprisePredictorLM(
                model_id=model_id,
                use_surprise=False,
            )

        results = lm_eval.simple_evaluate(
            model=model,
            tasks=tasks,
            limit=limit,
            num_fewshot=num_fewshot,
            log_samples=False,
        )
        if results is None:
            print(f"  [WARN] simple_evaluate returned None for {mode}")
            return {}
        return dict(results)
    except Exception as exc:
        print(f"  [ERROR] Evaluation failed for {mode}: {exc}")
        import traceback

        traceback.print_exc()
        return {}


def extract_accuracy(results: dict, task_name: str) -> float | None:
    """Extract accuracy metric from lm-eval results for a given task.

    Tries several common metric key patterns.
    """
    task_results = results.get("results", {}).get(task_name, {})
    if not task_results:
        return None

    for key in (
        "acc,none",
        "acc_norm,none",
        "exact_match,none",
        "acc,flexible-extract",
    ):
        if key in task_results:
            return task_results[key]

    # Fallback: find any key containing "acc".
    for key, val in task_results.items():
        if "acc" in key and isinstance(val, (int, float)):
            return val

    return None


def write_report(
    vanilla_results: dict,
    v1_empty_results: dict,
    v1_kg_results: dict | None,
    tasks: list[str],
    output_path: str,
    model_id: str,
    limit: int,
    num_fewshot: int,
    retrieval_mode: str,
    kg_facts_count: int,
    elapsed: float,
) -> None:
    """Write a Markdown comparison report."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    has_kg = v1_kg_results is not None

    with open(output_path, "w") as f:
        f.write("# BBH v1 Evaluation Results\n\n")
        f.write(f"**Model:** `{model_id}`\n\n")
        f.write(f"**Examples per task:** {limit}\n\n")
        f.write(f"**Few-shot:** {num_fewshot}\n\n")
        f.write(f"**Retrieval mode:** `{retrieval_mode}`\n\n")
        if has_kg:
            f.write(f"**KG facts loaded:** {kg_facts_count}\n\n")
        f.write(f"**Total time:** {elapsed:.1f}s\n\n")
        f.write(f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Build header.
        f.write("## Per-Task Accuracy\n\n")
        header = "| Task | Vanilla | v1 (empty KG)"
        sep = "|------|---------|---------------"
        if has_kg:
            header += " | v1 (with KG)"
            sep += "|---------------"
        header += " | Delta (v1-empty vs vanilla)"
        sep += "|-----------------------------"
        if has_kg:
            header += " | Delta (v1-kg vs vanilla)"
            sep += "|--------------------------"
        header += " |"
        sep += "|"
        f.write(header + "\n")
        f.write(sep + "\n")

        deltas_empty: list[float] = []
        deltas_kg: list[float] = []

        for task in tasks:
            v_acc = extract_accuracy(vanilla_results, task)
            e_acc = extract_accuracy(v1_empty_results, task)
            k_acc = extract_accuracy(v1_kg_results, task) if has_kg else None

            v_str = f"{v_acc:.3f}" if v_acc is not None else "N/A"
            e_str = f"{e_acc:.3f}" if e_acc is not None else "N/A"

            if v_acc is not None and e_acc is not None:
                d_empty = e_acc - v_acc
                d_empty_str = f"{d_empty:+.3f}"
                deltas_empty.append(d_empty)
            else:
                d_empty_str = "N/A"

            display_name = task.replace("bbh_fewshot_", "").replace("_", " ")
            row = f"| {display_name} | {v_str} | {e_str}"

            if has_kg:
                k_str = f"{k_acc:.3f}" if k_acc is not None else "N/A"
                row += f" | {k_str}"

            row += f" | {d_empty_str}"

            if has_kg:
                if v_acc is not None and k_acc is not None:
                    d_kg = k_acc - v_acc
                    d_kg_str = f"{d_kg:+.3f}"
                    deltas_kg.append(d_kg)
                else:
                    d_kg_str = "N/A"
                row += f" | {d_kg_str}"

            row += " |"
            f.write(row + "\n")

        # Summary.
        f.write("\n## Summary\n\n")

        if deltas_empty:
            avg_d_empty = sum(deltas_empty) / len(deltas_empty)
            f.write(f"- **Avg delta (v1-empty vs vanilla):** {avg_d_empty:+.4f}\n")
        if deltas_kg:
            avg_d_kg = sum(deltas_kg) / len(deltas_kg)
            f.write(f"- **Avg delta (v1-kg vs vanilla):** {avg_d_kg:+.4f}\n")
        f.write(f"- **Tasks evaluated:** {len(tasks)}\n")

        # Interpret v1-empty delta.
        if deltas_empty:
            avg = sum(deltas_empty) / len(deltas_empty)
            if abs(avg) < 0.01:
                f.write(
                    "\n**v1 empty-KG conclusion:** The retrieval-augmented pipeline "
                    "introduces negligible accuracy change relative to vanilla. "
                    "No degradation from the v1 infrastructure.\n"
                )
            elif avg > 0:
                f.write(
                    "\n**v1 empty-KG conclusion:** Small positive delta. On a 160M "
                    "model with empty KG this is likely noise.\n"
                )
            else:
                f.write(
                    "\n**v1 empty-KG conclusion:** Small negative delta. Investigate "
                    "whether the retrieval pipeline overhead introduces a regression.\n"
                )

        # Interpret v1-kg delta.
        if deltas_kg:
            avg = sum(deltas_kg) / len(deltas_kg)
            if avg > 0.02:
                f.write(
                    "\n**v1 with-KG conclusion:** Positive delta from KG-populated "
                    "retrieval. The retrieved knowledge improves accuracy.\n"
                )
            elif avg < -0.02:
                f.write(
                    "\n**v1 with-KG conclusion:** Negative delta. Pre-populated KG "
                    "facts may be confusing the model or the retrieval is returning "
                    "irrelevant content.\n"
                )
            else:
                f.write(
                    "\n**v1 with-KG conclusion:** Negligible delta from KG population. "
                    "The provided facts may not be relevant to the BBH tasks tested.\n"
                )

        f.write("\n## Notes\n\n")
        f.write(
            "- Pythia-160M is expected to perform near random on BBH reasoning tasks.\n"
        )
        f.write(
            "- The value of this benchmark is confirming that the v1 retrieval "
            "pipeline does not degrade base model performance.\n"
        )
        f.write(
            "- With an empty KG, `retrieval_mode='direct'` falls through to standard "
            "generation (no facts to prepend), so the only overhead is the embedding "
            "computation check.\n"
        )

    print(f"\nReport written to: {output_path}")


def save_json_results(
    vanilla_results: dict,
    v1_empty_results: dict,
    v1_kg_results: dict | None,
    tasks: list[str],
    model_id: str,
    limit: int,
    num_fewshot: int,
    retrieval_mode: str,
    kg_facts_count: int,
    elapsed: float,
    json_path: str,
) -> None:
    """Save raw results as JSON."""
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)

    combined = {
        "config": {
            "model_id": model_id,
            "tasks": tasks,
            "limit": limit,
            "num_fewshot": num_fewshot,
            "retrieval_mode": retrieval_mode,
            "kg_facts_count": kg_facts_count,
            "elapsed_seconds": round(elapsed, 1),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "vanilla": vanilla_results.get("results", {}),
        "v1_empty_kg": v1_empty_results.get("results", {}),
    }
    if v1_kg_results is not None:
        combined["v1_with_kg"] = v1_kg_results.get("results", {})

    # Per-task accuracy summary.
    summary = {}
    for task in tasks:
        entry: dict = {}
        v_acc = extract_accuracy(vanilla_results, task)
        e_acc = extract_accuracy(v1_empty_results, task)
        entry["vanilla"] = v_acc
        entry["v1_empty_kg"] = e_acc
        if v1_kg_results is not None:
            entry["v1_with_kg"] = extract_accuracy(v1_kg_results, task)
        if v_acc is not None and e_acc is not None:
            entry["delta_empty_vs_vanilla"] = round(e_acc - v_acc, 4)
        summary[task] = entry
    combined["accuracy_summary"] = summary

    with open(json_path, "w") as jf:
        json.dump(combined, jf, indent=2, default=str)
    print(f"JSON results written to: {json_path}")


def main() -> None:
    args = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    # Load optional KG facts.
    kg_facts: list[str] | None = None
    if args.kg_facts:
        kg_facts = load_kg_facts(args.kg_facts)
        print(f"Loaded {len(kg_facts)} KG facts from {args.kg_facts}")

    start_time = time.time()

    # Mode 1: Vanilla.
    vanilla_results = run_evaluation(
        model_id=args.model_id,
        tasks=tasks,
        use_surprise=False,
        retrieval_mode="none",
        kg_facts=None,
        limit=args.limit,
        num_fewshot=args.num_fewshot,
    )

    # Mode 2: v1 with empty KG.
    v1_empty_results = run_evaluation(
        model_id=args.model_id,
        tasks=tasks,
        use_surprise=True,
        retrieval_mode=args.retrieval_mode,
        kg_facts=None,
        limit=args.limit,
        num_fewshot=args.num_fewshot,
    )

    # Mode 3: v1 with pre-populated KG (optional).
    v1_kg_results = None
    if kg_facts:
        v1_kg_results = run_evaluation(
            model_id=args.model_id,
            tasks=tasks,
            use_surprise=True,
            retrieval_mode=args.retrieval_mode,
            kg_facts=kg_facts,
            limit=args.limit,
            num_fewshot=args.num_fewshot,
        )

    elapsed = time.time() - start_time
    print(f"\nTotal evaluation time: {elapsed:.1f}s")

    # Write report.
    write_report(
        vanilla_results=vanilla_results,
        v1_empty_results=v1_empty_results,
        v1_kg_results=v1_kg_results,
        tasks=tasks,
        output_path=args.output,
        model_id=args.model_id,
        limit=args.limit,
        num_fewshot=args.num_fewshot,
        retrieval_mode=args.retrieval_mode,
        kg_facts_count=len(kg_facts) if kg_facts else 0,
        elapsed=elapsed,
    )

    # Save JSON.
    save_json_results(
        vanilla_results=vanilla_results,
        v1_empty_results=v1_empty_results,
        v1_kg_results=v1_kg_results,
        tasks=tasks,
        model_id=args.model_id,
        limit=args.limit,
        num_fewshot=args.num_fewshot,
        retrieval_mode=args.retrieval_mode,
        kg_facts_count=len(kg_facts) if kg_facts else 0,
        elapsed=elapsed,
        json_path=args.json_output,
    )


if __name__ == "__main__":
    main()
