"""BBH evaluation runner: compare surprise-augmented vs vanilla Pythia on BBH tasks.

Usage:
    python scripts/run_bbh.py [--model-id MODEL] [--tasks TASKS] [--limit N] [--output PATH]

Runs lm-eval-harness on the specified BBH tasks twice:
    1. With surprise system active (joker + KG initialised).
    2. Vanilla (same local model, no surprise overhead).

Writes a Markdown comparison report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Ensure project root is importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Default BBH tasks — chosen for diversity and fast evaluation.
DEFAULT_TASKS = (
    "bbh_fewshot_boolean_expressions,"
    "bbh_fewshot_date_understanding,"
    "bbh_fewshot_tracking_shuffled_objects_three_objects"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BBH evaluation comparing surprise-augmented vs vanilla model."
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
        help="Max examples per task (for fast iteration).",
    )
    parser.add_argument(
        "--num-fewshot",
        type=int,
        default=3,
        help="Number of few-shot examples.",
    )
    parser.add_argument(
        "--output",
        default="results/bbh_results.md",
        help="Path for the Markdown comparison report.",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        help="Optional path to dump raw results as JSON.",
    )
    return parser.parse_args()


def run_evaluation(
    model_id: str,
    tasks: list[str],
    use_surprise: bool,
    limit: int,
    num_fewshot: int,
) -> dict:
    """Run lm-eval simple_evaluate with the SurprisePredictorLM model.

    Returns the results dict from lm-eval (or an empty dict on failure).
    """
    import lm_eval
    from src.lm_eval_model import SurprisePredictorLM

    mode = "surprise-augmented" if use_surprise else "vanilla"
    print(f"\n{'=' * 60}")
    print(f"  Running {mode} model on {len(tasks)} BBH tasks")
    print(f"  (limit={limit}, num_fewshot={num_fewshot})")
    print(f"{'=' * 60}\n")

    try:
        model = SurprisePredictorLM(model_id=model_id, use_surprise=use_surprise)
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

    # lm-eval uses "metric_name,filter_name" keys. Try common patterns.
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
    surprise_results: dict,
    vanilla_results: dict,
    tasks: list[str],
    output_path: str,
    model_id: str,
    limit: int,
    num_fewshot: int,
) -> None:
    """Write a Markdown comparison report."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        f.write("# BBH Evaluation Results\n\n")
        f.write(f"**Model:** `{model_id}`\n\n")
        f.write(f"**Examples per task:** {limit}\n\n")
        f.write(f"**Few-shot:** {num_fewshot}\n\n")
        f.write(f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Per-Task Accuracy\n\n")
        f.write("| Task | Vanilla | Surprise-Augmented | Delta |\n")
        f.write("|------|---------|-------------------|-------|\n")

        deltas: list[float] = []
        for task in tasks:
            v_acc = extract_accuracy(vanilla_results, task)
            s_acc = extract_accuracy(surprise_results, task)

            v_str = f"{v_acc:.3f}" if v_acc is not None else "N/A"
            s_str = f"{s_acc:.3f}" if s_acc is not None else "N/A"

            if v_acc is not None and s_acc is not None:
                delta = s_acc - v_acc
                delta_str = f"{delta:+.3f}"
                deltas.append(delta)
            else:
                delta_str = "N/A"

            # Clean up task name for display.
            display_name = task.replace("bbh_fewshot_", "").replace("_", " ")
            f.write(f"| {display_name} | {v_str} | {s_str} | {delta_str} |\n")

        f.write("\n## Summary\n\n")

        if deltas:
            avg_delta = sum(deltas) / len(deltas)
            f.write(f"- **Average delta:** {avg_delta:+.4f}\n")
            f.write(f"- **Tasks evaluated:** {len(tasks)}\n")

            if abs(avg_delta) < 0.01:
                f.write(
                    "\n**Conclusion:** The surprise-augmented system introduces "
                    "negligible accuracy change relative to the vanilla baseline. "
                    "The infrastructure overhead does not degrade performance.\n"
                )
            elif avg_delta > 0:
                f.write(
                    "\n**Conclusion:** The surprise-augmented system shows a small "
                    "positive delta. On a 160M model with no KG content, this is "
                    "likely noise rather than a meaningful improvement.\n"
                )
            else:
                f.write(
                    "\n**Conclusion:** The surprise-augmented system shows a small "
                    "negative delta. Investigate whether joker token addition or "
                    "embedding resize introduced a regression.\n"
                )
        else:
            f.write("- No valid accuracy comparisons available.\n")

        f.write("\n## Notes\n\n")
        f.write(
            "- Pythia-160M is expected to perform near random on BBH reasoning "
            "tasks (absolute accuracy is not the point).\n"
        )
        f.write(
            "- The value of this benchmark is confirming that the surprise-predictor "
            "infrastructure does not *degrade* the base model's performance.\n"
        )
        f.write(
            "- For v0, the surprise-augmented model has the joker/KG infrastructure "
            "initialised but the KG is empty — no retrieval augmentation occurs "
            "during evaluation.\n"
        )

    print(f"\nReport written to: {output_path}")


def main() -> None:
    args = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    start_time = time.time()

    # Run surprise-augmented evaluation.
    surprise_results = run_evaluation(
        model_id=args.model_id,
        tasks=tasks,
        use_surprise=True,
        limit=args.limit,
        num_fewshot=args.num_fewshot,
    )

    # Run vanilla evaluation.
    vanilla_results = run_evaluation(
        model_id=args.model_id,
        tasks=tasks,
        use_surprise=False,
        limit=args.limit,
        num_fewshot=args.num_fewshot,
    )

    elapsed = time.time() - start_time
    print(f"\nTotal evaluation time: {elapsed:.1f}s")

    # Write comparison report.
    write_report(
        surprise_results=surprise_results,
        vanilla_results=vanilla_results,
        tasks=tasks,
        output_path=args.output,
        model_id=args.model_id,
        limit=args.limit,
        num_fewshot=args.num_fewshot,
    )

    # Optionally dump raw JSON results.
    if args.json_output:
        os.makedirs(os.path.dirname(args.json_output), exist_ok=True)
        combined = {
            "surprise": surprise_results.get("results", {}),
            "vanilla": vanilla_results.get("results", {}),
            "config": {
                "model_id": args.model_id,
                "tasks": tasks,
                "limit": args.limit,
                "num_fewshot": args.num_fewshot,
            },
        }
        with open(args.json_output, "w") as jf:
            json.dump(combined, jf, indent=2, default=str)
        print(f"JSON results written to: {args.json_output}")


if __name__ == "__main__":
    main()
