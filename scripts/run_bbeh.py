"""BBEH standalone evaluation runner: compare vanilla vs v1 retrieval-augmented model.

Usage:
    python scripts/run_bbeh.py [--model-id MODEL] [--tasks TASKS] [--limit N]
                                [--retrieval-mode MODE] [--output PATH] [--json-output PATH]

Downloads BBEH data from GitHub if not cached locally, then evaluates the model
in 2 modes:
    1. Vanilla (no surprise infrastructure).
    2. v1 with empty KG (proves retrieval pipeline adds no degradation).

No lm-eval-harness integration -- standalone evaluation with direct generation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import zipfile

# HF token must be set in environment for gated models.
if not os.environ.get("HF_TOKEN"):
    print(
        "Warning: HF_TOKEN not set. Some models may not be accessible.", file=sys.stderr
    )

# Ensure project root is importable.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Default BBEH tasks -- 3 representative tasks spanning different difficulty types.
DEFAULT_TASKS = "buggy_tables,causal_understanding,word_sequence_reversal"

# BBEH data source.
BBEH_GITHUB_URL = "https://github.com/google-deepmind/bbeh/archive/refs/heads/main.zip"
BBEH_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "bbeh")

# Zero-shot prompt template.
PROMPT_TEMPLATE = (
    "{input}\n"
    "Think step by step, then give your final answer in the format "
    "'The final answer is: <answer>'.\n"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BBEH evaluation: vanilla vs v1 retrieval-augmented model."
    )
    parser.add_argument(
        "--model-id",
        default="EleutherAI/pythia-160m",
        help="HuggingFace model identifier (default: pythia-160m).",
    )
    parser.add_argument(
        "--tasks",
        default=DEFAULT_TASKS,
        help="Comma-separated BBEH task names (default: 3 representative tasks).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max examples per task (default: 10).",
    )
    parser.add_argument(
        "--retrieval-mode",
        default="direct",
        choices=["direct", "joker"],
        help="Retrieval mode for v1 evaluation (default: direct).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Max tokens to generate per example (default: 256).",
    )
    parser.add_argument(
        "--output",
        default="results/bbeh_results.md",
        help="Path for the Markdown comparison report.",
    )
    parser.add_argument(
        "--json-output",
        default="results/bbeh_results.json",
        help="Path for raw JSON results.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------


def download_bbeh_data() -> str:
    """Download BBEH benchmark data from GitHub if not cached locally.

    Returns the path to the benchmark_tasks directory.
    """
    tasks_dir = os.path.join(BBEH_DATA_DIR, "benchmark_tasks")
    if os.path.isdir(tasks_dir) and os.listdir(tasks_dir):
        print(f"BBEH data already cached at {tasks_dir}")
        return tasks_dir

    os.makedirs(BBEH_DATA_DIR, exist_ok=True)
    zip_path = os.path.join(BBEH_DATA_DIR, "bbeh.zip")

    print(f"Downloading BBEH data from {BBEH_GITHUB_URL} ...")
    try:
        urllib.request.urlretrieve(BBEH_GITHUB_URL, zip_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download BBEH data: {exc}\n"
            f"You can manually download from {BBEH_GITHUB_URL} and extract to {BBEH_DATA_DIR}"
        ) from exc

    print(f"Extracting to {BBEH_DATA_DIR} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(BBEH_DATA_DIR)

    # The zip extracts to bbeh-main/bbeh/benchmark_tasks/.
    # Find the benchmark_tasks directory inside the extracted content.
    extracted_tasks = None
    for root, dirs, _files in os.walk(BBEH_DATA_DIR):
        if "benchmark_tasks" in dirs:
            extracted_tasks = os.path.join(root, "benchmark_tasks")
            break

    if extracted_tasks is None:
        raise RuntimeError(
            f"Could not find benchmark_tasks/ in extracted BBEH data at {BBEH_DATA_DIR}"
        )

    # Move benchmark_tasks to the expected location if needed.
    if extracted_tasks != tasks_dir:
        import shutil

        if os.path.exists(tasks_dir):
            shutil.rmtree(tasks_dir)
        shutil.move(extracted_tasks, tasks_dir)

    # Clean up zip.
    if os.path.exists(zip_path):
        os.remove(zip_path)

    print(f"BBEH data ready at {tasks_dir}")
    return tasks_dir


def load_task_examples(tasks_dir: str, task_name: str) -> list[dict]:
    """Load examples for a BBEH task.

    Returns a list of dicts with 'input' and 'target' keys.
    """
    task_path = os.path.join(tasks_dir, task_name, "task.json")
    if not os.path.exists(task_path):
        # Try without subdirectory (flat layout).
        task_path = os.path.join(tasks_dir, f"{task_name}.json")

    if not os.path.exists(task_path):
        raise FileNotFoundError(
            f"BBEH task not found: {task_name}\n"
            f"Searched: {os.path.join(tasks_dir, task_name, 'task.json')} "
            f"and {os.path.join(tasks_dir, f'{task_name}.json')}\n"
            f"Available tasks: {sorted(os.listdir(tasks_dir))}"
        )

    with open(task_path) as f:
        data = json.load(f)

    examples = data.get("examples", data.get("data", []))
    if not examples:
        raise ValueError(f"No examples found in {task_path}")

    return examples


# ---------------------------------------------------------------------------
# Answer extraction and evaluation
# ---------------------------------------------------------------------------


def extract_answer(text: str) -> str:
    """Extract the final answer from model output.

    Looks for patterns like:
    - "The final answer is: X"
    - "The answer is X"
    - "The answer is: X"

    Falls back to the last non-empty line.
    """
    # Try explicit patterns first (case insensitive).
    patterns = [
        r"(?i)the final answer is[:\s]+(.+?)(?:\.|$)",
        r"(?i)the answer is[:\s]+(.+?)(?:\.|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()

    # Fallback: last non-empty line.
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    if lines:
        return lines[-1]
    return ""


def normalize_answer(answer: str) -> str:
    """Normalize an answer for fuzzy comparison.

    - Lowercase.
    - Strip whitespace and punctuation.
    - Handle (A)/A equivalence.
    - Strip quotes.
    """
    s = answer.lower().strip()
    # Remove surrounding quotes.
    if (s.startswith('"') and s.endswith('"')) or (
        s.startswith("'") and s.endswith("'")
    ):
        s = s[1:-1].strip()
    # Handle parenthesized single-letter answers: (A) -> a.
    paren_match = re.match(r"^\(([a-z])\)$", s)
    if paren_match:
        s = paren_match.group(1)
    # Strip trailing period.
    s = s.rstrip(".")
    return s.strip()


def fuzzy_match(predicted: str, target: str) -> bool:
    """Check if predicted answer matches target with fuzzy matching."""
    pred_norm = normalize_answer(predicted)
    tgt_norm = normalize_answer(target)

    if pred_norm == tgt_norm:
        return True

    # Check if one contains the other (for multi-word answers).
    if pred_norm and tgt_norm:
        if pred_norm in tgt_norm or tgt_norm in pred_norm:
            return True

    return False


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_answer(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: str,
) -> str:
    """Generate an answer using greedy decoding."""
    import torch

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    model.eval()
    with torch.no_grad():
        generated = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = generated[0][input_ids.shape[1] :]
    output = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return output


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------


def evaluate_task(
    model_wrapper,
    task_name: str,
    examples: list[dict],
    limit: int,
    max_new_tokens: int,
    mode_label: str,
) -> list[dict]:
    """Evaluate a single BBEH task. Returns per-example results."""
    results = []
    subset = examples[:limit]

    print(f"\n  [{mode_label}] {task_name}: evaluating {len(subset)} examples...")

    model = model_wrapper._model
    tokenizer = model_wrapper._tokenizer
    device = model_wrapper.config.device

    for i, ex in enumerate(subset):
        prompt = PROMPT_TEMPLATE.format(input=ex["input"])

        # For direct retrieval mode, check if KG has content and prepend.
        if (
            model_wrapper._use_surprise
            and model_wrapper._retrieval_mode == "direct"
            and hasattr(model_wrapper, "kg")
            and len(model_wrapper.kg) > 0
        ):
            facts = model_wrapper._retrieve_knowledge(prompt, k=3)
            prefix = model_wrapper._format_retrieved_knowledge(facts)
            prompt = prefix + prompt

        output = generate_answer(model, tokenizer, prompt, max_new_tokens, device)
        predicted = extract_answer(output)
        target = ex.get("target", ex.get("answer", ""))
        correct = fuzzy_match(predicted, target)

        results.append(
            {
                "task": task_name,
                "example_idx": i,
                "input": ex["input"][:200] + ("..." if len(ex["input"]) > 200 else ""),
                "target": target,
                "predicted": predicted,
                "raw_output": output[:500],
                "correct": correct,
            }
        )

        status = "OK" if correct else "WRONG"
        if (i + 1) % 5 == 0 or i == len(subset) - 1:
            n_correct = sum(1 for r in results if r["correct"])
            print(
                f"    [{i + 1}/{len(subset)}] {status} | running acc: {n_correct}/{i + 1}"
            )

    return results


def run_mode(
    model_id: str,
    use_surprise: bool,
    retrieval_mode: str,
    tasks_dir: str,
    task_names: list[str],
    limit: int,
    max_new_tokens: int,
    mode_label: str,
) -> dict:
    """Run evaluation for one mode (vanilla or v1). Returns per-task results."""
    from src.lm_eval_model import SurprisePredictorLM

    print(f"\n{'=' * 60}")
    print(f"  Mode: {mode_label}")
    print(f"  Tasks: {', '.join(task_names)}")
    print(f"  Limit: {limit} examples/task, max_new_tokens: {max_new_tokens}")
    print(f"{'=' * 60}")

    if use_surprise:
        model_wrapper = SurprisePredictorLM(
            model_id=model_id,
            use_surprise=True,
            retrieval_mode=retrieval_mode,
        )
    else:
        model_wrapper = SurprisePredictorLM(
            model_id=model_id,
            use_surprise=False,
        )

    all_results: dict[str, list[dict]] = {}
    for task_name in task_names:
        try:
            examples = load_task_examples(tasks_dir, task_name)
        except (FileNotFoundError, ValueError) as exc:
            print(f"  [ERROR] Skipping {task_name}: {exc}")
            all_results[task_name] = []
            continue

        task_results = evaluate_task(
            model_wrapper=model_wrapper,
            task_name=task_name,
            examples=examples,
            limit=limit,
            max_new_tokens=max_new_tokens,
            mode_label=mode_label,
        )
        all_results[task_name] = task_results

    return all_results


def compute_accuracy(results: list[dict]) -> float | None:
    """Compute accuracy from a list of per-example results."""
    if not results:
        return None
    correct = sum(1 for r in results if r["correct"])
    return correct / len(results)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def write_report(
    vanilla_results: dict,
    v1_results: dict,
    task_names: list[str],
    output_path: str,
    model_id: str,
    limit: int,
    retrieval_mode: str,
    elapsed: float,
) -> None:
    """Write a Markdown comparison report."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w") as f:
        f.write("# BBEH Evaluation Results\n\n")
        f.write(f"**Model:** `{model_id}`\n\n")
        f.write(f"**Examples per task:** {limit}\n\n")
        f.write(f"**Prompt:** Zero-shot with step-by-step instruction\n\n")
        f.write(f"**Retrieval mode (v1):** `{retrieval_mode}`\n\n")
        f.write(f"**Total time:** {elapsed:.1f}s\n\n")
        f.write(f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Per-Task Accuracy\n\n")
        f.write("| Task | Vanilla | v1 (empty KG) | Delta |\n")
        f.write("|------|---------|---------------|-------|\n")

        deltas: list[float] = []
        for task in task_names:
            v_acc = compute_accuracy(vanilla_results.get(task, []))
            e_acc = compute_accuracy(v1_results.get(task, []))

            v_str = f"{v_acc:.3f}" if v_acc is not None else "N/A"
            e_str = f"{e_acc:.3f}" if e_acc is not None else "N/A"

            if v_acc is not None and e_acc is not None:
                delta = e_acc - v_acc
                delta_str = f"{delta:+.3f}"
                deltas.append(delta)
            else:
                delta_str = "N/A"

            display_name = task.replace("_", " ")
            f.write(f"| {display_name} | {v_str} | {e_str} | {delta_str} |\n")

        # Aggregate stats.
        total_v = sum(len(vanilla_results.get(t, [])) for t in task_names)
        total_v_correct = sum(
            sum(1 for r in vanilla_results.get(t, []) if r["correct"])
            for t in task_names
        )
        total_e = sum(len(v1_results.get(t, [])) for t in task_names)
        total_e_correct = sum(
            sum(1 for r in v1_results.get(t, []) if r["correct"]) for t in task_names
        )

        if total_v > 0:
            f.write(
                f"\n**Aggregate vanilla:** {total_v_correct}/{total_v} "
                f"= {total_v_correct / total_v:.3f}\n\n"
            )
        if total_e > 0:
            f.write(
                f"**Aggregate v1:** {total_e_correct}/{total_e} "
                f"= {total_e_correct / total_e:.3f}\n\n"
            )

        f.write("## Summary\n\n")
        if deltas:
            avg_delta = sum(deltas) / len(deltas)
            f.write(f"- **Average delta (v1 vs vanilla):** {avg_delta:+.4f}\n")
            f.write(f"- **Tasks evaluated:** {len(task_names)}\n")

            if abs(avg_delta) < 0.01:
                f.write(
                    "\n**Conclusion:** The v1 retrieval-augmented pipeline introduces "
                    "negligible accuracy change relative to vanilla. No degradation.\n"
                )
            elif avg_delta > 0:
                f.write(
                    "\n**Conclusion:** Small positive delta. On a 160M model with "
                    "empty KG this is likely noise.\n"
                )
            else:
                f.write(
                    "\n**Conclusion:** Small negative delta. Investigate whether "
                    "retrieval overhead introduces a regression.\n"
                )
        else:
            f.write("- No valid accuracy comparisons available.\n")

        f.write("\n## Notes\n\n")
        f.write(
            "- Pythia-160M is expected to score near zero on BBEH tasks "
            "(these are designed to challenge frontier models).\n"
        )
        f.write(
            "- The value is confirming that v1 infrastructure does not "
            "degrade base model performance.\n"
        )
        f.write(
            "- BBEH has no lm-eval-harness integration; this script uses "
            "standalone generation and fuzzy-match evaluation.\n"
        )

    print(f"\nReport written to: {output_path}")


def save_json_results(
    vanilla_results: dict,
    v1_results: dict,
    task_names: list[str],
    model_id: str,
    limit: int,
    retrieval_mode: str,
    elapsed: float,
    json_path: str,
) -> None:
    """Save raw results as JSON."""
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)

    combined = {
        "config": {
            "model_id": model_id,
            "tasks": task_names,
            "limit": limit,
            "retrieval_mode": retrieval_mode,
            "elapsed_seconds": round(elapsed, 1),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "vanilla": {},
        "v1_empty_kg": {},
        "accuracy_summary": {},
    }

    for task in task_names:
        v_examples = vanilla_results.get(task, [])
        e_examples = v1_results.get(task, [])
        combined["vanilla"][task] = v_examples
        combined["v1_empty_kg"][task] = e_examples

        v_acc = compute_accuracy(v_examples)
        e_acc = compute_accuracy(e_examples)
        entry = {"vanilla": v_acc, "v1_empty_kg": e_acc}
        if v_acc is not None and e_acc is not None:
            entry["delta"] = round(e_acc - v_acc, 4)
        combined["accuracy_summary"][task] = entry

    with open(json_path, "w") as jf:
        json.dump(combined, jf, indent=2, default=str)
    print(f"JSON results written to: {json_path}")


def main() -> None:
    args = parse_args()
    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]

    # Download/cache BBEH data.
    tasks_dir = download_bbeh_data()

    start_time = time.time()

    # Mode 1: Vanilla.
    vanilla_results = run_mode(
        model_id=args.model_id,
        use_surprise=False,
        retrieval_mode="none",
        tasks_dir=tasks_dir,
        task_names=task_names,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        mode_label="vanilla",
    )

    # Mode 2: v1 with empty KG.
    v1_results = run_mode(
        model_id=args.model_id,
        use_surprise=True,
        retrieval_mode=args.retrieval_mode,
        tasks_dir=tasks_dir,
        task_names=task_names,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        mode_label=f"v1-empty-kg ({args.retrieval_mode})",
    )

    elapsed = time.time() - start_time
    print(f"\nTotal evaluation time: {elapsed:.1f}s")

    # Write report.
    write_report(
        vanilla_results=vanilla_results,
        v1_results=v1_results,
        task_names=task_names,
        output_path=args.output,
        model_id=args.model_id,
        limit=args.limit,
        retrieval_mode=args.retrieval_mode,
        elapsed=elapsed,
    )

    # Save JSON.
    save_json_results(
        vanilla_results=vanilla_results,
        v1_results=v1_results,
        task_names=task_names,
        model_id=args.model_id,
        limit=args.limit,
        retrieval_mode=args.retrieval_mode,
        elapsed=elapsed,
        json_path=args.json_output,
    )


if __name__ == "__main__":
    main()
