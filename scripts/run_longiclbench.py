"""LongICLBench GoEmotion evaluator.

Evaluates the surprise predictor system on GoEmotion classification:
  1. Loads GoEmotion data from HuggingFace (or falls back to synthetic).
  2. Builds a Round 1 prompt (1 demo per class = 28 demos).
  3. Runs vanilla vs v1 (direct retrieval via KG) modes.
  4. Scores via exact string match on predicted emotion label.
  5. Outputs JSON + Markdown results.

Usage:
    python scripts/run_longiclbench.py [--limit N] [--output DIR] [--model-id MODEL]
"""

from __future__ import annotations

import argparse
import json
import os
import random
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
from src.kg_populator import populate_for_longiclbench, _compute_embedding

# GoEmotion label map: 28 emotion classes
GOEMOTION_LABELS = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
]


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------


def _try_load_goemotion() -> tuple[list[dict], list[dict]] | None:
    """Try to load GoEmotion from HuggingFace datasets.

    Returns (demonstrations, test_examples) or None if unavailable.
    Each item: {"text": str, "label": str}
    """
    try:
        from datasets import load_dataset

        ds = load_dataset("go_emotions", "simplified", trust_remote_code=True)
    except Exception:
        return None

    train_split = ds.get("train")
    test_split = ds.get("test", ds.get("validation"))

    if train_split is None or test_split is None:
        return None

    # GoEmotion simplified has "text" and "labels" (list of ints)
    # Build label index
    label_names = GOEMOTION_LABELS

    # Collect 1 demo per class from train split
    demos_by_class: dict[str, dict | None] = {lbl: None for lbl in label_names}
    for row in train_split:
        text = row["text"]
        label_ids = row["labels"]
        # Use single-label examples only (cleaner)
        if len(label_ids) != 1:
            continue
        label_name = label_names[label_ids[0]]
        if demos_by_class[label_name] is None:
            demos_by_class[label_name] = {"text": text, "label": label_name}
        if all(v is not None for v in demos_by_class.values()):
            break

    # If we couldn't find all classes, fill gaps with multi-label (take first label)
    for row in train_split:
        if all(v is not None for v in demos_by_class.values()):
            break
        text = row["text"]
        label_ids = row["labels"]
        if not label_ids:
            continue
        label_name = label_names[label_ids[0]]
        if demos_by_class[label_name] is None:
            demos_by_class[label_name] = {"text": text, "label": label_name}

    demonstrations = [v for v in demos_by_class.values() if v is not None]

    # Collect test examples (single-label only for clean evaluation)
    test_examples = []
    for row in test_split:
        text = row["text"]
        label_ids = row["labels"]
        if len(label_ids) != 1:
            continue
        label_name = label_names[label_ids[0]]
        test_examples.append({"text": text, "label": label_name})

    if not demonstrations or not test_examples:
        return None

    return demonstrations, test_examples


def _generate_synthetic_goemotion(n_test: int = 50) -> tuple[list[dict], list[dict]]:
    """Generate synthetic emotion classification data for testing.

    Uses 10 synthetic emotion classes instead of 28 to keep it manageable.
    """
    synthetic_labels = [
        "joy",
        "anger",
        "sadness",
        "fear",
        "surprise",
        "disgust",
        "love",
        "gratitude",
        "confusion",
        "neutral",
    ]

    # Synthetic demonstrations
    demo_texts = {
        "joy": "I just got promoted at work, this is amazing!",
        "anger": "I can't believe they cancelled the event without any notice.",
        "sadness": "I really miss my grandmother who passed away last year.",
        "fear": "The turbulence on the flight was absolutely terrifying.",
        "surprise": "I had no idea they were planning a birthday party for me!",
        "disgust": "The food at that restaurant was absolutely revolting.",
        "love": "My partner surprised me with the most thoughtful gift today.",
        "gratitude": "Thank you so much for helping me move, I really appreciate it.",
        "confusion": "I don't understand why the instructions are so contradictory.",
        "neutral": "The meeting is scheduled for 3 PM in conference room B.",
    }

    demonstrations = [
        {"text": text, "label": label} for label, text in demo_texts.items()
    ]

    # Synthetic test examples
    test_pool = [
        ("This is the best day of my life!", "joy"),
        ("How dare they treat people like that!", "anger"),
        ("I feel so alone and empty inside.", "sadness"),
        ("What if the test results come back positive?", "fear"),
        ("Wait, you're saying we actually won?!", "surprise"),
        ("That behavior is absolutely repulsive.", "disgust"),
        ("I cherish every moment we spend together.", "love"),
        ("I'm so thankful for your kind words.", "gratitude"),
        ("I'm not sure what you mean by that.", "confusion"),
        ("The temperature today is 72 degrees Fahrenheit.", "neutral"),
        ("We're going to Disneyland tomorrow, I can't wait!", "joy"),
        ("They lied to us and wasted our time.", "anger"),
        ("Nobody remembered my birthday this year.", "sadness"),
        ("I keep hearing strange noises at night.", "fear"),
        ("I never expected to see you here!", "surprise"),
        ("The smell from the dumpster was unbearable.", "disgust"),
        ("You mean everything to me.", "love"),
        ("Thanks for covering my shift, you're a lifesaver.", "gratitude"),
        ("I'm lost, can someone explain what's happening?", "confusion"),
        ("The report is due next Monday.", "neutral"),
        ("I'm thrilled about the concert tickets!", "joy"),
        ("Stop interrupting me when I'm talking!", "anger"),
        ("The ending of that movie made me cry.", "sadness"),
        ("I'm worried about the upcoming surgery.", "fear"),
        ("You got me a puppy?! I had no idea!", "surprise"),
        ("That was the worst meal I've ever had.", "disgust"),
        ("Holding your hand makes everything better.", "love"),
        ("I really appreciate you listening to me.", "gratitude"),
        ("This manual makes no sense at all.", "confusion"),
        ("Please submit the form by Friday.", "neutral"),
        ("We won the championship, unbelievable!", "joy"),
        ("I'm furious about the unfair decision.", "anger"),
        ("Sometimes I just want to disappear.", "sadness"),
        ("The dark alley made my heart race.", "fear"),
        ("They just announced a sequel, what?!", "surprise"),
        ("I found a bug in my soup, gross.", "disgust"),
        ("I fall more in love with you every day.", "love"),
        ("Your generosity truly touched my heart.", "gratitude"),
        ("Wait, are we supposed to go left or right?", "confusion"),
        ("The office closes at 5 PM on weekdays.", "neutral"),
        ("I passed the exam with flying colors!", "joy"),
        ("They broke their promise again.", "anger"),
        ("My pet goldfish died today.", "sadness"),
        ("I'm scared of what the future holds.", "fear"),
        ("No way, that's actually real?!", "surprise"),
        ("The public restroom was absolutely filthy.", "disgust"),
        ("You are the sunshine in my life.", "love"),
        ("Thanks for always being there for me.", "gratitude"),
        ("I have no idea what just happened.", "confusion"),
        ("The bus arrives at 8:15 every morning.", "neutral"),
    ]

    test_examples = [{"text": t, "label": l} for t, l in test_pool[:n_test]]
    return demonstrations, test_examples


def _load_data(limit: int) -> tuple[list[dict], list[dict], bool]:
    """Load GoEmotion data. Returns (demonstrations, test_examples, is_real_data)."""
    result = _try_load_goemotion()
    if result is not None:
        demonstrations, test_examples = result
        print(
            f"Loaded GoEmotion from HuggingFace: {len(demonstrations)} demos, {len(test_examples)} test examples."
        )
        # Shuffle and limit test examples
        random.seed(42)
        random.shuffle(test_examples)
        return demonstrations, test_examples[:limit], True

    print("GoEmotion data unavailable from HuggingFace. Using synthetic data.")
    demonstrations, test_examples = _generate_synthetic_goemotion(n_test=max(limit, 50))
    random.seed(42)
    random.shuffle(test_examples)
    return demonstrations, test_examples[:limit], False


# ------------------------------------------------------------------
# Prompt construction
# ------------------------------------------------------------------


def _build_round1_prompt(demonstrations: list[dict], test_text: str) -> str:
    """Build a Round 1 GoEmotion prompt following the LongICLBench spec.

    Format:
        Given a comment, please predict the emotion category of this comment.
        The examples are as follows:
        comment: {demo1_text}
        emotion category: {demo1_label}
        ...
        comment: {test_text}
        emotion category:
    """
    lines = [
        "Given a comment, please predict the emotion category of this comment.",
        "The examples are as follows:",
    ]
    for demo in demonstrations:
        lines.append(f"comment: {demo['text']}")
        lines.append(f"emotion category: {demo['label']}")
    lines.append(f"comment: {test_text}")
    lines.append("emotion category:")
    return "\n".join(lines)


def _build_demo_strings(demonstrations: list[dict]) -> list[str]:
    """Build demonstration strings for KG population.

    Each demonstration is stored as a single string: 'comment: {text} -> emotion: {label}'.
    """
    return [
        f"comment: {demo['text']} -> emotion category: {demo['label']}"
        for demo in demonstrations
    ]


# ------------------------------------------------------------------
# Generation and evaluation
# ------------------------------------------------------------------


def _generate_text(model: LocalModel, prompt: str, max_tokens: int = 32) -> str:
    """Generate text from the local model (greedy decode)."""
    import torch

    tokenizer = model.tokenizer
    device = model.config.device
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    # Truncate to model's context window if needed (Pythia-160m: 2048)
    max_length = getattr(model.model.config, "max_position_embeddings", 2048)
    if input_ids.shape[1] > max_length - max_tokens:
        input_ids = input_ids[:, -(max_length - max_tokens) :]

    model.model.eval()
    with torch.no_grad():
        generated = model.model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = generated[0][input_ids.shape[1] :]
    output = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # Stop at newline (first line is the prediction)
    if "\n" in output:
        output = output[: output.index("\n")]

    return output.strip()


def _generate_with_retrieval(
    model: LocalModel,
    kg: KnowledgeGraph,
    prompt: str,
    max_tokens: int = 32,
    k: int = 3,
) -> str:
    """Generate with direct KG retrieval: embed prompt, query KG, prepend facts."""
    if len(kg) == 0:
        return _generate_text(model, prompt, max_tokens)

    query_emb = _compute_embedding(model, prompt)
    norm = np.linalg.norm(query_emb)
    if norm > 0:
        query_emb = query_emb / norm

    results = kg.search(query_emb, k=k)
    facts = [r["text"] for r in results]

    if facts:
        lines_list = "\n".join(f"- {fact}" for fact in facts)
        prefix = f"Retrieved knowledge:\n{lines_list}\n\n"
        augmented_prompt = prefix + prompt
    else:
        augmented_prompt = prompt

    return _generate_text(model, augmented_prompt, max_tokens)


def _extract_prediction(output: str) -> str:
    """Extract the predicted label from model output.

    Takes the first line, lowercases, strips whitespace and punctuation.
    """
    pred = output.strip().lower()
    # Take first line only
    if "\n" in pred:
        pred = pred[: pred.index("\n")]
    # Strip common leading/trailing punctuation
    pred = pred.strip(" .,;:-\"'")
    return pred


def _check_match(predicted: str, gold: str) -> bool:
    """Check exact string match (case-insensitive, stripped)."""
    return predicted.strip().lower() == gold.strip().lower()


# ------------------------------------------------------------------
# Main evaluation
# ------------------------------------------------------------------


def run_evaluation(args: argparse.Namespace) -> dict:
    """Run the LongICLBench GoEmotion evaluation."""
    print(f"Loading GoEmotion data (limit={args.limit})...")
    demonstrations, test_examples, is_real = _load_data(args.limit)
    print(
        f"Using {len(demonstrations)} demonstrations, {len(test_examples)} test examples."
    )

    # Check token budget for the prompt
    print("Initializing model...")
    config = ModelConfig(model_id=args.model_id)
    model = LocalModel(config)

    # Estimate token count for Round 1 prompt
    sample_prompt = _build_round1_prompt(demonstrations, "test")
    token_count = len(model.tokenizer.encode(sample_prompt))
    max_ctx = getattr(model.model.config, "max_position_embeddings", 2048)
    print(f"Round 1 prompt: ~{token_count} tokens (model context: {max_ctx})")

    if token_count > max_ctx - 32:
        print(
            f"WARNING: Prompt ({token_count} tokens) may exceed context window ({max_ctx})."
        )
        print("Truncation will occur. Results may be unreliable.")

    # Build KG for v1 mode
    hidden_size = model.model.config.hidden_size
    kg = KnowledgeGraph(embedding_dim=hidden_size)
    demo_strings = _build_demo_strings(demonstrations)
    n_kg = populate_for_longiclbench(kg, model, demo_strings)
    print(f"KG populated with {n_kg} demonstrations.")

    results = []
    vanilla_correct = 0
    v1_correct = 0

    for i, example in enumerate(test_examples):
        text = example["text"]
        gold = example["label"]

        prompt = _build_round1_prompt(demonstrations, text)

        print(f"\n[{i + 1}/{len(test_examples)}] Gold: {gold}")

        # --- Vanilla ---
        t0 = time.time()
        vanilla_raw = _generate_text(model, prompt)
        vanilla_time = time.time() - t0
        vanilla_pred = _extract_prediction(vanilla_raw)
        vanilla_match = _check_match(vanilla_pred, gold)
        if vanilla_match:
            vanilla_correct += 1

        # --- V1 (direct retrieval) ---
        # Use a shorter prompt for v1: just the test comment (KG provides context)
        v1_prompt = (
            "Given a comment, please predict the emotion category of this comment.\n"
            f"comment: {text}\n"
            "emotion category:"
        )
        t0 = time.time()
        v1_raw = _generate_with_retrieval(model, kg, v1_prompt)
        v1_time = time.time() - t0
        v1_pred = _extract_prediction(v1_raw)
        v1_match = _check_match(v1_pred, gold)
        if v1_match:
            v1_correct += 1

        result = {
            "example_idx": i,
            "comment": text[:200],
            "gold_label": gold,
            "vanilla_pred": vanilla_pred,
            "v1_pred": v1_pred,
            "vanilla_raw": vanilla_raw[:200],
            "v1_raw": v1_raw[:200],
            "vanilla_correct": vanilla_match,
            "v1_correct": v1_match,
            "vanilla_time_s": round(vanilla_time, 2),
            "v1_time_s": round(v1_time, 2),
        }
        results.append(result)

        print(
            f"  Vanilla: '{vanilla_pred}' ({'CORRECT' if vanilla_match else 'WRONG'})"
        )
        print(f"  V1:      '{v1_pred}' ({'CORRECT' if v1_match else 'WRONG'})")

    n_examples = len(results)
    vanilla_acc = vanilla_correct / n_examples if n_examples > 0 else 0.0
    v1_acc = v1_correct / n_examples if n_examples > 0 else 0.0

    # Per-class breakdown
    class_stats: dict[str, dict] = {}
    for r in results:
        gold = r["gold_label"]
        if gold not in class_stats:
            class_stats[gold] = {"total": 0, "vanilla_correct": 0, "v1_correct": 0}
        class_stats[gold]["total"] += 1
        if r["vanilla_correct"]:
            class_stats[gold]["vanilla_correct"] += 1
        if r["v1_correct"]:
            class_stats[gold]["v1_correct"] += 1

    summary = {
        "n_examples": n_examples,
        "n_demonstrations": len(demonstrations),
        "vanilla_correct": vanilla_correct,
        "v1_correct": v1_correct,
        "vanilla_accuracy": round(vanilla_acc, 4),
        "v1_accuracy": round(v1_acc, 4),
        "delta": round(v1_acc - vanilla_acc, 4),
        "data_source": "goemotion" if is_real else "synthetic",
        "model_id": args.model_id,
        "prompt_tokens": token_count,
        "per_class": {
            label: {
                "total": stats["total"],
                "vanilla_acc": round(stats["vanilla_correct"] / stats["total"], 4)
                if stats["total"] > 0
                else 0.0,
                "v1_acc": round(stats["v1_correct"] / stats["total"], 4)
                if stats["total"] > 0
                else 0.0,
            }
            for label, stats in sorted(class_stats.items())
        },
    }

    return {"summary": summary, "results": results}


def _write_markdown_report(data: dict, output_path: Path) -> None:
    """Write a Markdown report from evaluation results."""
    summary = data["summary"]
    results = data["results"]

    lines = [
        "# LongICLBench GoEmotion Evaluation Results",
        "",
        f"**Model:** {summary['model_id']}",
        f"**Data source:** {summary['data_source']}",
        f"**Round:** 1 (1 demo per class)",
        f"**Demonstrations:** {summary['n_demonstrations']}",
        f"**Test examples:** {summary['n_examples']}",
        f"**Prompt tokens:** ~{summary['prompt_tokens']}",
        "",
        "## Summary",
        "",
        "| Mode | Correct | Accuracy |",
        "|------|---------|----------|",
        f"| Vanilla (full prompt) | {summary['vanilla_correct']}/{summary['n_examples']} | {summary['vanilla_accuracy']:.2%} |",
        f"| V1 (KG retrieval) | {summary['v1_correct']}/{summary['n_examples']} | {summary['v1_accuracy']:.2%} |",
        f"| **Delta** | | **{summary['delta']:+.2%}** |",
        "",
        "## Per-Class Breakdown",
        "",
        "| Emotion | Count | Vanilla Acc | V1 Acc |",
        "|---------|-------|------------|--------|",
    ]

    for label, stats in sorted(summary.get("per_class", {}).items()):
        lines.append(
            f"| {label} | {stats['total']} | {stats['vanilla_acc']:.2%} | {stats['v1_acc']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Sample Predictions",
            "",
            "| # | Comment | Gold | Vanilla | V1 |",
            "|---|---------|------|---------|-----|",
        ]
    )

    for r in results[:20]:
        v_icon = "Y" if r["vanilla_correct"] else "N"
        v1_icon = "Y" if r["v1_correct"] else "N"
        comment = r["comment"][:60].replace("|", "/")
        lines.append(
            f"| {r['example_idx']} | {comment} | {r['gold_label']} | "
            f"{r['vanilla_pred']} ({v_icon}) | {r['v1_pred']} ({v1_icon}) |"
        )

    lines.append(
        f"\n*Evaluation uses exact string match (lowercase, stripped) on first line of output.*"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    print(f"Markdown report written to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LongICLBench GoEmotion evaluator (Round 1)."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Max number of test examples (default: 20).",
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = run_evaluation(args)

    # Write JSON results
    json_path = output_dir / "longiclbench_results.json"
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"\nJSON results written to {json_path}")

    # Write Markdown report
    md_path = output_dir / "longiclbench_results.md"
    _write_markdown_report(data, md_path)


if __name__ == "__main__":
    main()
