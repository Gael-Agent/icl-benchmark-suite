"""B4: LLM-Augmented Reasoning Benchmark — Does KG retrieval improve answer prediction?

Tests whether injecting retrieved knowledge from the surprise predictor's KG
into a model's context improves its ability to predict the correct answer.

Instead of calling an external LLM API, this benchmark uses the local model
itself (Pythia-1.4B) to evaluate whether context injection helps. Two metrics:

1. **Perplexity reduction**: Does the correct answer have lower perplexity
   when the retrieved context is prepended?
2. **Generation accuracy**: When generating from the question prompt, does
   the correct answer appear more often with context injection?

Conditions:
  1. Model alone (baseline) on rare questions
  2. Model + oracle fact (gold fact_text injected directly)
  3. Model + our system (KG retrieval of top-3 facts)
  4. Noise test: Model alone vs Model + system on popular questions

Usage:
    python scripts/run_b4_llm_augmented.py [--model-id MODEL] [--num-rare N]
        [--num-popular N] [--skip-oracle] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Ensure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ModelConfig
from src.knowledge_graph import KnowledgeGraph
from src.models import LocalModel

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

POPQA_DIR = PROJECT_ROOT / "data" / "popqa"


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------


def load_entities(path: Path) -> list[dict]:
    """Load a PopQA JSON file and return list of entity dicts."""
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------
# Answer checking (for generation)
# ------------------------------------------------------------------


def check_answer(response: str, acceptable_answers: list[str]) -> bool:
    """Return True if any acceptable answer appears as a substring in response."""
    response_lower = response.lower().strip()
    for ans in acceptable_answers:
        if ans.lower() in response_lower:
            return True
    return False


# ------------------------------------------------------------------
# Prompt builders
# ------------------------------------------------------------------


def prompt_bare(question: str) -> str:
    return f"Question: {question}\nAnswer:"


def prompt_oracle(question: str, fact_text: str) -> str:
    return f"Context: {fact_text}\n\nQuestion: {question}\nAnswer:"


def prompt_retrieved(question: str, retrieved_facts: list[str]) -> str:
    facts_block = "\n".join(f"- {f}" for f in retrieved_facts)
    return f"Context:\n{facts_block}\n\nQuestion: {question}\nAnswer:"


# ------------------------------------------------------------------
# Embedding helper
# ------------------------------------------------------------------


@torch.no_grad()
def embed_text(local_model: LocalModel, text: str) -> np.ndarray:
    """Compute L2-normalized embedding using last-token hidden state."""
    encoding = local_model.tokenizer(text, return_tensors="pt").to(
        local_model.config.device
    )
    seq_len = encoding["input_ids"].shape[1]
    hidden = local_model.get_hidden_state(text, seq_len - 1)
    vec = hidden.cpu().numpy().astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


# ------------------------------------------------------------------
# Perplexity computation
# ------------------------------------------------------------------


@torch.no_grad()
def compute_answer_perplexity(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    answer: str,
    device: str,
) -> float:
    """Compute perplexity of the answer tokens given the prompt as context.

    Lower perplexity = model finds the answer more likely given the context.
    This isolates whether context injection helps the model predict the answer.
    """
    # Tokenize prompt alone to find boundary
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids
    prompt_len = prompt_ids.shape[1]

    # Tokenize full text (prompt + answer)
    full_text = prompt + " " + answer
    full_enc = tokenizer(full_text, return_tensors="pt").to(device)
    full_ids = full_enc.input_ids

    if full_ids.shape[1] <= prompt_len:
        return float("inf")

    outputs = model(full_ids)
    logits = outputs.logits  # (1, seq_len, vocab)

    # Shifted: logits[:, t, :] predicts token at position t+1
    shift_logits = logits[:, :-1, :]
    shift_labels = full_ids[:, 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

    # Only score the answer tokens (after the prompt)
    start_idx = max(prompt_len - 1, 0)
    answer_log_probs = token_log_probs[0, start_idx:]

    if answer_log_probs.numel() == 0:
        return float("inf")

    # Perplexity = exp(-mean_log_prob)
    avg_neg_log_prob = -answer_log_probs.mean().item()
    return float(np.exp(avg_neg_log_prob))


@torch.no_grad()
def generate_answer(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 30,
) -> str:
    """Generate a short answer from the prompt."""
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    new_tokens = generated[0][input_ids.shape[1] :]
    output = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # Stop at newline or period for cleaner answers
    for stop in ["\n", ". ", "Question:"]:
        if stop in output:
            output = output[: output.index(stop)]

    return output.strip()


# ------------------------------------------------------------------
# Markdown report
# ------------------------------------------------------------------


def write_markdown_report(results: dict, path: Path) -> None:
    m = results["metrics"]
    lines = [
        "# B4: LLM-Augmented Reasoning Benchmark",
        "",
        f"**Model:** `{results['model_id']}`",
        f"**Rare questions:** {results['num_rare_questions']}",
        f"**Popular questions:** {results['num_popular_questions']}",
        f"**Runtime:** {results['timing']['total_seconds']:.1f}s",
        "",
        "## Method",
        "",
        "This benchmark tests whether injecting retrieved knowledge into the model's",
        "context improves its ability to predict the correct answer. Two metrics:",
        "",
        "1. **Perplexity reduction**: lower perplexity of the answer tokens = model",
        "   finds the answer more likely with the given context.",
        "2. **Generation accuracy**: fraction of questions where the generated text",
        "   contains any acceptable answer.",
        "",
        "## Rare-Entity Results — Perplexity",
        "",
        "| Condition | Median PPL | Mean PPL |",
        "|-----------|------------|----------|",
        f"| Model alone | {m['rare_ppl_bare_median']:.1f} | {m['rare_ppl_bare_mean']:.1f} |",
    ]

    if m.get("rare_ppl_oracle_median") is not None:
        lines.append(
            f"| Model + oracle | {m['rare_ppl_oracle_median']:.1f} | {m['rare_ppl_oracle_mean']:.1f} |"
        )

    lines.extend(
        [
            f"| Model + system (top-3 KG) | {m['rare_ppl_system_median']:.1f} | {m['rare_ppl_system_mean']:.1f} |",
            "",
            f"**Perplexity reduction (system vs bare):** {m['ppl_reduction_pct']:.1f}%",
            "",
            "## Rare-Entity Results — Generation",
            "",
            "| Condition | Accuracy |",
            "|-----------|----------|",
            f"| Model alone | {m['rare_gen_bare_accuracy']:.2%} |",
        ]
    )

    if m.get("rare_gen_oracle_accuracy") is not None:
        lines.append(f"| Model + oracle | {m['rare_gen_oracle_accuracy']:.2%} |")

    lines.extend(
        [
            f"| Model + system (top-3 KG) | {m['rare_gen_system_accuracy']:.2%} |",
            "",
            f"**Accuracy lift (system vs bare):** {m['gen_accuracy_lift']:+.2%}",
            "",
            "## Noise Test (Popular Questions)",
            "",
            f"- **Model alone:** {m['popular_gen_bare_accuracy']:.2%}",
            f"- **Model + system:** {m['popular_gen_system_accuracy']:.2%}",
            f"- **Noise penalty:** {m['noise_penalty']:+.2%}",
            f"- **PPL bare median:** {m['popular_ppl_bare_median']:.1f}",
            f"- **PPL system median:** {m['popular_ppl_system_median']:.1f}",
            "",
            "## Interpretation",
            "",
        ]
    )

    ppl_red = m["ppl_reduction_pct"]
    if ppl_red > 10:
        lines.append(
            f"Perplexity reduction of {ppl_red:.1f}% shows that retrieved context "
            "meaningfully helps the model predict correct answers. The KG retrieval "
            "is providing useful information."
        )
    elif ppl_red > 0:
        lines.append(
            f"Modest perplexity reduction of {ppl_red:.1f}% indicates some benefit "
            "from retrieval, though retrieval quality limits the full potential."
        )
    else:
        lines.append(
            f"Perplexity increased by {-ppl_red:.1f}% — retrieved context is not "
            "helping (or actively hurting). This suggests retrieval quality issues."
        )

    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="B4: LLM-Augmented Reasoning Benchmark (local model)"
    )
    parser.add_argument(
        "--model-id",
        default="EleutherAI/pythia-1.4b",
        help="HuggingFace model (default: EleutherAI/pythia-1.4b)",
    )
    parser.add_argument(
        "--num-rare",
        type=int,
        default=100,
        help="Number of rare questions (default: 100)",
    )
    parser.add_argument(
        "--num-popular",
        type=int,
        default=50,
        help="Number of popular questions for noise test (default: 50)",
    )
    parser.add_argument("--output", default="results/b4_llm_augmented.md")
    parser.add_argument("--json-output", default="results/b4_llm_augmented.json")
    parser.add_argument("--skip-oracle", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print first 3 prompts without running full benchmark",
    )
    args = parser.parse_args()

    output_md = Path(args.output)
    output_json = Path(args.json_output)

    # ---- Load data ----
    print("Loading PopQA data...", flush=True)
    rare_all = load_entities(POPQA_DIR / "rare_100.json")
    popular_all = load_entities(POPQA_DIR / "popular_100.json")
    rare = rare_all[: args.num_rare]
    popular = popular_all[: args.num_popular]
    print(f"  Rare: {len(rare)}, Popular: {len(popular)}", flush=True)

    # ---- Load model ----
    print(f"\nLoading model ({args.model_id})...", flush=True)
    config = ModelConfig(model_id=args.model_id)
    print(f"  Device: {config.device}", flush=True)
    local_model = LocalModel(config)
    local_model.model.eval()
    model = local_model.model
    tokenizer = local_model.tokenizer
    device = config.device
    hidden_size = model.config.hidden_size
    print(f"  Hidden size: {hidden_size}", flush=True)

    # ---- Build KG from rare facts ----
    print("\nBuilding KG from rare facts...", flush=True)
    kg = KnowledgeGraph(embedding_dim=hidden_size)
    kg_start = time.time()
    for i, entity in enumerate(rare):
        emb = embed_text(local_model, entity["fact_text"])
        kg.add_entry(
            entity["fact_text"],
            emb,
            metadata={"id": entity["id"], "subject": entity["subject"]},
        )
        if (i + 1) % 20 == 0:
            print(f"  KG: {i + 1}/{len(rare)}", flush=True)
    kg_time = time.time() - kg_start
    print(f"  KG built: {len(kg)} entries in {kg_time:.1f}s", flush=True)

    # ---- Dry run ----
    if args.dry_run:
        print("\n=== DRY RUN ===\n", flush=True)
        for i, e in enumerate(rare[:3]):
            q, ft = e["question"], e["fact_text"]
            ans = e["answer"][0] if e["answer"] else "?"
            print(f"--- Q{i + 1}: {q} (answer: {ans}) ---")
            print(f"BARE: {prompt_bare(q)}")
            print(f"ORACLE: {prompt_oracle(q, ft)}")
            qemb = embed_text(local_model, q)
            retrieved = [r["text"] for r in kg.search(qemb, k=3)]
            print(f"RETRIEVED: {prompt_retrieved(q, retrieved)}")
            print(f"  Top-3 facts: {retrieved}\n", flush=True)
        return

    t_start = time.time()

    # ---- Phase 1: Rare questions — all conditions ----
    print(f"\nPhase 1: Evaluating {len(rare)} rare questions...", flush=True)
    per_rare: list[dict] = []

    for i, entity in enumerate(rare):
        q = entity["question"]
        ft = entity["fact_text"]
        ans_text = entity["obj"]  # primary answer for perplexity
        answers = entity["answer"]

        # Bare
        p_bare = prompt_bare(q)
        ppl_bare = compute_answer_perplexity(model, tokenizer, p_bare, ans_text, device)
        gen_bare = generate_answer(model, tokenizer, p_bare, device)
        gen_bare_correct = check_answer(gen_bare, answers)

        # Oracle
        ppl_oracle = None
        gen_oracle = None
        gen_oracle_correct = None
        if not args.skip_oracle:
            p_oracle = prompt_oracle(q, ft)
            ppl_oracle = compute_answer_perplexity(
                model, tokenizer, p_oracle, ans_text, device
            )
            gen_oracle = generate_answer(model, tokenizer, p_oracle, device)
            gen_oracle_correct = check_answer(gen_oracle, answers)

        # System (KG retrieval)
        qemb = embed_text(local_model, q)
        retrieved = [r["text"] for r in kg.search(qemb, k=3)]
        p_system = prompt_retrieved(q, retrieved)
        ppl_system = compute_answer_perplexity(
            model, tokenizer, p_system, ans_text, device
        )
        gen_system = generate_answer(model, tokenizer, p_system, device)
        gen_system_correct = check_answer(gen_system, answers)

        per_rare.append(
            {
                "id": entity["id"],
                "subject": entity["subject"],
                "question": q,
                "answer_primary": ans_text,
                "ppl_bare": round(ppl_bare, 2),
                "ppl_oracle": round(ppl_oracle, 2) if ppl_oracle is not None else None,
                "ppl_system": round(ppl_system, 2),
                "gen_bare": gen_bare,
                "gen_bare_correct": gen_bare_correct,
                "gen_oracle": gen_oracle,
                "gen_oracle_correct": gen_oracle_correct,
                "gen_system": gen_system,
                "gen_system_correct": gen_system_correct,
                "retrieved_facts": retrieved,
            }
        )

        if (i + 1) % 10 == 0:
            acc_bare = sum(r["gen_bare_correct"] for r in per_rare) / (i + 1)
            acc_sys = sum(r["gen_system_correct"] for r in per_rare) / (i + 1)
            ppls_b = [r["ppl_bare"] for r in per_rare if r["ppl_bare"] < 1e6]
            ppls_s = [r["ppl_system"] for r in per_rare if r["ppl_system"] < 1e6]
            med_b = float(np.median(ppls_b)) if ppls_b else float("inf")
            med_s = float(np.median(ppls_s)) if ppls_s else float("inf")
            print(
                f"  [{i + 1:3d}/{len(rare)}] "
                f"gen_acc: bare={acc_bare:.2%} sys={acc_sys:.2%}  "
                f"ppl_med: bare={med_b:.0f} sys={med_s:.0f}",
                flush=True,
            )

    # ---- Phase 2: Popular questions (noise test) ----
    print(f"\nPhase 2: Noise test on {len(popular)} popular questions...", flush=True)
    per_popular: list[dict] = []

    for i, entity in enumerate(popular):
        q = entity["question"]
        ans_text = entity["obj"]
        answers = entity["answer"]

        # Bare
        p_bare = prompt_bare(q)
        ppl_bare = compute_answer_perplexity(model, tokenizer, p_bare, ans_text, device)
        gen_bare = generate_answer(model, tokenizer, p_bare, device)
        gen_bare_correct = check_answer(gen_bare, answers)

        # System
        qemb = embed_text(local_model, q)
        retrieved = [r["text"] for r in kg.search(qemb, k=3)]
        p_system = prompt_retrieved(q, retrieved)
        ppl_system = compute_answer_perplexity(
            model, tokenizer, p_system, ans_text, device
        )
        gen_system = generate_answer(model, tokenizer, p_system, device)
        gen_system_correct = check_answer(gen_system, answers)

        per_popular.append(
            {
                "id": entity["id"],
                "subject": entity["subject"],
                "question": q,
                "ppl_bare": round(ppl_bare, 2),
                "ppl_system": round(ppl_system, 2),
                "gen_bare": gen_bare,
                "gen_bare_correct": gen_bare_correct,
                "gen_system": gen_system,
                "gen_system_correct": gen_system_correct,
                "retrieved_facts": retrieved,
            }
        )

        if (i + 1) % 20 == 0:
            acc_b = sum(r["gen_bare_correct"] for r in per_popular) / (i + 1)
            acc_s = sum(r["gen_system_correct"] for r in per_popular) / (i + 1)
            print(
                f"  [{i + 1:3d}/{len(popular)}] bare={acc_b:.2%} sys={acc_s:.2%}",
                flush=True,
            )

    total_time = time.time() - t_start

    # ---- Compute metrics ----
    print("\nComputing metrics...", flush=True)

    # Filter out infinite perplexities for aggregation
    def finite(vals):
        return [v for v in vals if v < 1e6]

    rare_ppls_bare = finite([r["ppl_bare"] for r in per_rare])
    rare_ppls_system = finite([r["ppl_system"] for r in per_rare])
    rare_ppls_oracle = finite(
        [r["ppl_oracle"] for r in per_rare if r["ppl_oracle"] is not None]
    )

    pop_ppls_bare = finite([r["ppl_bare"] for r in per_popular])
    pop_ppls_system = finite([r["ppl_system"] for r in per_popular])

    rare_gen_bare_acc = sum(r["gen_bare_correct"] for r in per_rare) / len(rare)
    rare_gen_system_acc = sum(r["gen_system_correct"] for r in per_rare) / len(rare)
    rare_gen_oracle_acc = (
        sum(
            r["gen_oracle_correct"]
            for r in per_rare
            if r["gen_oracle_correct"] is not None
        )
        / len(rare)
        if not args.skip_oracle
        else None
    )

    pop_gen_bare_acc = sum(r["gen_bare_correct"] for r in per_popular) / len(popular)
    pop_gen_system_acc = sum(r["gen_system_correct"] for r in per_popular) / len(
        popular
    )

    bare_med = float(np.median(rare_ppls_bare)) if rare_ppls_bare else float("inf")
    sys_med = float(np.median(rare_ppls_system)) if rare_ppls_system else float("inf")
    ppl_reduction = (
        ((bare_med - sys_med) / bare_med * 100)
        if bare_med > 0 and bare_med < 1e6
        else 0
    )

    metrics = {
        "rare_ppl_bare_median": round(bare_med, 2),
        "rare_ppl_bare_mean": round(float(np.mean(rare_ppls_bare)), 2)
        if rare_ppls_bare
        else None,
        "rare_ppl_oracle_median": round(float(np.median(rare_ppls_oracle)), 2)
        if rare_ppls_oracle
        else None,
        "rare_ppl_oracle_mean": round(float(np.mean(rare_ppls_oracle)), 2)
        if rare_ppls_oracle
        else None,
        "rare_ppl_system_median": round(sys_med, 2),
        "rare_ppl_system_mean": round(float(np.mean(rare_ppls_system)), 2)
        if rare_ppls_system
        else None,
        "ppl_reduction_pct": round(ppl_reduction, 2),
        "rare_gen_bare_accuracy": round(rare_gen_bare_acc, 4),
        "rare_gen_oracle_accuracy": round(rare_gen_oracle_acc, 4)
        if rare_gen_oracle_acc is not None
        else None,
        "rare_gen_system_accuracy": round(rare_gen_system_acc, 4),
        "gen_accuracy_lift": round(rare_gen_system_acc - rare_gen_bare_acc, 4),
        "popular_gen_bare_accuracy": round(pop_gen_bare_acc, 4),
        "popular_gen_system_accuracy": round(pop_gen_system_acc, 4),
        "noise_penalty": round(pop_gen_system_acc - pop_gen_bare_acc, 4),
        "popular_ppl_bare_median": round(float(np.median(pop_ppls_bare)), 2)
        if pop_ppls_bare
        else None,
        "popular_ppl_system_median": round(float(np.median(pop_ppls_system)), 2)
        if pop_ppls_system
        else None,
    }

    results = {
        "benchmark": "B4_llm_augmented_reasoning",
        "model_id": args.model_id,
        "method": "local_model_perplexity_and_generation",
        "num_rare_questions": len(rare),
        "num_popular_questions": len(popular),
        "metrics": metrics,
        "per_question_rare": per_rare,
        "per_question_popular": per_popular,
        "timing": {
            "total_seconds": round(total_time, 2),
            "kg_build_seconds": round(kg_time, 2),
        },
    }

    # ---- Write outputs ----
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nJSON: {output_json}", flush=True)

    write_markdown_report(results, output_md)
    print(f"Report: {output_md}", flush=True)

    # ---- Summary ----
    print("\n" + "=" * 60, flush=True)
    print("B4 SUMMARY", flush=True)
    print("=" * 60, flush=True)
    print(
        f"  Rare PPL (median): bare={bare_med:.0f}  system={sys_med:.0f}  reduction={ppl_reduction:.1f}%",
        flush=True,
    )
    print(
        f"  Rare gen accuracy: bare={rare_gen_bare_acc:.2%}  system={rare_gen_system_acc:.2%}  lift={rare_gen_system_acc - rare_gen_bare_acc:+.2%}",
        flush=True,
    )
    if rare_gen_oracle_acc is not None:
        print(f"  Rare gen oracle:   {rare_gen_oracle_acc:.2%}", flush=True)
    print(
        f"  Popular gen:       bare={pop_gen_bare_acc:.2%}  system={pop_gen_system_acc:.2%}  noise={pop_gen_system_acc - pop_gen_bare_acc:+.2%}",
        flush=True,
    )
    print(f"  Time: {total_time:.1f}s", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
