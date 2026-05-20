"""B2 — One-shot memorization and retrieval benchmark.

After one-shot exposure to a novel fact, can the system store it in the
knowledge graph and retrieve the correct fact when queried?

Protocol:
  1. Load LocalModel (for hidden-state embeddings).
  2. Create KnowledgeGraph with model's hidden_size.
  3. Select N rare entities from PopQA rare quintile.
  4. One-shot exposure: embed each fact_text, store in KG.
  5. Retrieval: embed each question, search KG for top-k matches.
  6. Compute Hit@1, Hit@3, MRR, retrieval latency.
  7. Compare against random and BM25 (token-overlap) baselines.

Usage:
    python scripts/run_b2_memorization_retrieval.py [--num-facts N]
                                                     [--model-id MODEL]
                                                     [--output PATH]
                                                     [--json-output PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# HF token warning.
if not os.environ.get("HF_TOKEN"):
    print(
        "Warning: HF_TOKEN not set. Some models may not be accessible.",
        file=sys.stderr,
    )

# Ensure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from src.config import ModelConfig
from src.knowledge_graph import KnowledgeGraph
from src.models import LocalModel

POPQA_PATH = PROJECT_ROOT / "data" / "popqa" / "rare_quintile.json"


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------


def _load_rare_entities(num_facts: int) -> list[dict]:
    """Load rare entities from PopQA rare quintile."""
    if not POPQA_PATH.exists():
        print(f"ERROR: {POPQA_PATH} not found.", file=sys.stderr)
        sys.exit(1)

    with open(POPQA_PATH) as f:
        data = json.load(f)

    if num_facts > len(data):
        print(
            f"Warning: requested {num_facts} facts but only {len(data)} available. "
            f"Using all {len(data)}.",
            file=sys.stderr,
        )
        return data

    return data[:num_facts]


# ------------------------------------------------------------------
# BM25-like baseline (Jaccard token overlap)
# ------------------------------------------------------------------


def _tokenize_simple(text: str) -> set[str]:
    """Lowercase whitespace tokenization for Jaccard overlap."""
    return set(text.lower().split())


def _jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    """Jaccard similarity between two token sets."""
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


def _compute_bm25_baseline(entities: list[dict]) -> dict:
    """Compute BM25-like baseline using Jaccard token overlap.

    For each question, rank all fact_texts by token overlap and compute
    Hit@1, Hit@3, and MRR.
    """
    fact_texts = [e["fact_text"] for e in entities]
    fact_token_sets = [_tokenize_simple(ft) for ft in fact_texts]

    n = len(entities)
    hits_at_1 = 0
    hits_at_3 = 0
    mrr_sum = 0.0

    for i, entity in enumerate(entities):
        query_tokens = _tokenize_simple(entity["question"])

        # Compute similarity to every stored fact
        similarities = []
        for j, fact_tokens in enumerate(fact_token_sets):
            sim = _jaccard_similarity(query_tokens, fact_tokens)
            similarities.append((sim, j))

        # Sort descending by similarity, break ties by index (stable)
        similarities.sort(key=lambda x: (-x[0], x[1]))

        # Find rank of the correct fact (0-based index i)
        rank = None
        for r, (_, j) in enumerate(similarities):
            if j == i:
                rank = r + 1  # 1-based rank
                break

        if rank is not None:
            mrr_sum += 1.0 / rank
            if rank == 1:
                hits_at_1 += 1
            if rank <= 3:
                hits_at_3 += 1

    return {
        "bm25_hit_at_1": round(hits_at_1 / n, 4),
        "bm25_hit_at_3": round(hits_at_3 / n, 4),
        "bm25_mrr": round(mrr_sum / n, 4),
    }


def _compute_random_baseline(n: int) -> dict:
    """Compute expected random baseline metrics analytically."""
    hit_at_1 = 1.0 / n
    hit_at_3 = min(3.0 / n, 1.0)
    mrr = sum(1.0 / k for k in range(1, n + 1)) / n
    return {
        "random_hit_at_1": round(hit_at_1, 4),
        "random_hit_at_3": round(hit_at_3, 4),
        "random_mrr": round(mrr, 4),
    }


# ------------------------------------------------------------------
# Embedding helper
# ------------------------------------------------------------------


def _embed_text(local_model: LocalModel, text: str) -> np.ndarray:
    """Compute L2-normalized last-layer hidden state at last token position.

    Returns a numpy float32 array of shape (hidden_size,).
    """
    encoding = local_model.tokenizer(text, return_tensors="pt")
    seq_len = encoding["input_ids"].shape[1]
    last_pos = seq_len - 1

    hidden = local_model.get_hidden_state(text, last_pos)
    vec = hidden.cpu().numpy().astype(np.float32)

    # L2 normalize
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm

    return vec


# ------------------------------------------------------------------
# Main evaluation
# ------------------------------------------------------------------


def run_evaluation(args: argparse.Namespace) -> dict:
    """Run the B2 memorization and retrieval benchmark."""
    t_total_start = time.time()

    # Load data
    print(f"Loading {args.num_facts} rare entities from PopQA...")
    entities = _load_rare_entities(args.num_facts)
    n = len(entities)
    print(f"Loaded {n} entities.")

    # Initialize model
    print(f"Initializing LocalModel with {args.model_id}...")
    config = ModelConfig(model_id=args.model_id)
    local_model = LocalModel(config)
    hidden_size = local_model.model.config.hidden_size
    print(f"Hidden size: {hidden_size}, device: {config.device}")

    # Create KG
    kg = KnowledgeGraph(embedding_dim=hidden_size)

    # ------------------------------------------------------------------
    # Phase 1: One-shot exposure — embed and store each fact
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("PHASE 1: One-shot exposure (store facts in KG)")
    print(f"{'=' * 60}")

    entry_ids = []  # maps entity index -> KG entry ID

    with torch.no_grad():
        for i, entity in enumerate(entities):
            fact_text = entity["fact_text"]
            embedding = _embed_text(local_model, fact_text)

            entry_id = kg.add_entry(
                text=fact_text,
                embedding=embedding,
                metadata={
                    "entity_id": entity["id"],
                    "subject": entity["subject"],
                },
            )
            entry_ids.append(entry_id)

            if (i + 1) % 20 == 0 or i == 0 or (i + 1) == n:
                print(f"  Stored {i + 1}/{n} facts")

    print(f"KG now contains {len(kg)} entries.")

    # ------------------------------------------------------------------
    # Phase 2: Retrieval — query with each question
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("PHASE 2: Retrieval (query KG with questions)")
    print(f"{'=' * 60}")

    k = 3
    hits_at_1 = 0
    hits_at_3 = 0
    mrr_sum = 0.0
    per_entity_results = []
    retrieval_latencies = []

    with torch.no_grad():
        for i, entity in enumerate(entities):
            question = entity["question"]
            correct_fact = entity["fact_text"]

            # Embed question
            query_vec = _embed_text(local_model, question)

            # Search KG (timed)
            t_query_start = time.time()
            results = kg.search(query_vec, k=k)
            t_query_end = time.time()
            latency_ms = (t_query_end - t_query_start) * 1000.0
            retrieval_latencies.append(latency_ms)

            # Check results
            retrieved_texts = [r["text"] for r in results]

            rank = None
            for r_idx, rt in enumerate(retrieved_texts):
                if rt == correct_fact:
                    rank = r_idx + 1  # 1-based
                    break

            is_hit_1 = rank == 1
            is_hit_3 = rank is not None and rank <= 3
            reciprocal_rank = 1.0 / rank if rank is not None else 0.0

            if is_hit_1:
                hits_at_1 += 1
            if is_hit_3:
                hits_at_3 += 1
            mrr_sum += reciprocal_rank

            per_entity_results.append(
                {
                    "entity_id": entity["id"],
                    "subject": entity["subject"],
                    "question": question,
                    "correct_fact": correct_fact[:100],
                    "rank": rank,
                    "hit_at_1": is_hit_1,
                    "hit_at_3": is_hit_3,
                    "reciprocal_rank": round(reciprocal_rank, 4),
                    "retrieval_latency_ms": round(latency_ms, 3),
                    "top_3_retrieved": [
                        {"text": r["text"][:100], "distance": round(r["distance"], 6)}
                        for r in results
                    ],
                }
            )

            if (i + 1) % 20 == 0 or i == 0 or (i + 1) == n:
                print(
                    f"  Queried {i + 1}/{n} — "
                    f"running Hit@1={hits_at_1 / (i + 1):.2%}, "
                    f"MRR={mrr_sum / (i + 1):.4f}"
                )

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    hit_at_1_rate = hits_at_1 / n
    hit_at_3_rate = hits_at_3 / n
    mrr = mrr_sum / n
    avg_latency = float(np.mean(retrieval_latencies))

    print(f"\n{'=' * 60}")
    print("RESULTS")
    print(f"{'=' * 60}")
    print(f"  Hit@1:  {hit_at_1_rate:.4f} ({hits_at_1}/{n})")
    print(f"  Hit@3:  {hit_at_3_rate:.4f} ({hits_at_3}/{n})")
    print(f"  MRR:    {mrr:.4f}")
    print(f"  Avg retrieval latency: {avg_latency:.3f} ms")

    # Baselines
    print("\nComputing baselines...")
    random_baseline = _compute_random_baseline(n)
    bm25_baseline = _compute_bm25_baseline(entities)
    baselines = {**random_baseline, **bm25_baseline}

    print(
        f"  Random  — Hit@1={baselines['random_hit_at_1']:.4f}, "
        f"Hit@3={baselines['random_hit_at_3']:.4f}, "
        f"MRR={baselines['random_mrr']:.4f}"
    )
    print(
        f"  BM25    — Hit@1={baselines['bm25_hit_at_1']:.4f}, "
        f"Hit@3={baselines['bm25_hit_at_3']:.4f}, "
        f"MRR={baselines['bm25_mrr']:.4f}"
    )

    t_total = time.time() - t_total_start
    print(f"\nTotal time: {t_total:.1f}s")

    return {
        "benchmark": "B2_memorization_retrieval",
        "model_id": args.model_id,
        "num_facts_stored": n,
        "metrics": {
            "hit_at_1": round(hit_at_1_rate, 4),
            "hit_at_3": round(hit_at_3_rate, 4),
            "mrr": round(mrr, 4),
            "avg_retrieval_latency_ms": round(avg_latency, 3),
        },
        "baselines": baselines,
        "per_entity": per_entity_results,
        "timing": {"total_seconds": round(t_total, 2)},
    }


# ------------------------------------------------------------------
# Markdown report
# ------------------------------------------------------------------


def _write_markdown_report(data: dict, output_path: Path) -> None:
    """Write a Markdown report from B2 benchmark results."""
    m = data["metrics"]
    b = data["baselines"]
    n = data["num_facts_stored"]

    lines = [
        "# B2 — One-Shot Memorization and Retrieval",
        "",
        f"**Model:** {data['model_id']}",
        f"**Facts stored:** {n}",
        f"**Total time:** {data['timing']['total_seconds']:.1f}s",
        "",
        "## Metrics",
        "",
        "| Metric | Embedding | BM25 (Jaccard) | Random |",
        "|--------|-----------|----------------|--------|",
        f"| Hit@1 | **{m['hit_at_1']:.4f}** | {b['bm25_hit_at_1']:.4f} | {b['random_hit_at_1']:.4f} |",
        f"| Hit@3 | **{m['hit_at_3']:.4f}** | {b['bm25_hit_at_3']:.4f} | {b['random_hit_at_3']:.4f} |",
        f"| MRR   | **{m['mrr']:.4f}** | {b['bm25_mrr']:.4f} | {b['random_mrr']:.4f} |",
        "",
        f"**Avg retrieval latency:** {m['avg_retrieval_latency_ms']:.3f} ms",
        "",
        "## Interpretation",
        "",
        "- **Hit@1**: fraction of queries where the correct fact is the top result.",
        "- **Hit@3**: fraction of queries where the correct fact appears in the top 3.",
        "- **MRR**: Mean Reciprocal Rank — average of 1/rank for the correct fact.",
        "- **BM25 baseline**: Jaccard token overlap between question and stored fact texts.",
        f"- **Random baseline**: expected values for uniform random retrieval over {n} facts.",
        "",
        "## Per-Entity Breakdown",
        "",
        "| # | Subject | Rank | Hit@1 | RR | Latency (ms) |",
        "|---|---------|------|-------|----|--------------|",
    ]

    for i, r in enumerate(data["per_entity"]):
        rank_str = str(r["rank"]) if r["rank"] is not None else "miss"
        hit_str = "Y" if r["hit_at_1"] else "N"
        lines.append(
            f"| {i + 1} | {r['subject'][:40]} | {rank_str} | "
            f"{hit_str} | {r['reciprocal_rank']:.4f} | "
            f"{r['retrieval_latency_ms']:.3f} |"
        )

    # Summary statistics
    ranks = [r["rank"] for r in data["per_entity"] if r["rank"] is not None]
    misses = sum(1 for r in data["per_entity"] if r["rank"] is None)

    lines.extend(
        [
            "",
            "## Summary Statistics",
            "",
            f"- Entities with correct fact in top-3: {len(ranks)} / {n}",
            f"- Entities with no match in top-3: {misses} / {n}",
        ]
    )

    if ranks:
        lines.append(f"- Median rank (when found): {float(np.median(ranks)):.1f}")
        lines.append(f"- Mean rank (when found): {float(np.mean(ranks)):.2f}")

    lines.extend(
        [
            "",
            "---",
            "",
            "*B2 tests pure one-shot memorization via hidden-state embeddings. "
            "No LoRA training is involved — facts are stored and retrieved purely "
            "through embedding similarity in the FAISS index.*",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    print(f"Markdown report written to {output_path}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="B2: One-shot memorization and retrieval benchmark."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="EleutherAI/pythia-1.4b",
        help="HuggingFace model identifier (default: EleutherAI/pythia-1.4b).",
    )
    parser.add_argument(
        "--num-facts",
        type=int,
        default=100,
        help="Number of rare entities to use (default: 100).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "results" / "b2_memorization_retrieval.md"),
        help="Path for Markdown output.",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=str(PROJECT_ROOT / "results" / "b2_memorization_retrieval.json"),
        help="Path for JSON output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    md_path = Path(args.output)
    json_path = Path(args.json_output)

    data = run_evaluation(args)

    # Write JSON
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"\nJSON results written to {json_path}")

    # Write Markdown
    _write_markdown_report(data, md_path)


if __name__ == "__main__":
    main()
