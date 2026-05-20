"""B3 Negative Control Benchmark: false positive rate, drift, retrieval specificity, forgetting.

After learning novel (rare) facts, does the surprise predictor incorrectly fire
on well-known (popular) facts?  This benchmark measures four failure modes:

  Test 1 -- False positive rate on popular entities (surprise detection)
  Test 2 -- AUC-ROC drift after training on rare facts
  Test 3 -- Retrieval specificity (popular queries should not match rare KG entries)
  Test 4 -- Catastrophic forgetting (earlier stored facts still retrievable after batches)

Usage:
    python scripts/run_b3_negative_control.py [--model-id ID] [--num-drift-facts N]
                                               [--drift-steps S] [--output DIR]
                                               [--json-output PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Ensure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

if not os.environ.get("HF_TOKEN"):
    print(
        "Warning: HF_TOKEN not set. Some models may not be accessible.",
        file=sys.stderr,
    )

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.config import ModelConfig
from src.joker import JokerMechanism
from src.knowledge_graph import KnowledgeGraph
from src.models import GlobalModel, LocalModel, SurpriseComputer

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------
POPULAR_PATH = PROJECT_ROOT / "data" / "popqa" / "popular_100.json"
RARE_PATH = PROJECT_ROOT / "data" / "popqa" / "rare_100.json"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Test 1: False positive rate (surprise detection on popular entities)
# ---------------------------------------------------------------------------


def run_test1_false_positive(
    sc: SurpriseComputer,
    popular: list[dict],
    spread_threshold: float,
) -> dict:
    """Compute surprise on popular-entity fact_text. False positive = spread > threshold."""
    print("\n" + "=" * 60)
    print("TEST 1: False Positive Rate (Surprise Detection)")
    print("=" * 60)

    false_positives = 0
    spreads: list[float] = []

    for i, entry in enumerate(popular):
        text = entry["fact_text"]
        result = sc.compute_surprise(text)
        spread = result["surprise_spread"]
        spreads.append(spread)

        if spread > spread_threshold:
            false_positives += 1

        if (i + 1) % 20 == 0 or i == 0:
            print(
                f"  [{i + 1}/{len(popular)}] spread={spread:.4f} "
                f"(threshold={spread_threshold})"
            )

    total = len(popular)
    fpr = false_positives / total if total > 0 else 0.0

    print(f"\n  False positives: {false_positives}/{total} = {fpr:.2%}")
    print(
        f"  Mean spread: {np.mean(spreads):.4f}, "
        f"Median: {np.median(spreads):.4f}, "
        f"Max: {np.max(spreads):.4f}"
    )

    return {
        "false_positive_rate": round(fpr, 4),
        "total_popular": total,
        "false_positives": false_positives,
        "surprise_threshold_used": spread_threshold,
        "spread_stats": {
            "mean": round(float(np.mean(spreads)), 4),
            "median": round(float(np.median(spreads)), 4),
            "max": round(float(np.max(spreads)), 4),
            "min": round(float(np.min(spreads)), 4),
            "std": round(float(np.std(spreads)), 4),
        },
    }


# ---------------------------------------------------------------------------
# Helpers: AUC computation for Test 2
# ---------------------------------------------------------------------------


def _compute_spreads(
    sc: SurpriseComputer,
    entries: list[dict],
    label: str,
) -> list[float]:
    """Compute surprise_spread for each entry in the list."""
    spreads: list[float] = []
    for i, entry in enumerate(entries):
        result = sc.compute_surprise(entry["fact_text"])
        spreads.append(result["surprise_spread"])
        if (i + 1) % 25 == 0:
            print(f"    [{label}] {i + 1}/{len(entries)} computed")
    return spreads


def _compute_auc(
    popular_spreads: list[float],
    rare_spreads: list[float],
) -> float:
    """AUC-ROC treating rare=1 (should be high surprise) and popular=0."""
    labels = [0] * len(popular_spreads) + [1] * len(rare_spreads)
    scores = popular_spreads + rare_spreads
    try:
        return roc_auc_score(labels, scores)
    except ValueError:
        # All labels identical or scores identical -- degenerate case
        return 0.5


# ---------------------------------------------------------------------------
# Test 2: Drift test (AUC before/after training on rare facts)
# ---------------------------------------------------------------------------


def run_test2_drift(
    config: ModelConfig,
    global_model: GlobalModel,
    local_model: LocalModel,
    kg: KnowledgeGraph,
    joker: JokerMechanism,
    popular: list[dict],
    rare: list[dict],
    num_drift_facts: int,
    drift_steps: int,
) -> dict:
    """Measure AUC-ROC drift after training joker on rare facts.

    1. Compute baseline AUC on popular vs rare using SurpriseComputer.
    2. Train joker on num_drift_facts rare facts.
    3. Re-compute AUC. Report delta.
    """
    print("\n" + "=" * 60)
    print("TEST 2: Drift Test (AUC before/after training)")
    print("=" * 60)

    sc = SurpriseComputer(global_model, local_model, config)

    # --- Baseline AUC ---
    print("  Computing baseline spreads (popular)...")
    pop_spreads_before = _compute_spreads(sc, popular, "popular")
    print("  Computing baseline spreads (rare)...")
    rare_spreads_before = _compute_spreads(sc, rare, "rare")
    auc_before = _compute_auc(pop_spreads_before, rare_spreads_before)
    print(f"  Baseline AUC: {auc_before:.4f}")

    # --- Train joker on rare facts ---
    train_rare = rare[:num_drift_facts]
    print(
        f"\n  Training joker on {len(train_rare)} rare facts "
        f"({drift_steps} steps/sentence)..."
    )
    t_train_start = time.time()

    for i, entry in enumerate(train_rare):
        fact_text = entry["fact_text"]
        # Use fact_text as its own context sentence for joker training
        context = [entry["question"], fact_text]
        joker.train_joker_positive(context, steps_per_sentence=drift_steps)

        # Also store in KG for Test 3
        embedding = joker._compute_fact_embedding(fact_text)
        kg.add_entry(
            fact_text,
            embedding,
            metadata={"source": "drift_test", "rare_id": entry["id"]},
        )

        if (i + 1) % 5 == 0 or i == 0:
            print(f"    Trained {i + 1}/{len(train_rare)}")

    train_time = time.time() - t_train_start
    print(f"  Training took {train_time:.1f}s")

    # --- Post-training AUC ---
    print("  Computing post-training spreads (popular)...")
    pop_spreads_after = _compute_spreads(sc, popular, "popular")
    print("  Computing post-training spreads (rare)...")
    rare_spreads_after = _compute_spreads(sc, rare, "rare")
    auc_after = _compute_auc(pop_spreads_after, rare_spreads_after)
    auc_delta = auc_after - auc_before

    print(f"  Post-training AUC: {auc_after:.4f}")
    print(
        f"  AUC delta: {auc_delta:+.4f} "
        f"({'degradation' if auc_delta < 0 else 'improvement/stable'})"
    )

    return {
        "auc_before": round(auc_before, 4),
        "auc_after": round(auc_after, 4),
        "auc_delta": round(auc_delta, 4),
        "num_facts_trained": len(train_rare),
        "drift_steps_per_sentence": drift_steps,
        "training_time_s": round(train_time, 1),
        "spread_stats_before": {
            "popular_mean": round(float(np.mean(pop_spreads_before)), 4),
            "rare_mean": round(float(np.mean(rare_spreads_before)), 4),
        },
        "spread_stats_after": {
            "popular_mean": round(float(np.mean(pop_spreads_after)), 4),
            "rare_mean": round(float(np.mean(rare_spreads_after)), 4),
        },
    }


# ---------------------------------------------------------------------------
# Test 3: Retrieval specificity (popular queries should not match rare KG)
# ---------------------------------------------------------------------------


def run_test3_retrieval_specificity(
    local_model: LocalModel,
    kg: KnowledgeGraph,
    popular: list[dict],
    distance_threshold: float,
) -> dict:
    """Query KG with popular-entity questions. Should NOT return close matches."""
    print("\n" + "=" * 60)
    print("TEST 3: Retrieval Specificity")
    print("=" * 60)

    if len(kg) == 0:
        print(
            "  WARNING: KG is empty (Test 2 may have been skipped). "
            "Returning trivial result."
        )
        return {
            "false_retrieval_rate": 0.0,
            "distance_threshold": distance_threshold,
            "total_popular_queries": len(popular),
            "false_retrievals": 0,
            "note": "KG was empty; no retrieval possible.",
        }

    false_retrievals = 0
    min_distances: list[float] = []

    for i, entry in enumerate(popular):
        text = entry["question"]
        # Compute embedding of the question using last-token hidden state
        encoding = local_model.tokenizer(text, return_tensors="pt").to(
            local_model.config.device
        )
        seq_len = encoding["input_ids"].shape[1]
        hidden = local_model.get_hidden_state(text, seq_len - 1)
        query_vec = hidden.cpu().numpy().astype(np.float32)

        results = kg.search(query_vec, k=3)
        if results:
            closest_dist = results[0]["distance"]
            min_distances.append(closest_dist)
            if closest_dist < distance_threshold:
                false_retrievals += 1
        else:
            min_distances.append(float("inf"))

        if (i + 1) % 20 == 0 or i == 0:
            d = min_distances[-1]
            print(
                f"  [{i + 1}/{len(popular)}] min_distance={d:.4f} "
                f"(threshold={distance_threshold})"
            )

    total = len(popular)
    frr = false_retrievals / total if total > 0 else 0.0

    finite_dists = [d for d in min_distances if d != float("inf")]

    print(f"\n  False retrievals: {false_retrievals}/{total} = {frr:.2%}")
    if finite_dists:
        print(
            f"  Distance stats: mean={np.mean(finite_dists):.4f}, "
            f"median={np.median(finite_dists):.4f}, "
            f"min={np.min(finite_dists):.4f}"
        )

    result: dict = {
        "false_retrieval_rate": round(frr, 4),
        "distance_threshold": distance_threshold,
        "total_popular_queries": total,
        "false_retrievals": false_retrievals,
    }
    if finite_dists:
        result["distance_stats"] = {
            "mean": round(float(np.mean(finite_dists)), 4),
            "median": round(float(np.median(finite_dists)), 4),
            "min": round(float(np.min(finite_dists)), 4),
            "max": round(float(np.max(finite_dists)), 4),
        }
    return result


# ---------------------------------------------------------------------------
# Test 4: Catastrophic forgetting (batched storage, retrieval accuracy)
# ---------------------------------------------------------------------------


def run_test4_catastrophic_forgetting(
    local_model: LocalModel,
    rare: list[dict],
    batch_sizes: list[int],
) -> dict:
    """Store rare facts in cumulative batches, test retrieval of all stored facts.

    Uses a fresh KG. After each batch, re-embeds all stored facts using the
    current model state and checks Hit@1 retrieval.
    """
    print("\n" + "=" * 60)
    print("TEST 4: Catastrophic Forgetting (Batched KG Storage)")
    print("=" * 60)

    hidden_size = local_model.model.config.hidden_size
    kg = KnowledgeGraph(embedding_dim=hidden_size)

    total_needed = sum(batch_sizes)
    if total_needed > len(rare):
        print(
            f"  WARNING: Need {total_needed} rare facts but only have {len(rare)}. "
            f"Clamping batches."
        )
        # Adjust batch sizes to fit
        available = len(rare)
        adjusted = []
        for bs in batch_sizes:
            take = min(bs, available)
            if take <= 0:
                break
            adjusted.append(take)
            available -= take
        batch_sizes = adjusted

    stored_facts: list[dict] = []  # (fact_text, entry_id) pairs
    stored_embeddings: list[np.ndarray] = []
    cursor = 0
    batch_results: list[dict] = []

    for batch_idx, bs in enumerate(batch_sizes):
        batch_entries = rare[cursor : cursor + bs]
        cursor += bs

        print(
            f"\n  Batch {batch_idx + 1}: adding {len(batch_entries)} facts "
            f"(total will be {len(stored_facts) + len(batch_entries)})"
        )

        # Store new batch in KG
        for entry in batch_entries:
            fact_text = entry["fact_text"]
            # Compute embedding with current model state
            encoding = local_model.tokenizer(fact_text, return_tensors="pt").to(
                local_model.config.device
            )
            seq_len = encoding["input_ids"].shape[1]
            with torch.no_grad():
                hidden = local_model.get_hidden_state(fact_text, seq_len - 1)
            emb = hidden.cpu().numpy().astype(np.float32)

            entry_id = kg.add_entry(fact_text, emb, metadata={"rare_id": entry["id"]})
            stored_facts.append({"fact_text": fact_text, "entry_id": entry_id})
            stored_embeddings.append(emb)

        # Test retrieval of ALL stored facts
        # Re-embed each stored fact with current model state and check Hit@1
        hits = 0
        for sf_idx, sf in enumerate(stored_facts):
            fact_text = sf["fact_text"]
            # Re-compute embedding (may differ from storage embedding if model drifted)
            encoding = local_model.tokenizer(fact_text, return_tensors="pt").to(
                local_model.config.device
            )
            seq_len = encoding["input_ids"].shape[1]
            with torch.no_grad():
                hidden = local_model.get_hidden_state(fact_text, seq_len - 1)
            query_vec = hidden.cpu().numpy().astype(np.float32)

            results = kg.search(query_vec, k=1)
            if results and results[0]["text"] == fact_text:
                hits += 1

        total_stored = len(stored_facts)
        accuracy = hits / total_stored if total_stored > 0 else 0.0

        print(f"  Retrieval accuracy: {hits}/{total_stored} = {accuracy:.2%}")

        batch_results.append(
            {
                "batch_size": len(batch_entries),
                "total_stored": total_stored,
                "retrieval_accuracy": round(accuracy, 4),
                "hits": hits,
            }
        )

    return {"batches": batch_results}


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def _write_markdown_report(data: dict, path: Path) -> None:
    """Write B3 results as Markdown."""
    lines = [
        "# B3 Negative Control Benchmark Results",
        "",
        f"**Model:** {data['model_id']}",
        f"**Total runtime:** {data['timing']['total_seconds']:.0f}s",
        "",
    ]

    # Test 1
    t1 = data["test1_false_positive"]
    lines.extend(
        [
            "## Test 1: False Positive Rate (Surprise Detection)",
            "",
            f"Presents popular-entity facts to the surprise detector. "
            f"A false positive occurs when surprise_spread > {t1['surprise_threshold_used']}.",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| False positive rate | {t1['false_positive_rate']:.2%} |",
            f"| False positives | {t1['false_positives']}/{t1['total_popular']} |",
            f"| Spread threshold | {t1['surprise_threshold_used']} |",
        ]
    )
    if "spread_stats" in t1:
        ss = t1["spread_stats"]
        lines.extend(
            [
                f"| Mean spread | {ss['mean']:.4f} |",
                f"| Median spread | {ss['median']:.4f} |",
                f"| Max spread | {ss['max']:.4f} |",
            ]
        )
    lines.append("")

    # Test 2
    t2 = data["test2_drift"]
    direction = "degradation" if t2["auc_delta"] < 0 else "improvement/stable"
    lines.extend(
        [
            "## Test 2: Drift Test (AUC-ROC Before/After Training)",
            "",
            f"Trains joker on {t2['num_facts_trained']} rare facts "
            f"({t2.get('drift_steps_per_sentence', '?')} steps/sentence), "
            f"then re-measures popular-vs-rare AUC.",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| AUC before | {t2['auc_before']:.4f} |",
            f"| AUC after | {t2['auc_after']:.4f} |",
            f"| AUC delta | {t2['auc_delta']:+.4f} ({direction}) |",
            f"| Facts trained | {t2['num_facts_trained']} |",
            f"| Training time | {t2.get('training_time_s', '?')}s |",
            "",
        ]
    )

    # Test 3
    t3 = data["test3_retrieval_specificity"]
    lines.extend(
        [
            "## Test 3: Retrieval Specificity",
            "",
            f"Queries KG (populated with rare facts) using popular-entity questions. "
            f"A false retrieval occurs when nearest distance < {t3['distance_threshold']}.",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| False retrieval rate | {t3['false_retrieval_rate']:.2%} |",
            f"| False retrievals | {t3['false_retrievals']}/{t3['total_popular_queries']} |",
            f"| Distance threshold | {t3['distance_threshold']} |",
        ]
    )
    if "distance_stats" in t3:
        ds = t3["distance_stats"]
        lines.extend(
            [
                f"| Mean distance | {ds['mean']:.4f} |",
                f"| Median distance | {ds['median']:.4f} |",
                f"| Min distance | {ds['min']:.4f} |",
            ]
        )
    lines.append("")

    # Test 4
    t4 = data["test4_catastrophic_forgetting"]
    lines.extend(
        [
            "## Test 4: Catastrophic Forgetting (Batched KG Storage)",
            "",
            "Stores rare facts in cumulative batches and tests retrieval accuracy.",
            "",
            "| Batch Size | Total Stored | Retrieval Accuracy |",
            "|------------|-------------|-------------------|",
        ]
    )
    for b in t4["batches"]:
        lines.append(
            f"| {b['batch_size']} | {b['total_stored']} | {b['retrieval_accuracy']:.2%} |"
        )
    lines.append("")

    # Baselines
    bl = data.get("baselines", {})
    lines.extend(
        [
            "## Baselines",
            "",
            "| Baseline | Value |",
            "|----------|-------|",
            f"| Always-retrieve FPR | {bl.get('always_retrieve_fpr', 1.0)} |",
            f"| Never-retrieve TPR | {bl.get('never_retrieve_tpr', 0.0)} |",
            "",
            "---",
            "",
            "*B3 measures whether the system incorrectly fires on well-known facts "
            "after learning novel ones. Lower false positive and false retrieval rates "
            "are better. AUC delta near zero indicates no drift.*",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    print(f"Markdown report written to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="B3 Negative Control Benchmark: false positives, drift, "
        "retrieval specificity, catastrophic forgetting."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="EleutherAI/pythia-1.4b",
        help="HuggingFace model identifier (default: EleutherAI/pythia-1.4b).",
    )
    parser.add_argument(
        "--num-drift-facts",
        type=int,
        default=20,
        help="Number of rare facts to train for drift test (default: 20).",
    )
    parser.add_argument(
        "--drift-steps",
        type=int,
        default=10,
        help="Training steps per sentence for drift test (default: 10).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "results"),
        help="Output directory for results (default: results/).",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=None,
        help="Explicit path for JSON output (overrides --output).",
    )
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=1.0,
        help="Distance threshold for false retrieval detection (default: 1.0).",
    )
    parser.add_argument(
        "--max-entities",
        type=int,
        default=100,
        help="Max popular/rare entities to use (default: 100).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    t_start = time.time()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading data...", flush=True)
    popular = _load_json(POPULAR_PATH)[: args.max_entities]
    rare = _load_json(RARE_PATH)[: args.max_entities]
    print(f"  Popular: {len(popular)} entries", flush=True)
    print(f"  Rare: {len(rare)} entries", flush=True)

    # Initialize models
    print(f"\nInitializing models ({args.model_id})...")
    config = ModelConfig(model_id=args.model_id)
    global_model = GlobalModel(config)
    local_model = LocalModel(config)
    hidden_size = local_model.model.config.hidden_size
    sc = SurpriseComputer(global_model, local_model, config)

    # Save LoRA state before any training (for restore if needed)
    lora_baseline = local_model.save_lora_state()

    # ---------------------------------------------------------------
    # Test 1: False Positive Rate (BEFORE any training)
    # ---------------------------------------------------------------
    with torch.no_grad():
        test1_result = run_test1_false_positive(sc, popular, config.spread_threshold)

    # ---------------------------------------------------------------
    # Test 2: Drift (trains the model -- must run after Test 1)
    # ---------------------------------------------------------------
    kg_drift = KnowledgeGraph(embedding_dim=hidden_size)
    joker = JokerMechanism(local_model, kg_drift, config)

    test2_result = run_test2_drift(
        config=config,
        global_model=global_model,
        local_model=local_model,
        kg=kg_drift,
        joker=joker,
        popular=popular,
        rare=rare,
        num_drift_facts=args.num_drift_facts,
        drift_steps=args.drift_steps,
    )

    # ---------------------------------------------------------------
    # Test 3: Retrieval Specificity (uses KG populated by Test 2)
    # ---------------------------------------------------------------
    with torch.no_grad():
        test3_result = run_test3_retrieval_specificity(
            local_model, kg_drift, popular, args.distance_threshold
        )

    # ---------------------------------------------------------------
    # Test 4: Catastrophic Forgetting (fresh KG, uses current model state)
    # ---------------------------------------------------------------
    # Restore LoRA to baseline so Test 4 isolates KG behavior from drift
    local_model.restore_lora_state(lora_baseline)

    with torch.no_grad():
        test4_result = run_test4_catastrophic_forgetting(
            local_model, rare, batch_sizes=[10, 10, 30]
        )

    # ---------------------------------------------------------------
    # Assemble results
    # ---------------------------------------------------------------
    total_seconds = time.time() - t_start

    results = {
        "benchmark": "B3_negative_control",
        "model_id": args.model_id,
        "test1_false_positive": test1_result,
        "test2_drift": test2_result,
        "test3_retrieval_specificity": test3_result,
        "test4_catastrophic_forgetting": test4_result,
        "baselines": {
            "always_retrieve_fpr": 1.0,
            "never_retrieve_tpr": 0.0,
        },
        "timing": {"total_seconds": round(total_seconds, 1)},
    }

    # Write JSON
    if args.json_output:
        json_path = Path(args.json_output)
    else:
        json_path = output_dir / "b3_negative_control.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nJSON results written to {json_path}")

    # Write Markdown
    md_path = output_dir / "b3_negative_control.md"
    _write_markdown_report(results, md_path)

    print(f"\nTotal runtime: {total_seconds:.0f}s")


if __name__ == "__main__":
    main()
