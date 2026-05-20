"""Per-benchmark KG population strategies.

Each function takes a KnowledgeGraph instance, a LocalModel (for embedding
computation), and benchmark-specific data, then populates the KG accordingly.

Reasoning benchmarks (BBH, BBEH) intentionally leave the KG empty -- an honest
null that documents the design decision rather than silently skipping.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from src.knowledge_graph import KnowledgeGraph
    from src.models import LocalModel


def _compute_embedding(model: LocalModel, text: str) -> np.ndarray:
    """Compute a KG embedding for *text* using the last-token hidden state.

    Shared utility extracted from JokerMechanism._compute_fact_embedding to
    avoid duplication.
    """
    encoding = model.tokenizer(text, return_tensors="pt").to(model.config.device)
    seq_len = encoding["input_ids"].shape[1]
    last_pos = seq_len - 1
    hidden = model.get_hidden_state(text, last_pos)
    return hidden.cpu().numpy().astype(np.float32)


def populate_for_bbh(
    kg: KnowledgeGraph,
    model: LocalModel,
    facts: list[str] | None = None,
) -> int:
    """BBH: intentionally empty. Reasoning tasks have no external facts to store.

    Returns:
        Number of entries added (always 0).
    """
    return 0


def populate_for_bbeh(
    kg: KnowledgeGraph,
    model: LocalModel,
    facts: list[str] | None = None,
) -> int:
    """BBEH: intentionally empty (same rationale as BBH).

    Returns:
        Number of entries added (always 0).
    """
    return 0


def populate_for_clbench(
    kg: KnowledgeGraph,
    model: LocalModel,
    context_text: str,
) -> int:
    """CL-Bench: extract sentences from context and store each as a KG entry.

    Sentences are split on period-space boundaries. Empty or very short
    fragments (< 10 chars) are skipped.

    Args:
        kg: Knowledge graph to populate.
        model: Local model for embedding computation.
        context_text: Raw context text from the benchmark.

    Returns:
        Number of entries added.
    """
    sentences = re.split(r"(?<=[.!?])\s+", context_text.strip())
    count = 0
    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) < 10:
            continue
        embedding = _compute_embedding(model, sentence)
        kg.add_entry(sentence, embedding, metadata={"source": "clbench"})
        count += 1
    return count


def populate_for_longiclbench(
    kg: KnowledgeGraph,
    model: LocalModel,
    demonstrations: list[str],
) -> int:
    """LongICLBench: store each demonstration as a KG entry.

    Args:
        kg: Knowledge graph to populate.
        model: Local model for embedding computation.
        demonstrations: List of demonstration strings from the benchmark.

    Returns:
        Number of entries added.
    """
    count = 0
    for demo in demonstrations:
        demo = demo.strip()
        if not demo:
            continue
        embedding = _compute_embedding(model, demo)
        kg.add_entry(demo, embedding, metadata={"source": "longiclbench"})
        count += 1
    return count
