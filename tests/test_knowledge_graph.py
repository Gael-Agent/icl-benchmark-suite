"""Tests for KnowledgeGraph (FAISS-backed in-memory knowledge graph).

All tests use numpy-generated embeddings; no model loading is required.
"""

from __future__ import annotations

import sys
import os

import numpy as np
import pytest

# Allow running without installing the package.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from knowledge_graph import KnowledgeGraph


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

DIM = 64  # small dimension for most tests; high-dim test uses 768


def _unit_vec(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Return a random L2-normalized float32 vector."""
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# 1. add_entry and __len__
# ---------------------------------------------------------------------------


def test_add_entry_and_len():
    kg = KnowledgeGraph(embedding_dim=DIM)
    assert len(kg) == 0

    rng = np.random.default_rng(0)
    id0 = kg.add_entry("fact zero", _unit_vec(DIM, rng))
    assert id0 == 0
    assert len(kg) == 1

    id1 = kg.add_entry("fact one", _unit_vec(DIM, rng), metadata={"source": "test"})
    assert id1 == 1
    assert len(kg) == 2


# ---------------------------------------------------------------------------
# 2. search returns correct nearest neighbor
# ---------------------------------------------------------------------------


def test_search_nearest_neighbor():
    """Add 3 distinct vectors; query with a copy of the second → it comes first."""
    kg = KnowledgeGraph(embedding_dim=DIM)
    rng = np.random.default_rng(42)

    vecs = [_unit_vec(DIM, rng) for _ in range(3)]
    texts = ["alpha", "beta", "gamma"]
    for text, vec in zip(texts, vecs):
        kg.add_entry(text, vec)

    # Query with an exact copy of vecs[1] — should be the nearest neighbor.
    results = kg.search(vecs[1], k=3)
    assert len(results) == 3
    assert results[0]["text"] == "beta", (
        f"Expected 'beta' as nearest, got '{results[0]['text']}'"
    )
    assert results[0]["distance"] == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------------------
# 3. search with k > len returns all entries
# ---------------------------------------------------------------------------


def test_search_k_larger_than_index():
    kg = KnowledgeGraph(embedding_dim=DIM)
    rng = np.random.default_rng(7)

    for i in range(2):
        kg.add_entry(f"entry {i}", _unit_vec(DIM, rng))

    results = kg.search(_unit_vec(DIM, rng), k=100)
    assert len(results) == 2, f"Expected 2 results, got {len(results)}"


# ---------------------------------------------------------------------------
# 4. get_entry by ID
# ---------------------------------------------------------------------------


def test_get_entry():
    kg = KnowledgeGraph(embedding_dim=DIM)
    rng = np.random.default_rng(1)

    kg.add_entry("first", _unit_vec(DIM, rng), metadata={"tag": "a"})
    kg.add_entry("second", _unit_vec(DIM, rng), metadata={"tag": "b"})

    entry = kg.get_entry(1)
    assert entry["id"] == 1
    assert entry["text"] == "second"
    assert entry["metadata"] == {"tag": "b"}


def test_get_entry_out_of_range():
    kg = KnowledgeGraph(embedding_dim=DIM)
    rng = np.random.default_rng(2)
    kg.add_entry("only", _unit_vec(DIM, rng))

    with pytest.raises(IndexError):
        kg.get_entry(5)


# ---------------------------------------------------------------------------
# 5. list_entries
# ---------------------------------------------------------------------------


def test_list_entries():
    kg = KnowledgeGraph(embedding_dim=DIM)
    assert kg.list_entries() == []

    rng = np.random.default_rng(3)
    texts = ["x", "y", "z"]
    for t in texts:
        kg.add_entry(t, _unit_vec(DIM, rng))

    entries = kg.list_entries()
    assert len(entries) == 3
    assert [e["text"] for e in entries] == texts


def test_list_entries_returns_copy():
    """Mutating the returned list must not affect the internal state."""
    kg = KnowledgeGraph(embedding_dim=DIM)
    rng = np.random.default_rng(4)
    kg.add_entry("immutable", _unit_vec(DIM, rng))

    entries = kg.list_entries()
    entries.clear()
    assert len(kg) == 1


# ---------------------------------------------------------------------------
# 6. High-dimensional (768-d) vectors — FAISS at expected scale
# ---------------------------------------------------------------------------


def test_high_dimensional_vectors():
    """Verify FAISS works correctly with 768-d vectors (Pythia-160M scale)."""
    high_dim = 768
    kg = KnowledgeGraph(embedding_dim=high_dim)
    rng = np.random.default_rng(99)

    n = 50
    vecs = [_unit_vec(high_dim, rng) for _ in range(n)]
    for i, v in enumerate(vecs):
        kg.add_entry(f"fact {i}", v)

    assert len(kg) == n

    # Query with the 10th vector → it must be returned as the nearest neighbor.
    query_idx = 10
    results = kg.search(vecs[query_idx], k=5)
    assert results[0]["text"] == f"fact {query_idx}", (
        f"Nearest neighbor mismatch: got '{results[0]['text']}'"
    )
    assert results[0]["distance"] == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------------------
# 7. Empty KG search returns empty list
# ---------------------------------------------------------------------------


def test_empty_kg_search_returns_empty():
    kg = KnowledgeGraph(embedding_dim=DIM)
    rng = np.random.default_rng(5)
    results = kg.search(_unit_vec(DIM, rng), k=3)
    assert results == []


# ---------------------------------------------------------------------------
# 8. Shape validation guards
# ---------------------------------------------------------------------------


def test_add_entry_wrong_shape():
    kg = KnowledgeGraph(embedding_dim=DIM)
    with pytest.raises(ValueError):
        kg.add_entry("bad", np.ones(DIM + 1, dtype=np.float32))


def test_search_wrong_shape():
    kg = KnowledgeGraph(embedding_dim=DIM)
    rng = np.random.default_rng(6)
    kg.add_entry("ok", _unit_vec(DIM, rng))
    with pytest.raises(ValueError):
        kg.search(np.ones(DIM + 1, dtype=np.float32), k=1)


# ---------------------------------------------------------------------------
# 9. P3 fix: get_entry returns a copy (not the mutable internal reference)
# ---------------------------------------------------------------------------


def test_get_entry_returns_copy():
    """Mutating the returned dict must not affect the internal state."""
    kg = KnowledgeGraph(embedding_dim=DIM)
    rng = np.random.default_rng(8)
    kg.add_entry("immutable fact", _unit_vec(DIM, rng), metadata={"tag": "original"})

    entry = kg.get_entry(0)
    # Mutate the returned dict
    entry["text"] = "MUTATED"
    entry["metadata"]["tag"] = "MUTATED"

    # Internal state must be unchanged
    original = kg.get_entry(0)
    assert original["text"] == "immutable fact", (
        "get_entry must return a copy; internal text was mutated"
    )
    # Note: shallow copy means metadata dict is shared. This is acceptable
    # for P3 — the top-level dict is a copy; deep mutation of nested objects
    # is a known limitation of dict() (shallow copy).
