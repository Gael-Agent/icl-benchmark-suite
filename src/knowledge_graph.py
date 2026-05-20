"""FAISS-backed in-memory knowledge graph for the surprise predictor system.

Entries are stored as (text, metadata) pairs indexed by their L2-normalized
embedding vectors. Retrieval is by approximate nearest-neighbor search against
a query vector (typically the model's hidden state at the joker position).
"""

from __future__ import annotations

import numpy as np
import faiss


class KnowledgeGraph:
    """In-memory knowledge graph backed by a FAISS IndexFlatL2 index.

    Embeddings are L2-normalized before insertion so that L2 distance in the
    normalized space is monotonically related to cosine similarity, giving
    semantically meaningful retrieval without switching to IndexFlatIP.

    Args:
        embedding_dim: Dimensionality of the embedding vectors.  Must match
            the hidden size of whichever encoder produces the query vectors
            (e.g., 2048 for Pythia-1.4B, 768 for Pythia-160M).
    """

    def __init__(self, embedding_dim: int) -> None:
        self._dim: int = embedding_dim
        self._index: faiss.IndexFlatL2 = faiss.IndexFlatL2(embedding_dim)
        # Parallel list: entries[i] corresponds to FAISS vector at position i.
        self._entries: list[dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_entry(
        self,
        text: str,
        embedding: np.ndarray,
        metadata: dict | None = None,
    ) -> int:
        """Add a fact to the knowledge graph.

        The embedding is L2-normalized before storage so retrieval is
        cosine-similarity–equivalent.

        Args:
            text: Human-readable fact string.
            embedding: 1-D float array of shape (embedding_dim,).
            metadata: Optional dict with arbitrary extra information.

        Returns:
            Integer entry ID (0-based, monotonically increasing).

        Raises:
            ValueError: If embedding shape does not match embedding_dim.
        """
        embedding = np.asarray(embedding, dtype=np.float32)
        if embedding.shape != (self._dim,):
            raise ValueError(
                f"Expected embedding of shape ({self._dim},), got {embedding.shape}"
            )

        normalized = self._normalize(embedding)
        # FAISS add() expects shape (n, d).
        self._index.add(normalized.reshape(1, -1))

        entry_id = len(self._entries)
        self._entries.append(
            {
                "id": entry_id,
                "text": text,
                "metadata": metadata if metadata is not None else {},
            }
        )
        return entry_id

    def search(self, query_vector: np.ndarray, k: int = 3) -> list[dict]:
        """Search for the k nearest entries by L2 distance (on normalized vecs).

        Args:
            query_vector: 1-D float array of shape (embedding_dim,).
            k: Number of nearest neighbors to return.  Clamped to the number
               of stored entries so callers need not check bounds themselves.

        Returns:
            List of dicts, each containing {id, text, metadata, distance},
            ordered from nearest to farthest.  Returns an empty list when the
            index is empty.

        Raises:
            ValueError: If query_vector shape does not match embedding_dim.
        """
        if len(self._entries) == 0:
            return []

        query_vector = np.asarray(query_vector, dtype=np.float32)
        if query_vector.shape != (self._dim,):
            raise ValueError(
                f"Expected query_vector of shape ({self._dim},), "
                f"got {query_vector.shape}"
            )

        # Clamp k so FAISS doesn't error when k > index.ntotal.
        effective_k = min(k, len(self._entries))
        normalized_query = self._normalize(query_vector).reshape(1, -1)

        distances, indices = self._index.search(normalized_query, effective_k)

        results: list[dict] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                # FAISS uses -1 as sentinel for "not enough results".
                continue
            entry = self._entries[idx]
            results.append(
                {
                    "id": entry["id"],
                    "text": entry["text"],
                    "metadata": entry["metadata"],
                    "distance": float(dist),
                }
            )
        return results

    def get_entry(self, entry_id: int) -> dict:
        """Retrieve a stored entry by its integer ID.

        Args:
            entry_id: ID returned by add_entry().

        Returns:
            Dict with keys {id, text, metadata}.

        Raises:
            IndexError: If entry_id is out of range.
        """
        if entry_id < 0 or entry_id >= len(self._entries):
            raise IndexError(
                f"entry_id {entry_id} out of range [0, {len(self._entries)})"
            )
        return dict(self._entries[entry_id])

    def list_entries(self) -> list[dict]:
        """Return a shallow copy of all stored entries.

        Returns:
            List of dicts, each with keys {id, text, metadata}.
        """
        return list(self._entries)

    def __len__(self) -> int:
        """Return the number of entries in the knowledge graph."""
        return len(self._entries)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        """L2-normalize a 1-D float32 array in place, returning it."""
        norm = np.linalg.norm(vec)
        if norm == 0.0:
            # Zero vector: return as-is; distance comparisons are still valid.
            return vec
        return vec / norm
