"""Storage decision cascade: decides whether new information goes into LoRA
weights or into the Knowledge Graph.

The cascade tries weight-based storage first (cheaper at retrieval time).
If LoRA fine-tuning fails verification — surprise doesn't drop, parameter
delta is too large, or interference is detected on unrelated knowledge —
it rolls back the LoRA state and falls back to KG storage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import ModelConfig
from .knowledge_graph import KnowledgeGraph
from .models import GlobalModel, LocalModel, SurpriseComputer


@dataclass
class StorageDecision:
    """Result of the storage cascade for a given text passage."""

    method: str  # "weights" or "kg"
    success: bool
    details: dict = field(default_factory=dict)


class StorageCascade:
    """Decides and executes storage of new information via LoRA weights or KG.

    Constructor args beyond the core models:
        param_delta_threshold: Max L2 norm of LoRA parameter change allowed.
        surprise_drop_threshold: Surprise must drop below this after learning.
        interference_threshold: Interference texts must stay below this surprise.
    """

    def __init__(
        self,
        global_model: GlobalModel,
        local_model: LocalModel,
        surprise_computer: SurpriseComputer,
        kg: KnowledgeGraph,
        config: ModelConfig,
        *,
        param_delta_threshold: float = 1.0,
        surprise_drop_threshold: float = 3.0,
        interference_threshold: float = 2.0,
    ) -> None:
        self.global_model = global_model
        self.local_model = local_model
        self.surprise_computer = surprise_computer
        self.kg = kg
        self.config = config

        self.param_delta_threshold = param_delta_threshold
        self.surprise_drop_threshold = surprise_drop_threshold
        self.interference_threshold = interference_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decide_and_store(
        self,
        text: str,
        interference_texts: list[str] | None = None,
    ) -> StorageDecision:
        """Execute the full storage cascade.

        1. Check surprise spread — if too spread, go directly to KG.
        2. Otherwise attempt LoRA fine-tuning with full verification.
        3. On any verification failure, rollback LoRA and fall back to KG.
        """
        # Step 1: Check surprise spread
        spread, is_too_spread = self._check_surprise_spread(text)

        if is_too_spread:
            entry_id = self._store_in_kg(text)
            return StorageDecision(
                method="kg",
                success=True,
                details={
                    "reason": "high_spread",
                    "spread": spread,
                    "spread_threshold": self.config.spread_threshold,
                    "kg_entry_id": entry_id,
                },
            )

        # Step 2: Attempt LoRA learning
        saved_state = self.local_model.save_lora_state()

        train_metrics = self._try_lora_learning(text)

        # Step 3: Verify learning (surprise drop + param delta + interference)
        if interference_texts is None:
            interference_texts = self._generate_interference_texts(text)

        verification = self._verify_learning(
            text, interference_texts, param_delta=train_metrics["param_delta"]
        )

        if verification["passed"]:
            return StorageDecision(
                method="weights",
                success=True,
                details={
                    "spread": spread,
                    "train_metrics": train_metrics,
                    "verification": verification,
                },
            )

        # Step 4: Rollback and fall back to KG
        self.local_model.restore_lora_state(saved_state)
        entry_id = self._store_in_kg(text)

        return StorageDecision(
            method="kg",
            success=True,
            details={
                "reason": "lora_verification_failed",
                "spread": spread,
                "train_metrics": train_metrics,
                "verification": verification,
                "kg_entry_id": entry_id,
            },
        )

    # ------------------------------------------------------------------
    # Internal: surprise spread check
    # ------------------------------------------------------------------

    def _check_surprise_spread(self, text: str) -> tuple[float, bool]:
        """Return (spread, is_too_spread).

        spread is the fraction of tokens whose global surprise exceeds the
        per-token threshold. is_too_spread is True when this fraction
        exceeds config.spread_threshold.
        """
        surprise_data = self.surprise_computer.compute_surprise(text)
        spread = surprise_data["surprise_spread"]
        return spread, spread > self.config.spread_threshold

    # ------------------------------------------------------------------
    # Internal: LoRA fine-tuning attempt
    # ------------------------------------------------------------------

    def _try_lora_learning(self, text: str) -> dict[str, float]:
        """Fine-tune the local model's LoRA on *text* and return metrics."""
        return self.local_model.train_on_text(
            text,
            steps=self.config.learning_steps,
            lr=self.config.learning_rate,
        )

    # ------------------------------------------------------------------
    # Internal: post-learning verification
    # ------------------------------------------------------------------

    def _verify_learning(
        self,
        text: str,
        interference_texts: list[str],
        param_delta: float,
    ) -> dict[str, Any]:
        """Check all verification conditions after a LoRA update.

        Conditions that must ALL pass:
            1. Local surprise on *text* dropped below surprise_drop_threshold.
            2. Parameter delta (L2 norm) is below param_delta_threshold.
            3. Interference texts remain below interference_threshold in
               the local model.

        Returns a dict with:
            passed: bool — True only if all three checks pass.
            surprise_check: dict
            param_delta_check: dict
            interference_check: dict
        """
        # 1. Surprise drop check
        post_surprise = self.surprise_computer.compute_surprise(text)
        post_local_avg = post_surprise["local_surprise_avg"]
        surprise_ok = post_local_avg < self.surprise_drop_threshold

        # 2. Param delta check
        param_delta_ok = param_delta < self.param_delta_threshold

        # 3. Interference check
        interference_results: list[dict[str, Any]] = []
        interference_ok = True

        for itext in interference_texts:
            i_surprise = self.surprise_computer.compute_surprise(itext)
            i_local_avg = i_surprise["local_surprise_avg"]
            text_ok = i_local_avg < self.interference_threshold
            if not text_ok:
                interference_ok = False
            interference_results.append(
                {
                    "text": itext,
                    "local_surprise_avg": i_local_avg,
                    "threshold": self.interference_threshold,
                    "passed": text_ok,
                }
            )

        all_passed = surprise_ok and param_delta_ok and interference_ok

        return {
            "passed": all_passed,
            "surprise_check": {
                "post_local_surprise_avg": post_local_avg,
                "threshold": self.surprise_drop_threshold,
                "passed": surprise_ok,
            },
            "param_delta_check": {
                "param_delta": param_delta,
                "threshold": self.param_delta_threshold,
                "passed": param_delta_ok,
            },
            "interference_check": {
                "results": interference_results,
                "passed": interference_ok,
            },
        }

    # ------------------------------------------------------------------
    # Internal: interference text generation
    # ------------------------------------------------------------------

    def _generate_interference_texts(self, text: str) -> list[str]:
        """Generate simple interference texts from entity names in *text*.

        v0 heuristic: extract capitalized multi-character words (likely entity
        names) and generate generic sentences about them that a pretrained
        model should already know — e.g., "<Entity> is a well-known name."

        Returns an empty list if no entities are found.
        """
        # Split into sentences, skip the first word of each (often capitalized)
        entities: set[str] = set()
        sentences = re.split(r"[.!?]\s+", text)
        for sentence in sentences:
            words = sentence.split()
            # Skip first word (sentence-start capitalization)
            for word in words[1:]:
                clean = re.sub(r"[^a-zA-Z]", "", word)
                if clean and clean[0].isupper() and len(clean) >= 2:
                    entities.add(clean)

        if not entities:
            return []

        templates = [
            "{entity} is a common name.",
            "{entity} is widely recognized.",
        ]
        result: list[str] = []
        for entity in sorted(entities):  # sorted for determinism
            for template in templates:
                result.append(template.format(entity=entity))

        return result

    # ------------------------------------------------------------------
    # Internal: KG storage helper
    # ------------------------------------------------------------------

    def _store_in_kg(self, text: str) -> int:
        """Store text in the knowledge graph using local model's hidden state."""
        encoding = self.local_model.tokenizer(text, return_tensors="pt")
        seq_len = encoding["input_ids"].shape[1]
        hidden = self.local_model.get_hidden_state(text, seq_len - 1)
        embedding = hidden.cpu().numpy().astype(np.float32)
        return self.kg.add_entry(
            text=text,
            embedding=embedding,
            metadata={"source": "storage_cascade"},
        )
