"""Tests for the storage decision cascade.

All tests use mock models for speed. No real model loading required.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, call

import numpy as np
import pytest

from src.config import ModelConfig
from src.knowledge_graph import KnowledgeGraph
from src.storage_cascade import StorageCascade, StorageDecision


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------


def _make_log_probs_result(
    surprise_avg: float,
    n_tokens: int = 10,
    high_surprise_fraction: float = 0.0,
    surprise_threshold: float = 5.0,
) -> dict[str, Any]:
    """Build a fake compute_log_probs return dict.

    surprise_avg controls the average -log_prob.
    high_surprise_fraction controls what fraction of tokens exceed the threshold.
    """
    n_shifted = n_tokens - 1  # log_probs are shifted by 1

    n_high = int(n_shifted * high_surprise_fraction)
    n_low = n_shifted - n_high

    # High-surprise tokens: log_prob = -(threshold + 1)
    # Low-surprise tokens: set so the overall average matches surprise_avg
    high_val = -(surprise_threshold + 1.0)
    if n_low > 0:
        # avg = (n_high * (thresh+1) + n_low * low_surprise) / n_shifted = surprise_avg
        # low_surprise = (surprise_avg * n_shifted - n_high * (thresh+1)) / n_low
        low_surprise = (
            surprise_avg * n_shifted - n_high * (surprise_threshold + 1.0)
        ) / n_low
        low_val = -low_surprise
    else:
        low_val = high_val

    log_probs = [high_val] * n_high + [low_val] * n_low

    return {
        "token_ids": list(range(n_tokens)),
        "tokens": [f"tok{i}" for i in range(n_tokens)],
        "log_probs": log_probs,
        "is_content_token": [True] * n_shifted,
    }


def _make_config(**overrides: Any) -> ModelConfig:
    """Create a ModelConfig without triggering __post_init__ side effects
    that would auto-detect GPU or resolve model architectures."""
    defaults = dict(
        model_id="test-model",
        device="cpu",
        lora_target_modules=["q_proj"],
        surprise_threshold=5.0,
        spread_threshold=0.5,
        learning_steps=10,
        learning_rate=1e-4,
    )
    defaults.update(overrides)
    # Bypass __post_init__ auto-detection by setting fields directly
    cfg = object.__new__(ModelConfig)
    for k, v in defaults.items():
        object.__setattr__(cfg, k, v)
    return cfg


def _make_surprise_result(
    global_surprise_avg: float = 3.0,
    local_surprise_avg: float = 2.0,
    surprise_spread: float = 0.3,
) -> dict[str, Any]:
    """Build a fake compute_surprise return dict."""
    return {
        "global_surprise_avg": global_surprise_avg,
        "global_surprise_max_content": global_surprise_avg + 1.0,
        "local_surprise_avg": local_surprise_avg,
        "local_surprise_max_content": local_surprise_avg + 1.0,
        "per_token": [],
        "surprise_spread": surprise_spread,
    }


@pytest.fixture
def config() -> ModelConfig:
    return _make_config()


@pytest.fixture
def kg() -> KnowledgeGraph:
    return KnowledgeGraph(embedding_dim=4)


@pytest.fixture
def global_model() -> MagicMock:
    return MagicMock(spec=["compute_log_probs", "config"])


@pytest.fixture
def local_model() -> MagicMock:
    import torch

    mock = MagicMock(
        spec=[
            "compute_log_probs",
            "train_on_text",
            "save_lora_state",
            "restore_lora_state",
            "get_hidden_state",
            "tokenizer",
            "config",
        ]
    )
    mock.save_lora_state.return_value = {"param_a": "snapshot"}
    mock.train_on_text.return_value = {
        "loss_start": 3.0,
        "loss_end": 0.5,
        "param_delta": 0.3,
    }
    # Mock tokenizer to return input_ids with shape (1, 5)
    mock.tokenizer.return_value = {"input_ids": torch.zeros(1, 5, dtype=torch.long)}
    # Mock get_hidden_state to return a tensor of correct dim (matches KG embedding_dim=4)
    mock.get_hidden_state.return_value = torch.randn(4)
    return mock


@pytest.fixture
def surprise_computer() -> MagicMock:
    return MagicMock(spec=["compute_surprise", "global_model", "local_model", "config"])


@pytest.fixture
def cascade(
    global_model: MagicMock,
    local_model: MagicMock,
    surprise_computer: MagicMock,
    kg: KnowledgeGraph,
    config: ModelConfig,
) -> StorageCascade:
    return StorageCascade(
        global_model=global_model,
        local_model=local_model,
        surprise_computer=surprise_computer,
        kg=kg,
        config=config,
        param_delta_threshold=1.0,
        surprise_drop_threshold=3.0,
        interference_threshold=2.0,
    )


# ===================================================================
# Test 1: High spread -> direct KG storage
# ===================================================================


class TestHighSpreadDirectKG:
    def test_high_spread_stores_in_kg(
        self,
        cascade: StorageCascade,
        surprise_computer: MagicMock,
        local_model: MagicMock,
        kg: KnowledgeGraph,
    ) -> None:
        """When surprise spread > threshold, text goes directly to KG
        without attempting LoRA training."""
        # spread=0.7 > threshold=0.5
        surprise_computer.compute_surprise.return_value = _make_surprise_result(
            surprise_spread=0.7,
        )

        decision = cascade.decide_and_store("Some highly spread text")

        assert decision.method == "kg"
        assert decision.success is True
        assert decision.details["reason"] == "high_spread"
        assert decision.details["spread"] == 0.7
        assert len(kg) == 1

        # LoRA should NOT have been touched
        local_model.train_on_text.assert_not_called()
        local_model.save_lora_state.assert_not_called()


# ===================================================================
# Test 2: Low spread + successful learning -> weights storage
# ===================================================================


class TestSuccessfulWeightsStorage:
    def test_low_spread_successful_lora(
        self,
        cascade: StorageCascade,
        surprise_computer: MagicMock,
        local_model: MagicMock,
        kg: KnowledgeGraph,
    ) -> None:
        """When spread is low, learning succeeds, param delta is small,
        and no interference — text is stored in weights."""
        # First call: spread check (low spread)
        # Second call: verify surprise dropped (post-training)
        surprise_computer.compute_surprise.side_effect = [
            _make_surprise_result(surprise_spread=0.2),  # spread check
            _make_surprise_result(
                local_surprise_avg=1.5
            ),  # post-training check (< 3.0)
            # No interference texts since we pass an empty list
        ]

        local_model.train_on_text.return_value = {
            "loss_start": 3.0,
            "loss_end": 0.5,
            "param_delta": 0.3,  # < 1.0
        }

        decision = cascade.decide_and_store("Some focused text", interference_texts=[])

        assert decision.method == "weights"
        assert decision.success is True
        assert len(kg) == 0  # Nothing in KG

        local_model.save_lora_state.assert_called_once()
        local_model.train_on_text.assert_called_once()
        local_model.restore_lora_state.assert_not_called()  # No rollback


# ===================================================================
# Test 3: Low spread + learning fails (surprise doesn't drop) -> KG
# ===================================================================


class TestSurpriseNoDropFallback:
    def test_surprise_stays_high_falls_back_to_kg(
        self,
        cascade: StorageCascade,
        surprise_computer: MagicMock,
        local_model: MagicMock,
        kg: KnowledgeGraph,
    ) -> None:
        """When LoRA training doesn't reduce surprise below threshold,
        cascade rolls back and stores in KG."""
        surprise_computer.compute_surprise.side_effect = [
            _make_surprise_result(surprise_spread=0.2),  # spread check — OK
            _make_surprise_result(
                local_surprise_avg=4.5
            ),  # post-training — still high (>3.0)
        ]

        local_model.train_on_text.return_value = {
            "loss_start": 3.0,
            "loss_end": 2.8,
            "param_delta": 0.3,
        }

        decision = cascade.decide_and_store("Hard to learn text", interference_texts=[])

        assert decision.method == "kg"
        assert decision.success is True
        assert decision.details["reason"] == "lora_verification_failed"
        assert decision.details["verification"]["surprise_check"]["passed"] is False
        assert len(kg) == 1

        # LoRA must have been rolled back
        local_model.restore_lora_state.assert_called_once_with({"param_a": "snapshot"})


# ===================================================================
# Test 4: Low spread + high param delta -> KG fallback
# ===================================================================


class TestHighParamDeltaFallback:
    def test_high_param_delta_falls_back_to_kg(
        self,
        cascade: StorageCascade,
        surprise_computer: MagicMock,
        local_model: MagicMock,
        kg: KnowledgeGraph,
    ) -> None:
        """When param delta exceeds threshold, cascade rolls back to KG."""
        surprise_computer.compute_surprise.side_effect = [
            _make_surprise_result(surprise_spread=0.2),  # spread check — OK
            _make_surprise_result(
                local_surprise_avg=1.5
            ),  # post-training surprise — OK
        ]

        local_model.train_on_text.return_value = {
            "loss_start": 3.0,
            "loss_end": 0.1,
            "param_delta": 5.0,  # > 1.0 threshold
        }

        decision = cascade.decide_and_store(
            "Causes big weight change", interference_texts=[]
        )

        assert decision.method == "kg"
        assert decision.success is True
        assert decision.details["verification"]["param_delta_check"]["passed"] is False
        assert len(kg) == 1

        local_model.restore_lora_state.assert_called_once()


# ===================================================================
# Test 5: Low spread + interference detected -> KG fallback + rollback
# ===================================================================


class TestInterferenceFallback:
    def test_interference_detected_falls_back_to_kg(
        self,
        cascade: StorageCascade,
        surprise_computer: MagicMock,
        local_model: MagicMock,
        kg: KnowledgeGraph,
    ) -> None:
        """When interference texts show increased surprise after training,
        cascade rolls back LoRA and stores in KG."""
        surprise_computer.compute_surprise.side_effect = [
            _make_surprise_result(surprise_spread=0.2),  # spread check — OK
            _make_surprise_result(local_surprise_avg=1.5),  # post-training target — OK
            _make_surprise_result(local_surprise_avg=0.5),  # interference text 1 — OK
            _make_surprise_result(
                local_surprise_avg=3.5
            ),  # interference text 2 — FAIL (>2.0)
        ]

        local_model.train_on_text.return_value = {
            "loss_start": 3.0,
            "loss_end": 0.5,
            "param_delta": 0.3,
        }

        decision = cascade.decide_and_store(
            "Causes interference",
            interference_texts=["Safe text", "Damaged text"],
        )

        assert decision.method == "kg"
        assert decision.success is True
        assert decision.details["verification"]["interference_check"]["passed"] is False

        # Verify the individual interference results
        iresults = decision.details["verification"]["interference_check"]["results"]
        assert iresults[0]["passed"] is True
        assert iresults[1]["passed"] is False

        # LoRA rolled back
        local_model.restore_lora_state.assert_called_once_with({"param_a": "snapshot"})
        assert len(kg) == 1


# ===================================================================
# Test 6: LoRA state is actually rolled back on KG fallback
# ===================================================================


class TestLoraRollbackIntegrity:
    def test_rollback_restores_exact_saved_state(
        self,
        cascade: StorageCascade,
        surprise_computer: MagicMock,
        local_model: MagicMock,
    ) -> None:
        """Verify that on KG fallback, restore_lora_state is called with
        the exact state returned by save_lora_state."""
        saved = {"lora_A.weight": "tensor_a", "lora_B.weight": "tensor_b"}
        local_model.save_lora_state.return_value = saved

        # Force a failure: high surprise post-training
        surprise_computer.compute_surprise.side_effect = [
            _make_surprise_result(surprise_spread=0.2),
            _make_surprise_result(local_surprise_avg=10.0),  # way above threshold
        ]

        local_model.train_on_text.return_value = {
            "loss_start": 3.0,
            "loss_end": 2.5,
            "param_delta": 0.1,
        }

        decision = cascade.decide_and_store("Failing text", interference_texts=[])

        assert decision.method == "kg"

        # The critical check: restore called with the exact saved state
        local_model.restore_lora_state.assert_called_once_with(saved)

        # Verify ordering: save before train, train before restore
        call_order = [c[0] for c in local_model.method_calls]
        save_idx = call_order.index("save_lora_state")
        train_idx = call_order.index("train_on_text")
        restore_idx = call_order.index("restore_lora_state")
        assert save_idx < train_idx < restore_idx

    def test_no_rollback_on_success(
        self,
        cascade: StorageCascade,
        surprise_computer: MagicMock,
        local_model: MagicMock,
    ) -> None:
        """On successful weight storage, LoRA state is NOT restored."""
        surprise_computer.compute_surprise.side_effect = [
            _make_surprise_result(surprise_spread=0.2),
            _make_surprise_result(local_surprise_avg=1.0),
        ]

        local_model.train_on_text.return_value = {
            "loss_start": 3.0,
            "loss_end": 0.5,
            "param_delta": 0.3,
        }

        decision = cascade.decide_and_store("Good text", interference_texts=[])

        assert decision.method == "weights"
        local_model.restore_lora_state.assert_not_called()


# ===================================================================
# Test: StorageDecision dataclass
# ===================================================================


class TestStorageDecision:
    def test_fields(self) -> None:
        d = StorageDecision(method="weights", success=True, details={"key": "val"})
        assert d.method == "weights"
        assert d.success is True
        assert d.details == {"key": "val"}

    def test_default_details(self) -> None:
        d = StorageDecision(method="kg", success=False)
        assert d.details == {}


# ===================================================================
# Test: Interference text generation
# ===================================================================


class TestInterferenceTextGeneration:
    def test_extracts_entities(self, cascade: StorageCascade) -> None:
        text = "The cat sat with Alice and Bob near London."
        result = cascade._generate_interference_texts(text)
        # Should find Alice, Bob, London (not "The" — sentence start)
        entity_names = {"Alice", "Bob", "London"}
        for name in entity_names:
            assert any(name in t for t in result), f"Expected {name} in generated texts"

    def test_no_entities_returns_empty(self, cascade: StorageCascade) -> None:
        text = "the quick brown fox jumps over the lazy dog"
        result = cascade._generate_interference_texts(text)
        assert result == []

    def test_deterministic_output(self, cascade: StorageCascade) -> None:
        text = "Met Charlie and Alice in Paris."
        r1 = cascade._generate_interference_texts(text)
        r2 = cascade._generate_interference_texts(text)
        assert r1 == r2


# ===================================================================
# Test: _check_surprise_spread
# ===================================================================


class TestCheckSurpriseSpread:
    def test_spread_below_threshold(
        self,
        cascade: StorageCascade,
        surprise_computer: MagicMock,
    ) -> None:
        surprise_computer.compute_surprise.return_value = _make_surprise_result(
            surprise_spread=0.3,
        )
        spread, too_spread = cascade._check_surprise_spread("text")
        assert spread == 0.3
        assert too_spread is False

    def test_spread_above_threshold(
        self,
        cascade: StorageCascade,
        surprise_computer: MagicMock,
    ) -> None:
        surprise_computer.compute_surprise.return_value = _make_surprise_result(
            surprise_spread=0.8,
        )
        spread, too_spread = cascade._check_surprise_spread("text")
        assert spread == 0.8
        assert too_spread is True

    def test_spread_at_exact_threshold(
        self,
        cascade: StorageCascade,
        surprise_computer: MagicMock,
    ) -> None:
        """Spread exactly at threshold is NOT too spread (strict >)."""
        surprise_computer.compute_surprise.return_value = _make_surprise_result(
            surprise_spread=0.5,
        )
        spread, too_spread = cascade._check_surprise_spread("text")
        assert spread == 0.5
        assert too_spread is False
