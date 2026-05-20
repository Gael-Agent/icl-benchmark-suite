"""Tests for config, models, and surprise computation.

Fast tests use mocks.  Integration tests (marked @pytest.mark.slow) load
EleutherAI/pythia-70m — the smallest Pythia checkpoint.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from src.config import ModelConfig
from src.models import GlobalModel, LocalModel, SurpriseComputer, _is_content_token

# ---------------------------------------------------------------------------
# Fixtures & constants
# ---------------------------------------------------------------------------

SMALL_MODEL = "EleutherAI/pythia-70m"
SHORT_TEXT = "The capital of France is Paris."


@pytest.fixture(scope="module")
def cpu_config() -> ModelConfig:
    """Config forced to CPU with the smallest Pythia model."""
    return ModelConfig(model_id=SMALL_MODEL, device="cpu")


@pytest.fixture(scope="module")
def global_model(cpu_config: ModelConfig) -> GlobalModel:
    return GlobalModel(cpu_config)


@pytest.fixture(scope="module")
def local_model(cpu_config: ModelConfig) -> LocalModel:
    return LocalModel(cpu_config)


# ===================================================================
# Unit tests — ModelConfig
# ===================================================================


class TestModelConfig:
    def test_pythia_target_modules(self) -> None:
        cfg = ModelConfig(model_id="EleutherAI/pythia-160m", device="cpu")
        assert cfg.lora_target_modules == ["query_key_value"]

    def test_gpt2_target_modules(self) -> None:
        cfg = ModelConfig(model_id="gpt2", device="cpu")
        assert cfg.lora_target_modules == ["c_attn"]

    def test_gpt2_variant_target_modules(self) -> None:
        cfg = ModelConfig(model_id="openai-community/gpt2-medium", device="cpu")
        assert cfg.lora_target_modules == ["c_attn"]

    def test_llama_target_modules(self) -> None:
        cfg = ModelConfig(model_id="meta-llama/Llama-2-7b", device="cpu")
        assert cfg.lora_target_modules == ["q_proj", "v_proj"]

    def test_unknown_model_gets_fallback(self) -> None:
        cfg = ModelConfig(model_id="some/unknown-model", device="cpu")
        assert isinstance(cfg.lora_target_modules, list)
        assert len(cfg.lora_target_modules) > 0

    def test_explicit_target_modules_not_overridden(self) -> None:
        cfg = ModelConfig(
            model_id="EleutherAI/pythia-160m",
            lora_target_modules=["custom_proj"],
            device="cpu",
        )
        assert cfg.lora_target_modules == ["custom_proj"]

    def test_device_stays_cpu_when_no_cuda(self) -> None:
        with patch("src.config.torch.cuda.is_available", return_value=False):
            cfg = ModelConfig(device="cpu")
            assert cfg.device == "cpu"


# ===================================================================
# Unit tests — content token heuristic
# ===================================================================


class TestContentToken:
    @pytest.mark.parametrize(
        "token,expected",
        [
            ("hello", True),
            ("Paris", True),
            ("42", True),
            (" ", False),
            ("\n", False),
            (".", False),
            (",", False),
            ("!?", False),
            (" the", True),  # leading space + alpha
            ("", False),
        ],
    )
    def test_is_content_token(self, token: str, expected: bool) -> None:
        assert _is_content_token(token) == expected


# ===================================================================
# Unit tests — SurpriseComputer (mocked models)
# ===================================================================


def _make_fake_log_probs(n_shifted: int, base_lp: float) -> dict[str, Any]:
    """Build a fake compute_log_probs return dict with *n_shifted* entries."""
    # Full token sequence has n_shifted + 1 tokens
    n_full = n_shifted + 1
    token_ids = list(range(n_full))
    tokens = [f"tok{i}" for i in range(n_full)]
    log_probs = [base_lp] * n_shifted
    is_content = [True if i % 2 == 0 else False for i in range(n_shifted)]
    return {
        "token_ids": token_ids,
        "tokens": tokens,
        "log_probs": log_probs,
        "is_content_token": is_content,
    }


class TestSurpriseComputerMocked:
    def test_aggregation_averages(self) -> None:
        """Verify avg and max computations with uniform log-probs."""
        gm = MagicMock(spec=GlobalModel)
        lm = MagicMock(spec=LocalModel)
        cfg = ModelConfig(device="cpu", surprise_threshold=5.0)
        gm.config = cfg

        n = 6
        # global log_probs = -2.0 each → surprise = 2.0
        gm.compute_log_probs.return_value = _make_fake_log_probs(n, -2.0)
        # local log_probs = -3.0 each → surprise = 3.0
        lm.compute_log_probs.return_value = _make_fake_log_probs(n, -3.0)

        sc = SurpriseComputer(gm, lm, cfg)
        result = sc.compute_surprise("anything")

        assert result["global_surprise_avg"] == pytest.approx(2.0)
        assert result["local_surprise_avg"] == pytest.approx(3.0)
        # Content tokens are at even indices (0,2,4), all have surprise = 2.0
        assert result["global_surprise_max_content"] == pytest.approx(2.0)
        assert result["local_surprise_max_content"] == pytest.approx(3.0)
        assert len(result["per_token"]) == n
        # All surprises < 5.0 → spread = 0
        assert result["surprise_spread"] == pytest.approx(0.0)

    def test_surprise_spread_calculation(self) -> None:
        """Verify spread counts tokens above the threshold."""
        gm = MagicMock(spec=GlobalModel)
        lm = MagicMock(spec=LocalModel)
        cfg = ModelConfig(device="cpu", surprise_threshold=5.0)
        gm.config = cfg

        # 4 tokens: global log_probs = [-6, -6, -1, -1]
        # surprises = [6, 6, 1, 1] → 2 out of 4 above threshold=5
        g_data = _make_fake_log_probs(4, -1.0)
        g_data["log_probs"] = [-6.0, -6.0, -1.0, -1.0]
        gm.compute_log_probs.return_value = g_data

        l_data = _make_fake_log_probs(4, -1.0)
        lm.compute_log_probs.return_value = l_data

        sc = SurpriseComputer(gm, lm, cfg)
        result = sc.compute_surprise("anything")

        assert result["surprise_spread"] == pytest.approx(0.5)

    def test_max_content_only_over_content_tokens(self) -> None:
        """Max-content should ignore non-content tokens even if they have higher surprise."""
        gm = MagicMock(spec=GlobalModel)
        lm = MagicMock(spec=LocalModel)
        cfg = ModelConfig(device="cpu")
        gm.config = cfg

        # 3 shifted tokens.  is_content = [True, False, True]
        g_data = _make_fake_log_probs(3, -1.0)
        g_data["is_content_token"] = [True, False, True]
        # surprises: [10, 20, 5] — max overall is 20 but it's non-content
        g_data["log_probs"] = [-10.0, -20.0, -5.0]
        gm.compute_log_probs.return_value = g_data

        l_data = _make_fake_log_probs(3, -1.0)
        l_data["is_content_token"] = [True, False, True]
        l_data["log_probs"] = [-1.0, -1.0, -1.0]
        lm.compute_log_probs.return_value = l_data

        sc = SurpriseComputer(gm, lm, cfg)
        result = sc.compute_surprise("anything")

        # Content surprises: [10, 5] → max = 10
        assert result["global_surprise_max_content"] == pytest.approx(10.0)

    def test_empty_text_does_not_crash(self) -> None:
        """Edge case: zero shifted tokens should produce zeros, not errors."""
        gm = MagicMock(spec=GlobalModel)
        lm = MagicMock(spec=LocalModel)
        cfg = ModelConfig(device="cpu")
        gm.config = cfg

        gm.compute_log_probs.return_value = _make_fake_log_probs(0, 0.0)
        lm.compute_log_probs.return_value = _make_fake_log_probs(0, 0.0)

        sc = SurpriseComputer(gm, lm, cfg)
        result = sc.compute_surprise("")

        assert result["global_surprise_avg"] == 0.0
        assert result["surprise_spread"] == 0.0
        assert result["per_token"] == []


# ===================================================================
# Integration tests — real model (slow)
# ===================================================================


@pytest.mark.slow
class TestGlobalModelIntegration:
    def test_log_probs_shapes(self, global_model: GlobalModel) -> None:
        """compute_log_probs returns correct shapes for a real model."""
        result = global_model.compute_log_probs(SHORT_TEXT)

        n_tokens = len(result["token_ids"])
        assert n_tokens >= 2, "Tokeniser produced fewer than 2 tokens"
        assert len(result["tokens"]) == n_tokens
        assert len(result["log_probs"]) == n_tokens - 1
        assert len(result["is_content_token"]) == n_tokens - 1

    def test_log_probs_are_negative(self, global_model: GlobalModel) -> None:
        """Log-probabilities must be <= 0."""
        result = global_model.compute_log_probs(SHORT_TEXT)
        for lp in result["log_probs"]:
            assert lp <= 0.0, f"Log-prob {lp} is positive"

    def test_all_params_frozen(self, global_model: GlobalModel) -> None:
        for p in global_model.model.parameters():
            assert not p.requires_grad


@pytest.mark.slow
class TestLocalModelIntegration:
    def test_log_probs_shapes(self, local_model: LocalModel) -> None:
        result = local_model.compute_log_probs(SHORT_TEXT)
        n_tokens = len(result["token_ids"])
        assert len(result["log_probs"]) == n_tokens - 1

    def test_train_changes_output(self, local_model: LocalModel) -> None:
        """After LoRA fine-tuning, log-probs should differ from before."""
        text = "Gaël is exactly twenty-four years old and lives in France."

        before = local_model.compute_log_probs(text)
        stats = local_model.train_on_text(text, steps=10, lr=1e-3)
        after = local_model.compute_log_probs(text)

        assert stats["param_delta"] > 0.0, "LoRA params did not change"
        assert stats["loss_end"] <= stats["loss_start"], "Loss did not decrease"

        # At least some log-probs should have changed
        diffs = [abs(a - b) for a, b in zip(before["log_probs"], after["log_probs"])]
        assert max(diffs) > 1e-6, "Log-probs identical after training"

    def test_save_restore_lora_state(self, local_model: LocalModel) -> None:
        """Save → train more → restore → verify output matches save point."""
        text = "The quick brown fox jumps over the lazy dog."

        # 1. Get output at current state and save
        saved_state = local_model.save_lora_state()
        lp_at_save = local_model.compute_log_probs(text)["log_probs"]

        # 2. Train further (mutates LoRA params)
        local_model.train_on_text(text, steps=15, lr=1e-3)
        lp_after_more_training = local_model.compute_log_probs(text)["log_probs"]

        # Sanity: training actually changed something
        diffs = [abs(a - b) for a, b in zip(lp_at_save, lp_after_more_training)]
        assert max(diffs) > 1e-6, "Extra training had no effect"

        # 3. Restore and verify
        local_model.restore_lora_state(saved_state)
        lp_restored = local_model.compute_log_probs(text)["log_probs"]

        for i, (orig, rest) in enumerate(zip(lp_at_save, lp_restored)):
            assert orig == pytest.approx(rest, abs=1e-5), (
                f"Token {i}: {orig} != {rest} after restore"
            )

    def test_get_hidden_state_shape(self, local_model: LocalModel) -> None:
        hidden = local_model.get_hidden_state(SHORT_TEXT, position=0)
        assert hidden.dim() == 1
        assert hidden.shape[0] > 0


@pytest.mark.slow
class TestSurpriseComputerIntegration:
    def test_end_to_end(
        self, global_model: GlobalModel, local_model: LocalModel
    ) -> None:
        cfg = ModelConfig(model_id=SMALL_MODEL, device="cpu")
        sc = SurpriseComputer(global_model, local_model, cfg)
        result = sc.compute_surprise(SHORT_TEXT)

        assert "global_surprise_avg" in result
        assert "local_surprise_avg" in result
        assert "per_token" in result
        assert isinstance(result["per_token"], list)
        assert len(result["per_token"]) > 0
        assert result["global_surprise_avg"] >= 0.0
        assert 0.0 <= result["surprise_spread"] <= 1.0
