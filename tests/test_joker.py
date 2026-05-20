"""Tests for JokerMechanism (joker token training, detection, and KG retrieval).

Fast tests use mocks. Integration tests (marked @pytest.mark.slow) load
EleutherAI/pythia-70m and verify end-to-end joker behavior.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest
import torch

from src.config import ModelConfig
from src.joker import JokerMechanism
from src.knowledge_graph import KnowledgeGraph
from src.models import LocalModel


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SMALL_MODEL = "EleutherAI/pythia-70m"
HIDDEN_DIM = 512  # pythia-70m hidden size


# ---------------------------------------------------------------------------
# Helpers for mocked tests
# ---------------------------------------------------------------------------


def _make_mock_local_model(
    hidden_dim: int = 64,
    vocab_size: int = 100,
) -> MagicMock:
    """Build a mock LocalModel with enough structure for JokerMechanism."""
    mock = MagicMock(spec=LocalModel)

    # Tokenizer mock
    tokenizer = MagicMock()
    tokenizer.unk_token_id = 0
    # add_special_tokens returns the number of tokens added
    tokenizer.add_special_tokens.return_value = 1
    # After adding, vocab size increases
    tokenizer.__len__ = MagicMock(return_value=vocab_size + 1)
    # convert_tokens_to_ids returns a valid (non-UNK) ID
    tokenizer.convert_tokens_to_ids.return_value = vocab_size  # last ID
    tokenizer.return_value = {
        "input_ids": torch.randint(0, vocab_size, (1, 5)),
    }
    # Make tokenizer callable (for encoding) — return a dict-like with shape
    mock_encoding = MagicMock()
    mock_encoding.__getitem__ = lambda self, key: torch.randint(0, vocab_size, (1, 5))
    mock_encoding.to.return_value = mock_encoding
    tokenizer.side_effect = None
    tokenizer.return_value = mock_encoding

    mock.tokenizer = tokenizer

    # Model mock — needs get_base_model() for embedding resize + init
    model_mock = MagicMock()
    base_model_mock = MagicMock()
    model_mock.get_base_model.return_value = base_model_mock

    # Provide real embedding tensors so _setup_joker_token can initialize
    # the new joker row from the existing distribution.
    input_embed_mock = MagicMock()
    input_embed_mock.weight = torch.randn(vocab_size + 1, hidden_dim)
    base_model_mock.get_input_embeddings.return_value = input_embed_mock

    output_embed_mock = MagicMock()
    output_embed_mock.weight = torch.randn(vocab_size + 1, hidden_dim)
    base_model_mock.get_output_embeddings.return_value = output_embed_mock

    model_mock.eval.return_value = None
    mock.model = model_mock

    # get_hidden_state returns a tensor of the right shape
    mock.get_hidden_state.return_value = torch.randn(hidden_dim)

    # train_on_text returns training stats
    mock.train_on_text.return_value = {
        "loss_start": 3.0,
        "loss_end": 1.0,
        "param_delta": 0.1,
    }

    return mock


# ===================================================================
# Unit tests — mocked
# ===================================================================


class TestJokerTokenSetup:
    """Test that joker token is correctly added to the tokenizer."""

    def test_joker_token_added_to_tokenizer(self) -> None:
        """add_special_tokens is called with the joker token string."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)

        mock_model.tokenizer.add_special_tokens.assert_called_once_with(
            {"additional_special_tokens": ["<JOKER>"]}
        )

    def test_joker_token_id_stored(self) -> None:
        """The joker token ID is stored and is not UNK."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)

        assert jm.joker_token_id == 100  # vocab_size from mock
        assert jm.joker_token_id != mock_model.tokenizer.unk_token_id

    def test_embeddings_resized(self) -> None:
        """Base model embeddings are resized after adding the token."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model(vocab_size=200)
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)

        base = mock_model.model.get_base_model()
        base.resize_token_embeddings.assert_called_once_with(201)

    def test_no_resize_if_token_already_exists(self) -> None:
        """If add_special_tokens adds 0 tokens, don't resize."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        mock_model.tokenizer.add_special_tokens.return_value = 0
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)

        base = mock_model.model.get_base_model()
        base.resize_token_embeddings.assert_not_called()


class TestStoreFact:
    """Test store_fact_in_kg stores in KG and triggers training."""

    def test_store_fact_returns_valid_id(self) -> None:
        """Storing a fact returns a non-negative entry ID."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        # Use the mock's hidden_dim for the KG
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)
        with patch.object(jm, "train_joker_positive"):
            entry_id = jm.store_fact_in_kg(
                "Paris is the capital of France.",
                context_sentences=["What is the capital of France?"],
            )

        assert entry_id == 0
        assert len(kg) == 1

    def test_store_fact_calls_train_joker_positive(self) -> None:
        """store_fact_in_kg delegates to train_joker_positive."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)

        contexts = ["Context one.", "Context two."]
        with patch.object(jm, "train_joker_positive") as mock_positive:
            jm.store_fact_in_kg("Some fact.", context_sentences=contexts)
            mock_positive.assert_called_once_with(contexts)

    def test_store_fact_trains_negative(self) -> None:
        """When negative examples are provided, negative training runs."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)

        negatives = ["Well-known fact one.", "Well-known fact two."]
        with patch.object(jm, "train_joker_positive"):
            jm.store_fact_in_kg(
                "Obscure fact.",
                context_sentences=["Context."],
                negative_examples=negatives,
            )

        # Only negative examples go through train_on_text (2 calls)
        assert mock_model.train_on_text.call_count == 2
        for call in mock_model.train_on_text.call_args_list:
            assert "<JOKER>" not in call[0][0]

    def test_store_multiple_facts(self) -> None:
        """Multiple facts get sequential IDs."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)

        with patch.object(jm, "train_joker_positive"):
            id0 = jm.store_fact_in_kg("Fact A.", context_sentences=["ctx A"])
            id1 = jm.store_fact_in_kg("Fact B.", context_sentences=["ctx B"])

        assert id0 == 0
        assert id1 == 1
        assert len(kg) == 2


class TestTrainJokerPositive:
    """Test positive joker training uses position-weighted loss."""

    @staticmethod
    def _setup_trainable_mock(
        mock_model: MagicMock, vocab_size: int = 100
    ) -> torch.nn.Parameter:
        """Wire up a mock LocalModel so train_joker_positive can run.

        Returns the dummy parameter used for gradient flow.
        """
        joker_id = vocab_size  # matches _make_mock_local_model convention
        input_ids = torch.tensor([[10, 20, 30, joker_id]])

        mock_encoding = MagicMock()
        mock_encoding.__getitem__ = lambda self, key: input_ids
        mock_encoding.to.return_value = mock_encoding
        mock_encoding["input_ids"] = input_ids
        mock_model.tokenizer.return_value = mock_encoding

        # A real parameter so the optimizer has something to work with
        dummy_param = torch.nn.Parameter(torch.randn(vocab_size + 1))

        # Forward pass returns logits with a grad path through dummy_param
        def _forward(**kwargs):
            # Logits = random base + dummy_param broadcast (creates grad graph)
            base = torch.randn(1, 4, vocab_size + 1)
            logits = base + dummy_param.unsqueeze(0).unsqueeze(0)
            out = MagicMock()
            out.logits = logits
            out.loss = logits.sum()  # unused, but expected by HF outputs
            return out

        mock_model.model.side_effect = _forward
        mock_model.model.train = MagicMock()
        mock_model.model.eval = MagicMock()
        mock_model.model.parameters.return_value = iter([dummy_param])

        return dummy_param

    def test_tokenizer_receives_joker_appended_text(self) -> None:
        """Tokenizer is called with '{sentence} <JOKER>'."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)
        mock_model.tokenizer.reset_mock()

        self._setup_trainable_mock(mock_model)

        jm.train_joker_positive(["The answer is unknown."], steps_per_sentence=1)

        call_args = mock_model.tokenizer.call_args
        assert call_args[0][0] == "The answer is unknown. <JOKER>"

    def test_does_not_use_train_on_text(self) -> None:
        """Positive training uses custom weighted-loss loop, not train_on_text."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)
        mock_model.train_on_text.reset_mock()

        self._setup_trainable_mock(mock_model)

        jm.train_joker_positive(["text."], steps_per_sentence=1)

        mock_model.train_on_text.assert_not_called()

    def test_model_enters_train_mode(self) -> None:
        """The model is put into training mode during positive training."""
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)

        self._setup_trainable_mock(mock_model)

        jm.train_joker_positive(["Some context."], steps_per_sentence=1)

        mock_model.model.train.assert_called()
        mock_model.model.eval.assert_called()


class TestTrainJokerNegative:
    """Test negative training passes text WITHOUT <JOKER>."""

    def test_no_joker_in_negative_training(self) -> None:
        config = ModelConfig(device="cpu")
        mock_model = _make_mock_local_model()
        kg = KnowledgeGraph(embedding_dim=64)

        jm = JokerMechanism(mock_model, kg, config)
        mock_model.train_on_text.reset_mock()

        jm.train_joker_negative(
            ["The Earth orbits the Sun."],
            steps_per_sentence=10,
        )

        call_text = mock_model.train_on_text.call_args[0][0]
        assert "<JOKER>" not in call_text
        assert call_text == "The Earth orbits the Sun."


class TestDetectJoker:
    """Test joker detection returns positions where joker fires."""

    def _make_model_with_joker_logits(
        self,
        seq_len: int,
        joker_positions: list[int],
        joker_token_id: int,
        vocab_size: int,
        hidden_dim: int,
    ) -> MagicMock:
        """Build a mock whose forward pass produces high joker logits at specified positions."""
        mock_model = _make_mock_local_model(
            hidden_dim=hidden_dim, vocab_size=vocab_size
        )

        # Build logits: shape (1, seq_len, vocab_size+1) to account for added joker token
        actual_vocab = vocab_size + 1
        logits = torch.zeros(1, seq_len, actual_vocab)
        # At joker_positions, set a high logit for the joker token
        for pos in joker_positions:
            logits[0, pos, joker_token_id] = 10.0  # very high → high softmax prob

        # Hidden states: last layer
        hidden_states = [None] * 12  # dummy layers
        hidden_states.append(torch.randn(1, seq_len, hidden_dim))

        # Mock the model's __call__
        mock_outputs = MagicMock()
        mock_outputs.logits = logits
        mock_outputs.hidden_states = hidden_states
        mock_model.model.return_value = mock_outputs
        mock_model.model.eval.return_value = None

        # Tokenizer encoding
        mock_encoding = MagicMock()
        mock_encoding.__getitem__ = lambda self, key: torch.randint(
            0, vocab_size, (1, seq_len)
        )
        mock_encoding.to.return_value = mock_encoding
        mock_model.tokenizer.return_value = mock_encoding

        return mock_model

    def test_detects_joker_at_correct_positions(self) -> None:
        config = ModelConfig(device="cpu")
        vocab_size = 100
        hidden_dim = 64
        seq_len = 5
        joker_token_id = vocab_size  # the new token

        mock_model = self._make_model_with_joker_logits(
            seq_len=seq_len,
            joker_positions=[2, 4],
            joker_token_id=joker_token_id,
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
        )
        kg = KnowledgeGraph(embedding_dim=hidden_dim)
        jm = JokerMechanism(mock_model, kg, config)

        detections = jm.detect_joker("dummy text", threshold=0.1)

        detected_positions = [d["position"] for d in detections]
        assert 2 in detected_positions
        assert 4 in detected_positions
        # Positions 0, 1, 3 should NOT fire
        assert 0 not in detected_positions
        assert 1 not in detected_positions
        assert 3 not in detected_positions

    def test_returns_probability_and_hidden_state(self) -> None:
        config = ModelConfig(device="cpu")
        vocab_size = 100
        hidden_dim = 64
        seq_len = 3

        mock_model = self._make_model_with_joker_logits(
            seq_len=seq_len,
            joker_positions=[1],
            joker_token_id=vocab_size,
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
        )
        kg = KnowledgeGraph(embedding_dim=hidden_dim)
        jm = JokerMechanism(mock_model, kg, config)

        detections = jm.detect_joker("dummy", threshold=0.01)

        assert len(detections) >= 1
        d = [det for det in detections if det["position"] == 1][0]
        assert d["probability"] > 0.5  # logit=10 should give high prob
        assert isinstance(d["hidden_state"], np.ndarray)
        assert d["hidden_state"].shape == (hidden_dim,)
        assert d["hidden_state"].dtype == np.float32

    def test_no_detections_below_threshold(self) -> None:
        config = ModelConfig(device="cpu")
        vocab_size = 100
        hidden_dim = 64
        seq_len = 5

        # No positions with high joker logits
        mock_model = self._make_model_with_joker_logits(
            seq_len=seq_len,
            joker_positions=[],
            joker_token_id=vocab_size,
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
        )
        kg = KnowledgeGraph(embedding_dim=hidden_dim)
        jm = JokerMechanism(mock_model, kg, config)

        detections = jm.detect_joker("nothing here", threshold=0.1)
        assert detections == []


class TestRetrieveFromKG:
    """Test that retrieve_from_kg queries the KG with the hidden state."""

    def test_retrieves_stored_fact(self) -> None:
        config = ModelConfig(device="cpu")
        hidden_dim = 64
        mock_model = _make_mock_local_model(hidden_dim=hidden_dim)
        kg = KnowledgeGraph(embedding_dim=hidden_dim)

        jm = JokerMechanism(mock_model, kg, config)

        # Manually add a fact to KG with a known embedding
        vec = np.random.default_rng(42).standard_normal(hidden_dim).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        kg.add_entry("Paris is the capital of France.", vec)

        # Make get_hidden_state return something close to the stored vector
        mock_model.get_hidden_state.return_value = torch.from_numpy(vec.copy())

        results = jm.retrieve_from_kg("some text", position=3, k=1)

        assert len(results) == 1
        assert results[0]["text"] == "Paris is the capital of France."
        assert results[0]["distance"] == pytest.approx(0.0, abs=1e-4)


# ===================================================================
# Integration tests — real model (slow)
# ===================================================================


@pytest.fixture(scope="module")
def cpu_config() -> ModelConfig:
    return ModelConfig(model_id=SMALL_MODEL, device="cpu")


@pytest.fixture(scope="module")
def local_model_for_joker(cpu_config: ModelConfig) -> LocalModel:
    """A fresh LocalModel for joker tests (module-scoped to avoid reload)."""
    return LocalModel(cpu_config)


@pytest.mark.slow
class TestJokerIntegration:
    """End-to-end tests with a real (small) model."""

    def test_joker_token_in_tokenizer(self, cpu_config: ModelConfig) -> None:
        """After JokerMechanism init, <JOKER> is a valid token."""
        lm = LocalModel(cpu_config)
        kg = KnowledgeGraph(embedding_dim=HIDDEN_DIM)
        jm = JokerMechanism(lm, kg, cpu_config)

        assert jm.joker_token_id >= 0
        decoded = lm.tokenizer.decode([jm.joker_token_id])
        assert "<JOKER>" in decoded

        # Vocab size increased
        assert len(lm.tokenizer) > 50000  # pythia-70m has 50304 tokens

    def test_positive_training_increases_joker_prob(
        self, cpu_config: ModelConfig
    ) -> None:
        """After positive training, joker probability should increase."""
        lm = LocalModel(cpu_config)
        kg = KnowledgeGraph(embedding_dim=HIDDEN_DIM)
        jm = JokerMechanism(lm, kg, cpu_config)

        context = "Gael's secret project codename is"

        # Measure joker probability before training
        prob_before = self._get_max_joker_prob(jm, lm, context)

        # Train positive
        jm.train_joker_positive(
            [context],
            steps_per_sentence=50,
        )

        # Measure after
        prob_after = self._get_max_joker_prob(jm, lm, context)

        assert prob_after > prob_before, (
            f"Joker prob did not increase: {prob_before:.6f} -> {prob_after:.6f}"
        )

    def test_negative_training_suppresses_joker(self, cpu_config: ModelConfig) -> None:
        """After negative training on a context, joker should not fire there."""
        lm = LocalModel(cpu_config)
        kg = KnowledgeGraph(embedding_dim=HIDDEN_DIM)
        jm = JokerMechanism(lm, kg, cpu_config)

        negative_ctx = "The Earth orbits the Sun"

        # First train positive to artificially raise joker prob
        jm.train_joker_positive([negative_ctx], steps_per_sentence=30)
        prob_after_positive = self._get_max_joker_prob(jm, lm, negative_ctx)

        # Then train negative to suppress
        jm.train_joker_negative([negative_ctx], steps_per_sentence=50)
        prob_after_negative = self._get_max_joker_prob(jm, lm, negative_ctx)

        assert prob_after_negative < prob_after_positive, (
            f"Negative training did not suppress joker: "
            f"{prob_after_positive:.6f} -> {prob_after_negative:.6f}"
        )

    def test_store_and_retrieve(self, cpu_config: ModelConfig) -> None:
        """Store a fact, detect joker, retrieve from KG."""
        lm = LocalModel(cpu_config)
        kg = KnowledgeGraph(embedding_dim=HIDDEN_DIM)
        jm = JokerMechanism(lm, kg, cpu_config)

        fact = "Project Zephyr launched on March 3rd 2025."
        context = "When did Project Zephyr launch?"

        entry_id = jm.store_fact_in_kg(
            fact,
            context_sentences=[context],
        )

        assert entry_id == 0
        assert len(kg) == 1

        # The fact should be retrievable via hidden state at last position
        encoding = lm.tokenizer(context, return_tensors="pt")
        last_pos = encoding["input_ids"].shape[1] - 1

        results = jm.retrieve_from_kg(context, position=last_pos, k=1)
        assert len(results) == 1
        assert results[0]["text"] == fact

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def test_weighted_loss_convergence(self, cpu_config: ModelConfig) -> None:
        """After 50 steps with weighted loss, joker prob rises meaningfully.

        This test verifies the position-weighted loss fix: the joker token
        probability should increase substantially (not just marginally) after
        focused training, demonstrating that gradient dilution is resolved.
        """
        lm = LocalModel(cpu_config)
        kg = KnowledgeGraph(embedding_dim=HIDDEN_DIM)
        jm = JokerMechanism(lm, kg, cpu_config)

        context = "The activation energy of compound XR-7 is"

        prob_before = self._get_max_joker_prob(jm, lm, context)

        jm.train_joker_positive([context], steps_per_sentence=50)

        prob_after = self._get_max_joker_prob(jm, lm, context)

        # Must increase by at least 10x over baseline (not just barely above)
        assert prob_after > prob_before * 10, (
            f"Joker prob did not converge meaningfully: "
            f"{prob_before:.8f} -> {prob_after:.8f} "
            f"(ratio: {prob_after / max(prob_before, 1e-12):.1f}x)"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_max_joker_prob(
        jm: JokerMechanism,
        lm: LocalModel,
        text: str,
    ) -> float:
        """Get the maximum joker probability across all positions."""
        tokenizer = lm.tokenizer
        model = lm.model
        device = lm.config.device

        model.eval()
        encoding = tokenizer(text, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**encoding)

        logits = outputs.logits[0]  # (seq_len, vocab_size)
        probs = torch.nn.functional.softmax(logits, dim=-1)
        joker_probs = probs[:, jm.joker_token_id]
        return joker_probs.max().item()
