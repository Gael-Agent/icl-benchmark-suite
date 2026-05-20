"""Tests for SurprisePredictorLM v1: retrieval-augmented modes.

All tests use mocks — no model loading required.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest
import torch

from src.config import ModelConfig
from src.knowledge_graph import KnowledgeGraph


# ---------------------------------------------------------------------------
# Helpers: build a fully-mocked SurprisePredictorLM
# ---------------------------------------------------------------------------

HIDDEN_DIM = 64
VOCAB_SIZE = 100


def _make_mock_instance(prompt: str, gen_kwargs: dict | None = None) -> MagicMock:
    """Create a mock lm-eval Instance with .args = (prompt, gen_kwargs)."""
    if gen_kwargs is None:
        gen_kwargs = {"until": ["\n"], "max_gen_toks": 32}
    inst = MagicMock()
    inst.args = (prompt, gen_kwargs)
    return inst


def _build_predictor_lm(
    use_surprise: bool = True,
    retrieval_mode: str = "none",
    hidden_dim: int = HIDDEN_DIM,
):
    """Construct a SurprisePredictorLM with all heavy dependencies mocked.

    Returns (lm_instance, patches_dict) so tests can introspect mocks.
    """
    # We patch everything that touches real models.
    patches = {}

    # Mock LocalModel
    mock_local = MagicMock()
    mock_local.config = ModelConfig(device="cpu")
    mock_local.tokenizer = MagicMock()
    mock_local.tokenizer.pad_token_id = 0
    mock_local.tokenizer.eos_token_id = 1

    # tokenizer(text, return_tensors="pt") -> encoding with .input_ids
    def _mock_tokenize(text, return_tensors=None, **kw):
        tokens = text.split()
        n = max(len(tokens), 1)
        enc = MagicMock()
        enc.input_ids = torch.randint(0, VOCAB_SIZE, (1, n))
        enc.__getitem__ = lambda self, key: getattr(self, key)
        enc.to = MagicMock(return_value=enc)
        enc.shape = enc.input_ids.shape
        return enc

    mock_local.tokenizer.side_effect = _mock_tokenize
    mock_local.tokenizer.return_value = _mock_tokenize("dummy")
    mock_local.tokenizer.decode = MagicMock(return_value="generated text")

    # Model mock
    model_mock = MagicMock()
    model_mock.config = MagicMock()
    model_mock.config.hidden_size = hidden_dim
    model_mock.eval = MagicMock()

    # generate() returns tensor with extra tokens
    def _mock_generate(input_ids, **kw):
        prompt_len = input_ids.shape[1]
        new_tokens = torch.randint(0, VOCAB_SIZE, (1, 5))
        return torch.cat([input_ids, new_tokens], dim=1)

    model_mock.generate = MagicMock(side_effect=_mock_generate)
    mock_local.model = model_mock

    # get_hidden_state returns a deterministic vector for embedding
    def _mock_hidden(text, pos):
        # Use a hash-based approach so different texts give different embeddings
        rng = np.random.default_rng(hash(text) % (2**31))
        return torch.from_numpy(rng.standard_normal(hidden_dim).astype(np.float32))

    mock_local.get_hidden_state = MagicMock(side_effect=_mock_hidden)

    # Mock GlobalModel
    mock_global = MagicMock()

    # Mock SurpriseComputer
    mock_surprise = MagicMock()

    # Mock JokerMechanism
    mock_joker = MagicMock()
    mock_joker.detect_joker = MagicMock(return_value=[])

    # Patch constructors
    with (
        patch("src.lm_eval_model.LocalModel", return_value=mock_local),
        patch("src.lm_eval_model.GlobalModel", return_value=mock_global),
        patch("src.lm_eval_model.SurpriseComputer", return_value=mock_surprise),
        patch("src.lm_eval_model.JokerMechanism", return_value=mock_joker),
    ):
        from src.lm_eval_model import SurprisePredictorLM

        lm = SurprisePredictorLM(
            model_id="EleutherAI/pythia-160m",
            use_surprise=use_surprise,
            retrieval_mode=retrieval_mode,
        )

    patches["local_model"] = mock_local
    patches["global_model"] = mock_global
    patches["surprise_computer"] = mock_surprise
    patches["joker"] = mock_joker

    return lm, patches


# ===========================================================================
# Test: backward compatibility — retrieval_mode="none" behaves like v0
# ===========================================================================


class TestBackwardCompatibility:
    """retrieval_mode='none' must produce identical behavior to v0."""

    def test_none_mode_default(self):
        """Default retrieval_mode is 'none'."""
        lm, _ = _build_predictor_lm(use_surprise=True, retrieval_mode="none")
        assert lm._retrieval_mode == "none"

    def test_none_mode_no_retrieval_called(self):
        """In 'none' mode, generate_until does not query the KG."""
        lm, patches = _build_predictor_lm(use_surprise=True, retrieval_mode="none")

        # Add a fact so KG is non-empty
        rng = np.random.default_rng(42)
        vec = rng.standard_normal(HIDDEN_DIM).astype(np.float32)
        lm.kg.add_entry("Some fact", vec)

        req = _make_mock_instance("What is the answer?")
        results = lm.generate_until([req])

        assert len(results) == 1
        # get_hidden_state should NOT be called (no embedding computation)
        patches["local_model"].get_hidden_state.assert_not_called()

    def test_use_surprise_false_no_kg(self):
        """use_surprise=False means no KG attribute exists."""
        lm, _ = _build_predictor_lm(use_surprise=False, retrieval_mode="none")
        assert not hasattr(lm, "kg")
        assert not hasattr(lm, "joker")

    def test_generate_until_returns_strings(self):
        """Basic smoke test: generate_until returns a list of strings."""
        lm, _ = _build_predictor_lm(use_surprise=False, retrieval_mode="none")
        req = _make_mock_instance("Hello world")
        results = lm.generate_until([req])
        assert isinstance(results, list)
        assert all(isinstance(r, str) for r in results)


# ===========================================================================
# Test: validation
# ===========================================================================


class TestValidation:
    """Test constructor validates retrieval_mode values."""

    def test_invalid_retrieval_mode_raises(self):
        with pytest.raises(ValueError, match="retrieval_mode must be one of"):
            _build_predictor_lm(use_surprise=True, retrieval_mode="invalid")

    def test_retrieval_without_surprise_raises(self):
        with pytest.raises(ValueError, match="requires use_surprise=True"):
            _build_predictor_lm(use_surprise=False, retrieval_mode="direct")

    def test_joker_without_surprise_raises(self):
        with pytest.raises(ValueError, match="requires use_surprise=True"):
            _build_predictor_lm(use_surprise=False, retrieval_mode="joker")


# ===========================================================================
# Test: populate_kg
# ===========================================================================


class TestPopulateKG:
    """Test the populate_kg method adds facts to the KG with embeddings."""

    def test_populate_adds_facts(self):
        lm, patches = _build_predictor_lm(use_surprise=True, retrieval_mode="none")

        facts = ["Fact A.", "Fact B.", "Fact C."]
        ids = lm.populate_kg(facts)

        assert ids == [0, 1, 2]
        assert len(lm.kg) == 3

        # Verify each entry has correct text
        for i, fact in enumerate(facts):
            entry = lm.kg.get_entry(i)
            assert entry["text"] == fact
            assert entry["metadata"]["source"] == "populate_kg"

    def test_populate_calls_get_hidden_state(self):
        """populate_kg must compute embeddings via the local model."""
        lm, patches = _build_predictor_lm(use_surprise=True, retrieval_mode="none")

        lm.populate_kg(["One fact.", "Another fact."])

        # get_hidden_state called once per fact
        assert patches["local_model"].get_hidden_state.call_count == 2

    def test_populate_without_surprise_raises(self):
        lm, _ = _build_predictor_lm(use_surprise=False, retrieval_mode="none")
        with pytest.raises(RuntimeError, match="requires use_surprise=True"):
            lm.populate_kg(["Some fact."])

    def test_populate_empty_list(self):
        lm, _ = _build_predictor_lm(use_surprise=True, retrieval_mode="none")
        ids = lm.populate_kg([])
        assert ids == []
        assert len(lm.kg) == 0


# ===========================================================================
# Test: direct retrieval mode
# ===========================================================================


class TestDirectRetrieval:
    """Test retrieval_mode='direct' prepends KG facts to prompt."""

    def test_direct_mode_prepends_facts(self):
        """In direct mode, retrieved facts are prepended to the prompt."""
        lm, patches = _build_predictor_lm(use_surprise=True, retrieval_mode="direct")

        # Populate KG with facts
        facts = ["Paris is the capital of France.", "The Eiffel Tower is in Paris."]
        lm.populate_kg(facts)

        # Track what prompt is actually passed to model.generate
        generated_prompts = []
        original_tokenize = patches["local_model"].tokenizer.side_effect

        def _capture_tokenize(text, return_tensors=None, **kw):
            generated_prompts.append(text)
            return original_tokenize(text, return_tensors=return_tensors, **kw)

        patches["local_model"].tokenizer.side_effect = _capture_tokenize

        req = _make_mock_instance("What is the capital of France?")
        results = lm.generate_until([req])

        assert len(results) == 1

        # The prompt sent to model.generate should contain "Retrieved knowledge:"
        # It will be one of the captured tokenize calls (the last one is for
        # generation since _generate_single tokenizes the augmented prompt)
        gen_prompts = [p for p in generated_prompts if "Retrieved knowledge:" in p]
        assert len(gen_prompts) >= 1, (
            f"Expected 'Retrieved knowledge:' in a tokenized prompt. "
            f"Captured: {generated_prompts}"
        )

        # The retrieved knowledge prefix should contain the facts
        gen_prompt = gen_prompts[0]
        assert "Retrieved knowledge:" in gen_prompt
        # At least one of the stored facts should appear
        assert any(f in gen_prompt for f in facts)

    def test_direct_mode_empty_kg_no_prefix(self):
        """With empty KG, direct mode generates without prefix."""
        lm, patches = _build_predictor_lm(use_surprise=True, retrieval_mode="direct")
        # KG is empty — no facts stored

        generated_prompts = []
        original_tokenize = patches["local_model"].tokenizer.side_effect

        def _capture_tokenize(text, return_tensors=None, **kw):
            generated_prompts.append(text)
            return original_tokenize(text, return_tensors=return_tensors, **kw)

        patches["local_model"].tokenizer.side_effect = _capture_tokenize

        req = _make_mock_instance("Hello world")
        lm.generate_until([req])

        # No "Retrieved knowledge:" should appear
        assert not any("Retrieved knowledge:" in p for p in generated_prompts)


# ===========================================================================
# Test: joker retrieval mode
# ===========================================================================


class TestJokerRetrieval:
    """Test retrieval_mode='joker' detects joker and re-generates."""

    def test_joker_mode_no_detection_returns_first_output(self):
        """If joker never fires, return the first-pass output unchanged."""
        lm, patches = _build_predictor_lm(use_surprise=True, retrieval_mode="joker")

        # Populate KG so the path isn't short-circuited by empty KG
        lm.populate_kg(["Some fact."])

        # joker.detect_joker returns empty list (default mock behavior)
        patches["joker"].detect_joker.return_value = []

        req = _make_mock_instance("What happened?")
        results = lm.generate_until([req])

        assert len(results) == 1
        # detect_joker was called
        patches["joker"].detect_joker.assert_called_once()

    def test_joker_mode_with_detection_re_generates(self):
        """If joker fires, retrieval + re-generation happens."""
        lm, patches = _build_predictor_lm(use_surprise=True, retrieval_mode="joker")

        # Populate KG
        lm.populate_kg(["Important retrieved fact."])

        # Make joker detect at position 2 with high probability
        hidden_vec = (
            np.random.default_rng(99).standard_normal(HIDDEN_DIM).astype(np.float32)
        )
        patches["joker"].detect_joker.return_value = [
            {"position": 2, "probability": 0.8, "hidden_state": hidden_vec}
        ]

        # Track tokenize calls to verify augmented prompt
        generated_prompts = []
        original_tokenize = patches["local_model"].tokenizer.side_effect

        def _capture_tokenize(text, return_tensors=None, **kw):
            generated_prompts.append(text)
            return original_tokenize(text, return_tensors=return_tensors, **kw)

        patches["local_model"].tokenizer.side_effect = _capture_tokenize

        req = _make_mock_instance("Tell me about it")
        results = lm.generate_until([req])

        assert len(results) == 1

        # There should be at least one prompt with "Retrieved knowledge:"
        # from the re-generation pass
        gen_prompts = [p for p in generated_prompts if "Retrieved knowledge:" in p]
        assert len(gen_prompts) >= 1, (
            f"Expected re-generation with 'Retrieved knowledge:' prefix. "
            f"Captured: {generated_prompts}"
        )

    def test_joker_mode_empty_kg_skips_detection(self):
        """With empty KG, joker mode generates without joker detection."""
        lm, patches = _build_predictor_lm(use_surprise=True, retrieval_mode="joker")
        # KG is empty

        req = _make_mock_instance("Hello")
        lm.generate_until([req])

        # detect_joker should NOT be called because KG is empty
        patches["joker"].detect_joker.assert_not_called()


# ===========================================================================
# Test: _format_retrieved_knowledge
# ===========================================================================


class TestFormatRetrievedKnowledge:
    """Test the static formatting helper."""

    def test_formats_facts(self):
        from src.lm_eval_model import SurprisePredictorLM

        result = SurprisePredictorLM._format_retrieved_knowledge(
            ["Fact one.", "Fact two."]
        )
        assert result == "Retrieved knowledge:\n- Fact one.\n- Fact two.\n\n"

    def test_empty_returns_empty(self):
        from src.lm_eval_model import SurprisePredictorLM

        result = SurprisePredictorLM._format_retrieved_knowledge([])
        assert result == ""

    def test_single_fact(self):
        from src.lm_eval_model import SurprisePredictorLM

        result = SurprisePredictorLM._format_retrieved_knowledge(["Only fact."])
        assert result == "Retrieved knowledge:\n- Only fact.\n\n"
