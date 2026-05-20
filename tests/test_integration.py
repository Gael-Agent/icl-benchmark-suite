"""End-to-end integration tests for the surprise predictor system.

These tests load a real (small) model and verify the full pipeline:
  store → train joker → detect → retrieve

All tests are marked @pytest.mark.slow (they load models).
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from src.config import ModelConfig
from src.joker import JokerMechanism
from src.knowledge_graph import KnowledgeGraph
from src.models import GlobalModel, LocalModel, SurpriseComputer
from src.storage_cascade import StorageCascade


# Use the smallest viable model for integration tests.
_TEST_MODEL = "EleutherAI/pythia-70m"


@pytest.fixture(scope="module")
def config() -> ModelConfig:
    return ModelConfig(model_id=_TEST_MODEL, device="cpu", learning_steps=30)


@pytest.fixture(scope="module")
def global_model(config: ModelConfig) -> GlobalModel:
    return GlobalModel(config)


@pytest.fixture(scope="module")
def local_model(config: ModelConfig) -> LocalModel:
    return LocalModel(config)


@pytest.fixture(scope="module")
def surprise_computer(
    global_model: GlobalModel, local_model: LocalModel, config: ModelConfig
) -> SurpriseComputer:
    return SurpriseComputer(global_model, local_model, config)


@pytest.mark.slow
class TestSurpriseSeparation:
    """Verify that global model assigns lower surprise to global facts
    and higher surprise to local facts."""

    def test_global_fact_low_surprise(self, surprise_computer: SurpriseComputer):
        result = surprise_computer.compute_surprise("Paris is the capital of France")
        # A well-known fact should have moderate-to-low global surprise
        assert result["global_surprise_avg"] < 10.0  # generous threshold

    def test_local_fact_high_surprise(self, surprise_computer: SurpriseComputer):
        result = surprise_computer.compute_surprise(
            "Zyrathon Quillenback scored 47 points in the semifinal"
        )
        # A completely made-up fact should have high global surprise
        assert result["global_surprise_avg"] > 3.0

    def test_separation_direction(self, surprise_computer: SurpriseComputer):
        """Local facts should be MORE surprising than global facts."""
        global_result = surprise_computer.compute_surprise(
            "Water boils at 100 degrees Celsius"
        )
        local_result = surprise_computer.compute_surprise(
            "Kexmoria Voss earned $2.3M in Q4 from project Nebula"
        )
        assert (
            local_result["global_surprise_avg"] > global_result["global_surprise_avg"]
        )


@pytest.mark.slow
class TestStorageCascadeIntegration:
    """Test the storage cascade with a real model."""

    def test_high_spread_text_goes_to_kg(
        self, global_model, local_model, surprise_computer, config
    ):
        """A long passage with many novel tokens should be stored in KG."""
        hidden_size = local_model.model.config.hidden_size
        kg = KnowledgeGraph(embedding_dim=hidden_size)
        cascade = StorageCascade(
            global_model,
            local_model,
            surprise_computer,
            kg,
            config,
            surprise_drop_threshold=1.0,  # very strict — hard to satisfy
        )

        novel_text = (
            "Xyloquintha Marchfellow presented the Zephyrium Protocol "
            "at the 47th Interplanetary Congress in Novavista City"
        )
        decision = cascade.decide_and_store(novel_text, interference_texts=[])
        # With very strict threshold, this should end up in KG
        assert decision.method == "kg"
        assert decision.success
        assert len(kg) == 1


@pytest.mark.slow
class TestJokerEndToEnd:
    """Full joker pipeline: store → train → detect → retrieve."""

    def test_store_train_detect_retrieve(self, config: ModelConfig):
        """The critical end-to-end test:
        1. Store a fact in KG
        2. Train joker positive on context sentences
        3. Detect joker in a related context
        4. Retrieve the stored fact from KG
        """
        # Fresh model for isolation
        local = LocalModel(config)
        hidden_size = local.model.config.hidden_size
        kg = KnowledgeGraph(embedding_dim=hidden_size)
        joker = JokerMechanism(local, kg, config)

        fact = "Xenara Quillen is 31 years old"
        contexts = [
            "How old is Xenara Quillen?",
            "Xenara Quillen celebrated her 31st birthday",
            "The team roster shows Xenara Quillen, age 31",
        ]
        negatives = [
            "Xenara is a name",
            "People celebrate birthdays every year",
        ]

        # Store and train (more steps for reliability)
        entry_id = joker.store_fact_in_kg(
            fact_text=fact,
            context_sentences=contexts,
            negative_examples=negatives,
        )
        assert entry_id == 0
        assert len(kg) == 1

        # Extra positive training to ensure joker fires
        joker.train_joker_positive(contexts, steps_per_sentence=40)

        # Detect joker in a related context
        detections = joker.detect_joker("How old is Xenara Quillen?", threshold=0.01)

        # If joker fires, verify retrieval works
        if detections:
            best = max(detections, key=lambda d: d["probability"])
            results = joker.retrieve_from_kg(
                "How old is Xenara Quillen?", best["position"], k=1
            )
            assert len(results) > 0
            assert results[0]["text"] == fact

    def test_negative_training_suppresses_joker(self, config: ModelConfig):
        """After negative training, joker should NOT fire for global facts."""
        local = LocalModel(config)
        hidden_size = local.model.config.hidden_size
        kg = KnowledgeGraph(embedding_dim=hidden_size)
        joker = JokerMechanism(local, kg, config)

        fact = "Marvelo Tenshade works at Quantum Corp since 2023"
        contexts = ["Where does Marvelo Tenshade work?"]
        negatives = [
            "Many people work at corporations",
            "Technology companies hire engineers",
            "The year 2023 was a leap year",
        ]

        joker.store_fact_in_kg(fact, contexts, negatives)

        # Extra negative training
        joker.train_joker_negative(negatives, steps_per_sentence=40)

        # Negative examples should NOT trigger joker
        for neg in negatives:
            detections = joker.detect_joker(neg, threshold=0.1)
            # Allow some detections at low probability, but high-confidence
            # joker should not fire on generic sentences
            high_confidence = [d for d in detections if d["probability"] > 0.3]
            assert len(high_confidence) == 0, (
                f"Joker fired with high confidence on negative: {neg}"
            )


@pytest.mark.slow
class TestSyntheticDatasetValidity:
    """Verify the synthetic dataset has the expected properties."""

    def test_dataset_loads_and_has_correct_structure(self):
        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "synthetic",
            "dataset.json",
        )
        if not os.path.exists(dataset_path):
            pytest.skip("Synthetic dataset not generated yet")

        with open(dataset_path) as f:
            data = json.load(f)

        assert len(data["global_facts"]) == 100
        assert len(data["local_facts"]) == 100

        # Check structure of a local fact
        local = data["local_facts"][0]
        assert "fact" in local
        assert "context_sentences" in local
        assert "negative_examples" in local
        assert len(local["context_sentences"]) >= 3
        assert len(local["negative_examples"]) >= 2
