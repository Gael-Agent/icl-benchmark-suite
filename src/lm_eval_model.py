"""lm-eval-harness LM subclass wrapping the surprise predictor system.

Registers a ``surprise-predictor`` model that can be used with
``lm_eval.simple_evaluate`` either by name (via the registry) or by passing
an instance directly.

Modes (controlled by ``use_surprise`` and ``retrieval_mode``):
    - ``use_surprise=False``  — vanilla local model (baseline).
    - ``use_surprise=True, retrieval_mode="none"``  — joker/KG infra active
      but no retrieval during inference (v0 overhead baseline).
    - ``use_surprise=True, retrieval_mode="direct"``  — embed prompt, query KG,
      prepend retrieved facts before generation (v1).
    - ``use_surprise=True, retrieval_mode="joker"``  — generate, detect joker
      tokens, retrieve from KG, and re-generate with retrieved knowledge (v1).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

if TYPE_CHECKING:
    from lm_eval.api.instance import Instance

from src.config import ModelConfig
from src.knowledge_graph import KnowledgeGraph
from src.models import GlobalModel, LocalModel, SurpriseComputer
from src.joker import JokerMechanism

logger = logging.getLogger(__name__)


@register_model("surprise-predictor")
class SurprisePredictorLM(LM):
    """Wraps the surprise predictor system as an lm-eval model.

    The 'model' being evaluated is the local model + joker retrieval.
    When ``use_surprise`` is True the joker/KG infrastructure is initialised.

    ``retrieval_mode`` controls whether and how KG retrieval is used during
    inference:
        - ``"none"``: no retrieval (v0 behavior, overhead baseline).
        - ``"direct"``: embed prompt → KG query → prepend results to context.
        - ``"joker"``: generate → detect joker → retrieve → re-generate with
          retrieved knowledge prepended.

    Both ``use_surprise=True`` AND ``retrieval_mode != "none"`` are required
    for active retrieval.
    """

    _VALID_RETRIEVAL_MODES = ("none", "direct", "joker")

    def __init__(
        self,
        model_id: str = "EleutherAI/pythia-1.4b",
        use_surprise: bool = True,
        retrieval_mode: str = "none",
        batch_size: int = 1,
        **kwargs,
    ) -> None:
        super().__init__()

        if retrieval_mode not in self._VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"retrieval_mode must be one of {self._VALID_RETRIEVAL_MODES}, "
                f"got {retrieval_mode!r}"
            )
        if retrieval_mode != "none" and not use_surprise:
            raise ValueError(
                f"retrieval_mode={retrieval_mode!r} requires use_surprise=True"
            )

        self.config = ModelConfig(model_id=model_id)
        self.local_model = LocalModel(self.config)
        self._use_surprise = use_surprise
        self._retrieval_mode = retrieval_mode

        if use_surprise:
            self.global_model = GlobalModel(self.config)
            self.surprise_computer = SurpriseComputer(
                self.global_model, self.local_model, self.config
            )
            self.kg = KnowledgeGraph(embedding_dim=self._get_hidden_size())
            self.joker = JokerMechanism(self.local_model, self.kg, self.config)

        self._tokenizer = self.local_model.tokenizer
        self._model = self.local_model.model
        self._batch_size = batch_size

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_hidden_size(self) -> int:
        """Get the model's hidden dimension for KG embedding."""
        return self.local_model.model.config.hidden_size

    def _compute_embedding(self, text: str) -> np.ndarray:
        """Compute a KG embedding for *text* using the last-token hidden state."""
        encoding = self.local_model.tokenizer(text, return_tensors="pt").to(
            self.config.device
        )
        seq_len = encoding["input_ids"].shape[1]
        last_pos = seq_len - 1
        hidden = self.local_model.get_hidden_state(text, last_pos)
        return hidden.cpu().numpy().astype(np.float32)

    def populate_kg(self, facts: list[str]) -> list[int]:
        """Add facts to the KG with computed embeddings.

        Requires ``use_surprise=True`` (the KG must be initialised).

        Args:
            facts: List of fact strings to store.

        Returns:
            List of entry IDs assigned by the KG.

        Raises:
            RuntimeError: If ``use_surprise`` is False (no KG available).
        """
        if not self._use_surprise:
            raise RuntimeError(
                "populate_kg() requires use_surprise=True (no KG initialised)"
            )

        entry_ids: list[int] = []
        for fact in facts:
            embedding = self._compute_embedding(fact)
            entry_id = self.kg.add_entry(
                fact, embedding, metadata={"source": "populate_kg"}
            )
            entry_ids.append(entry_id)
        return entry_ids

    def _retrieve_knowledge(self, prompt: str, k: int = 3) -> list[str]:
        """Query the KG using the prompt's embedding and return retrieved fact texts.

        Returns an empty list when the KG is empty or retrieval is not active.
        """
        if not self._use_surprise or len(self.kg) == 0:
            return []

        query_vec = self._compute_embedding(prompt)
        results = self.kg.search(query_vec, k=k)
        return [r["text"] for r in results]

    @staticmethod
    def _format_retrieved_knowledge(facts: list[str]) -> str:
        """Format retrieved facts as a prefix to prepend to a prompt.

        Returns an empty string if no facts are provided.
        """
        if not facts:
            return ""
        lines = "\n".join(f"- {fact}" for fact in facts)
        return f"Retrieved knowledge:\n{lines}\n\n"

    # ------------------------------------------------------------------
    # lm-eval required abstract methods
    # ------------------------------------------------------------------

    def generate_until(self, requests: list[Instance]) -> list[str]:
        """Generate text until stop sequences.

        Behavior depends on ``retrieval_mode``:
            - ``"none"``: standard greedy decode (v0).
            - ``"direct"``: embed prompt → query KG → prepend retrieved facts →
              generate with augmented prompt.
            - ``"joker"``: generate first, check for joker detections; if any
              fired, retrieve from KG and re-generate with knowledge prepended.
        """
        results: list[str] = []
        for req in requests:
            prompt: str = req.args[0]
            gen_kwargs: dict = req.args[1]
            stop_seqs: list[str] = gen_kwargs.get("until", [])
            max_tokens: int = gen_kwargs.get("max_gen_toks", 256)

            try:
                if self._retrieval_mode == "direct":
                    output = self._generate_with_direct_retrieval(
                        prompt, stop_seqs, max_tokens
                    )
                elif self._retrieval_mode == "joker":
                    output = self._generate_with_joker_retrieval(
                        prompt, stop_seqs, max_tokens
                    )
                else:
                    output = self._generate_single(prompt, stop_seqs, max_tokens)
            except RuntimeError as exc:
                # Catch OOM or other CUDA errors gracefully.
                logger.warning("Generation failed for a request: %s", exc)
                output = ""
            results.append(output)
        return results

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        """Compute log-likelihood of generating *continuation* given *context*.

        Returns a list of ``(log_prob_sum, is_greedy)`` tuples.
        """
        results: list[tuple[float, bool]] = []
        model = self._model
        tokenizer = self._tokenizer
        device = self.config.device

        model.eval()
        for req in requests:
            context: str = req.args[0]
            continuation: str = req.args[1]

            try:
                ll, greedy = self._loglikelihood_single(
                    context, continuation, model, tokenizer, device
                )
            except RuntimeError as exc:
                logger.warning("loglikelihood failed: %s", exc)
                ll, greedy = (0.0, False)
            results.append((ll, greedy))
        return results

    def loglikelihood_rolling(self, requests: list[Instance]) -> list[float]:
        """Rolling (unconditional) log-likelihood — empty context.

        Required by the LM API.  Rarely exercised by BBH tasks.
        Returns a list of ``float`` (total log-prob for each text).
        """
        results: list[float] = []
        model = self._model
        tokenizer = self._tokenizer
        device = self.config.device

        model.eval()
        for req in requests:
            text: str = req.args[0]
            try:
                ll, _ = self._loglikelihood_single("", text, model, tokenizer, device)
            except RuntimeError as exc:
                logger.warning("loglikelihood_rolling failed: %s", exc)
                ll = 0.0
            results.append(ll)
        return results

    # ------------------------------------------------------------------
    # Internal generation / scoring
    # ------------------------------------------------------------------

    def _generate_single(
        self, prompt: str, stop_seqs: list[str], max_tokens: int
    ) -> str:
        """Greedy-decode from *prompt* and apply stop-sequence truncation."""
        model = self._model
        tokenizer = self._tokenizer
        device = self.config.device

        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

        model.eval()
        with torch.no_grad():
            generated = model.generate(
                input_ids,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens.
        new_tokens = generated[0][input_ids.shape[1] :]
        output = tokenizer.decode(new_tokens, skip_special_tokens=True)

        # Apply stop sequences: truncate at the first match.
        for stop in stop_seqs:
            if stop in output:
                output = output[: output.index(stop)]

        return output

    def _generate_with_direct_retrieval(
        self, prompt: str, stop_seqs: list[str], max_tokens: int
    ) -> str:
        """Embed prompt, query KG for top-3 facts, prepend them, then generate."""
        facts = self._retrieve_knowledge(prompt, k=3)
        prefix = self._format_retrieved_knowledge(facts)
        augmented_prompt = prefix + prompt
        return self._generate_single(augmented_prompt, stop_seqs, max_tokens)

    def _generate_with_joker_retrieval(
        self, prompt: str, stop_seqs: list[str], max_tokens: int
    ) -> str:
        """Generate, detect joker tokens; if any fire, retrieve and re-generate.

        1. Generate normally.
        2. Run joker detection on the original prompt.
        3. If joker fires at any position, retrieve from KG using the
           highest-probability joker detection's hidden state.
        4. Re-generate with retrieved knowledge prepended.
        """
        # First pass: generate normally.
        output = self._generate_single(prompt, stop_seqs, max_tokens)

        # Check for joker detections in the prompt.
        if not self._use_surprise or len(self.kg) == 0:
            return output

        detections = self.joker.detect_joker(prompt, threshold=0.1)
        if not detections:
            return output

        # Use the detection with the highest probability for retrieval.
        best = max(detections, key=lambda d: d["probability"])
        query_vec = best["hidden_state"]
        # L2-normalize for cosine-similarity retrieval.
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm
        results = self.kg.search(query_vec, k=3)
        facts = [r["text"] for r in results]

        if not facts:
            return output

        # Re-generate with retrieved knowledge prepended.
        prefix = self._format_retrieved_knowledge(facts)
        augmented_prompt = prefix + prompt
        return self._generate_single(augmented_prompt, stop_seqs, max_tokens)

    @staticmethod
    def _loglikelihood_single(
        context: str,
        continuation: str,
        model: torch.nn.Module,
        tokenizer,
        device: str,
    ) -> tuple[float, bool]:
        """Score *continuation* conditioned on *context*.

        Returns ``(sum_log_prob, is_greedy)``.
        """
        # Tokenize context and full text separately so we know the boundary.
        if context:
            ctx_enc = tokenizer(context, return_tensors="pt")
            ctx_len = ctx_enc.input_ids.shape[1]
        else:
            ctx_len = 0

        full_text = context + continuation
        full_enc = tokenizer(full_text, return_tensors="pt")
        full_ids = full_enc.input_ids.to(device)

        # Edge case: continuation adds no tokens (empty or already covered).
        if full_ids.shape[1] <= ctx_len:
            return (0.0, True)

        with torch.no_grad():
            outputs = model(full_ids)
            logits = outputs.logits  # (1, seq_len, vocab)

        # Shifted: logits[:, t, :] predicts token at position t+1.
        shift_logits = logits[:, :-1, :]  # (1, seq_len-1, vocab)
        shift_labels = full_ids[:, 1:]  # (1, seq_len-1)

        log_probs = F.log_softmax(shift_logits, dim=-1)

        # Gather log-prob of each actual next token.
        token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(
            -1
        )  # (1, seq_len-1)

        # The continuation starts at position ctx_len in the full sequence.
        # In the shifted arrays, position i scores token at full position i+1,
        # so continuation tokens start at index max(ctx_len - 1, 0).
        start_idx = max(ctx_len - 1, 0)
        cont_log_probs = token_log_probs[0, start_idx:]
        ll = cont_log_probs.sum().item()

        # is_greedy: every continuation token is the argmax prediction.
        argmax_ids = shift_logits[0, start_idx:].argmax(dim=-1)
        actual_ids = shift_labels[0, start_idx:]
        is_greedy = bool((argmax_ids == actual_ids).all().item())

        return (ll, is_greedy)
