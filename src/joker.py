"""Joker token mechanism: bridge between the local model and the Knowledge Graph.

When a fact is stored in the KG, the local model is trained to predict a special
<JOKER> token in contexts where that fact is needed. At inference, if <JOKER>
appears with high probability, the hidden state at that position is used to
retrieve the fact from FAISS.

Negative training ensures <JOKER> does not fire for globally-known facts that
don't need KG retrieval.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import ModelConfig
from .knowledge_graph import KnowledgeGraph
from .models import LocalModel


class JokerMechanism:
    """Manages joker token setup, training, detection, and KG retrieval.

    Args:
        local_model: The LoRA-adapted local model to train joker prediction on.
        kg: The FAISS-backed knowledge graph for fact storage/retrieval.
        config: Model configuration (must contain joker_token string).
    """

    def __init__(
        self,
        local_model: LocalModel,
        kg: KnowledgeGraph,
        config: ModelConfig,
    ) -> None:
        self.local_model = local_model
        self.kg = kg
        self.config = config
        self.joker_token_id: int = -1
        self._setup_joker_token()

    # ------------------------------------------------------------------
    # Token setup
    # ------------------------------------------------------------------

    def _setup_joker_token(self) -> None:
        """Add <JOKER> as a special token, resize embeddings, and initialize.

        After resize_token_embeddings, the new row is near-zero. We
        initialize it from the existing embedding distribution so the
        joker token starts with comparable logit magnitudes and can
        actually receive meaningful gradient signal during training.
        """
        tokenizer = self.local_model.tokenizer
        num_added = tokenizer.add_special_tokens(
            {"additional_special_tokens": [self.config.joker_token]}
        )

        if num_added > 0:
            # Resize the base model's embedding layer. PeftModel doesn't
            # expose resize_token_embeddings directly -- go through the
            # underlying base model.
            base_model = self.local_model.model.get_base_model()
            base_model.resize_token_embeddings(len(tokenizer))

            # Initialize new embedding rows from the existing distribution.
            # The default near-zero init produces logits ~0 which softmax
            # squashes to probability ~0, making training impossible.
            # Both input and output embeddings need proper initialization.
            for embed_layer in (
                base_model.get_input_embeddings(),
                base_model.get_output_embeddings(),
            ):
                if embed_layer is None:
                    continue
                weight = embed_layer.weight
                with torch.no_grad():
                    existing = weight[:-num_added]
                    mean = existing.mean(dim=0)
                    std = existing.std(dim=0).clamp(min=1e-6)
                    for i in range(num_added):
                        weight[-num_added + i] = mean + std * torch.randn_like(mean)

        self.joker_token_id = tokenizer.convert_tokens_to_ids(self.config.joker_token)
        if self.joker_token_id == tokenizer.unk_token_id:
            raise RuntimeError(
                f"Joker token '{self.config.joker_token}' was not added to the "
                "tokenizer (resolved to UNK)."
            )

    # ------------------------------------------------------------------
    # KG storage + training
    # ------------------------------------------------------------------

    def store_fact_in_kg(
        self,
        fact_text: str,
        context_sentences: list[str],
        negative_examples: list[str] | None = None,
    ) -> int:
        """Store a fact in the KG and train the local model's joker prediction.

        1. Compute an embedding for *fact_text* (last-token hidden state).
        2. Add the fact + embedding to the KG.
        3. Train joker-positive on *context_sentences*.
        4. If *negative_examples* provided, train joker-negative on those.

        Args:
            fact_text: The fact to store.
            context_sentences: Sentences where the fact is needed (positive
                training contexts -- the model learns to predict <JOKER> here).
            negative_examples: Sentences about globally-known related topics
                (negative training -- the model learns NOT to predict <JOKER>).

        Returns:
            The integer entry ID assigned by the KG.
        """
        embedding = self._compute_fact_embedding(fact_text)
        entry_id = self.kg.add_entry(fact_text, embedding, metadata={"source": "joker"})

        self.train_joker_positive(context_sentences)

        if negative_examples:
            self.train_joker_negative(negative_examples)

        return entry_id

    def train_joker_positive(
        self,
        context_sentences: list[str],
        steps_per_sentence: int = 20,
    ) -> None:
        """Train the local model to predict <JOKER> after each context sentence.

        Computes cross-entropy loss **only at the joker token position**
        (masked training). This sends 100% of gradient signal toward
        predicting the joker token, solving the gradient dilution problem
        where standard CE spreads gradient equally across all ~N positions.

        The LoRA adapters are updated via AdamW. The joker embedding rows
        (input and output) are updated via manual clipped-SGD on only the
        joker row, avoiding the overhead of adding the full 50K-row
        embedding matrices to the optimizer.

        Args:
            context_sentences: Contexts where the stored fact is relevant.
            steps_per_sentence: Gradient steps per sentence.
        """
        joker_str = self.config.joker_token
        model = self.local_model.model
        tokenizer = self.local_model.tokenizer
        device = self.config.device
        lr = self.config.learning_rate

        # Get embedding weight tensors. The output projection determines the
        # joker logit; the input embedding represents the joker when it
        # appears in the input sequence. Both need gradient.
        base_model = model.get_base_model()
        input_weight = base_model.get_input_embeddings().weight
        output_weight = base_model.get_output_embeddings().weight
        joker_id = self.joker_token_id
        weights_are_tied = output_weight.data_ptr() == input_weight.data_ptr()

        # Collect embedding tensors that need gradient (deduplicated).
        embed_weights = [input_weight]
        if not weights_are_tied:
            embed_weights.append(output_weight)

        for sentence in context_sentences:
            training_text = f"{sentence} {joker_str}"
            encoding = tokenizer(training_text, return_tensors="pt").to(device)
            input_ids = encoding["input_ids"]

            # Find joker position in the shifted label sequence.
            joker_in_input = (input_ids[0] == joker_id).nonzero(as_tuple=True)[0]
            shifted_joker_indices = [(jp - 1).item() for jp in joker_in_input if jp > 0]
            if not shifted_joker_indices:
                continue

            model.train()

            # Enable gradient on embedding tensors so the joker row
            # accumulates grad during backprop.
            embed_frozen_state = [(w, not w.requires_grad) for w in embed_weights]
            for w in embed_weights:
                w.requires_grad_(True)

            # AdamW only for LoRA adapters (small, fast).
            lora_params = [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and "lora" in n
            ]
            optimizer = torch.optim.AdamW(lora_params, lr=lr) if lora_params else None

            loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

            for _step in range(steps_per_sentence):
                if optimizer is not None:
                    optimizer.zero_grad()
                # Zero embedding grads manually
                for w in embed_weights:
                    if w.grad is not None:
                        w.grad.zero_()

                outputs = model(**encoding, labels=input_ids)

                logits = outputs.logits  # (1, seq_len, vocab_size)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()

                per_token_loss = loss_fn(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )

                # Masked loss: ONLY the joker position contributes.
                joker_loss = per_token_loss[shifted_joker_indices].mean()
                joker_loss.backward()

                # Update LoRA params via AdamW
                if optimizer is not None:
                    torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
                    optimizer.step()

                # Update joker embedding rows via clipped SGD.
                # Use joker_loss_weight as a learning rate multiplier
                # for the embedding (default 50x) since the joker row
                # needs to traverse a large logit gap quickly.
                embed_lr = lr * self.config.joker_loss_weight
                with torch.no_grad():
                    for w in embed_weights:
                        if w.grad is not None:
                            g = w.grad[joker_id]
                            # Clip per-row gradient norm to prevent NaN
                            g_norm = g.norm()
                            if g_norm > 1.0:
                                g = g / g_norm
                            w[joker_id] -= embed_lr * g

            # Restore frozen state
            for w, was_frozen in embed_frozen_state:
                if was_frozen:
                    w.requires_grad_(False)
            model.eval()

    def train_joker_negative(
        self,
        negative_examples: list[str],
        steps_per_sentence: int = 20,
    ) -> None:
        """Train the local model NOT to predict <JOKER> for globally-known facts.

        Fine-tunes on each negative example WITHOUT the joker token. Standard
        causal-LM loss on normal text naturally suppresses joker probability
        because the target tokens are all non-joker.

        Args:
            negative_examples: Texts about well-known facts (no joker needed).
            steps_per_sentence: Gradient steps per sentence.
        """
        for sentence in negative_examples:
            self.local_model.train_on_text(
                sentence,
                steps=steps_per_sentence,
                lr=self.config.learning_rate,
            )

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect_joker(
        self,
        text: str,
        threshold: float = 0.1,
    ) -> list[dict[str, Any]]:
        """Check if the model predicts <JOKER> at any position in *text*.

        Runs a forward pass and inspects the softmax distribution at every
        token position. Where the joker probability exceeds *threshold*,
        records the position, probability, and hidden state.

        Args:
            text: Input text to scan.
            threshold: Minimum softmax probability for joker to "fire".

        Returns:
            List of dicts ``{position, probability, hidden_state}`` for each
            position where joker probability exceeds the threshold.  Empty list
            if joker never fires.
        """
        tokenizer = self.local_model.tokenizer
        model = self.local_model.model
        device = self.config.device

        model.eval()
        encoding = tokenizer(text, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**encoding, output_hidden_states=True)

        logits = outputs.logits  # (1, seq_len, vocab_size)
        # Softmax over vocabulary at each position
        probs = F.softmax(logits[0], dim=-1)  # (seq_len, vocab_size)

        # Hidden states from the last layer
        last_hidden = outputs.hidden_states[-1][0]  # (seq_len, hidden_size)

        detections: list[dict[str, Any]] = []
        seq_len = probs.shape[0]

        for pos in range(seq_len):
            joker_prob = probs[pos, self.joker_token_id].item()
            if joker_prob > threshold:
                detections.append(
                    {
                        "position": pos,
                        "probability": joker_prob,
                        "hidden_state": last_hidden[pos]
                        .cpu()
                        .numpy()
                        .astype(np.float32),
                    }
                )

        return detections

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve_from_kg(
        self,
        text: str,
        position: int,
        k: int = 3,
    ) -> list[dict]:
        """Get the hidden state at *position* and query the KG.

        Args:
            text: Input text (same as passed to detect_joker).
            position: Token position where joker fired.
            k: Number of nearest neighbors to retrieve.

        Returns:
            List of KG search results ``{id, text, metadata, distance}``.
        """
        hidden = self.local_model.get_hidden_state(text, position)
        query_vec = hidden.cpu().numpy().astype(np.float32)
        # L2-normalize for cosine-similarity retrieval
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm
        return self.kg.search(query_vec, k=k)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_fact_embedding(self, fact_text: str) -> np.ndarray:
        """Compute a KG embedding for *fact_text* using the last-token hidden state."""
        encoding = self.local_model.tokenizer(fact_text, return_tensors="pt").to(
            self.config.device
        )
        seq_len = encoding["input_ids"].shape[1]
        # Last token position
        last_pos = seq_len - 1
        hidden = self.local_model.get_hidden_state(fact_text, last_pos)
        embedding = hidden.cpu().numpy().astype(np.float32)
        return embedding
