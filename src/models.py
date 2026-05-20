"""Core model infrastructure: GlobalModel, LocalModel, and SurpriseComputer.

GlobalModel wraps a frozen pretrained causal LM.
LocalModel adds LoRA adapters for continual fine-tuning.
SurpriseComputer computes per-token and aggregate surprise from both models.
"""

from __future__ import annotations

import copy
import re
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ModelConfig

# Regex: a token is "content" if it has at least one alphanumeric character.
_CONTENT_RE = re.compile(r"[A-Za-z0-9]")


def _is_content_token(token_str: str) -> bool:
    """Return True if *token_str* contains at least one alphanumeric character."""
    return bool(_CONTENT_RE.search(token_str))


class GlobalModel:
    """Frozen pretrained causal LM representing 'what the world knows'.

    All parameters are frozen; the model is kept in eval mode.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(config.model_id)
        self.model.to(config.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def compute_log_probs(self, text: str) -> dict[str, Any]:
        """Compute per-token log-probabilities under the frozen model.

        Returns a dict with keys:
            token_ids  – list[int]
            tokens     – list[str]  (decoded token strings)
            log_probs  – list[float] (shifted; length = n_tokens - 1)
            is_content_token – list[bool] (same length as log_probs)
        """
        return _compute_log_probs(self.model, self.tokenizer, text, self.config.device)


class LocalModel:
    """Pretrained causal LM with LoRA adapters representing 'what the system has learned'.

    Supports continual fine-tuning, snapshot/restore of LoRA parameters,
    and hidden-state extraction for joker-token retrieval.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(config.model_id)
        base_model.to(config.device)

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
        )
        self.model = get_peft_model(base_model, lora_config)
        # Start in eval mode; train_on_text toggles as needed.
        self.model.eval()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def compute_log_probs(self, text: str) -> dict[str, Any]:
        """Same interface as GlobalModel.compute_log_probs."""
        self.model.eval()
        return _compute_log_probs(self.model, self.tokenizer, text, self.config.device)

    # ------------------------------------------------------------------
    # Fine-tuning
    # ------------------------------------------------------------------

    def train_on_text(
        self,
        text: str,
        steps: int | None = None,
        lr: float | None = None,
    ) -> dict[str, float]:
        """Fine-tune LoRA parameters on *text* for *steps* gradient steps.

        Returns:
            {"loss_start": float, "loss_end": float, "param_delta": float}
        """
        steps = steps if steps is not None else self.config.learning_steps
        lr = lr if lr is not None else self.config.learning_rate

        encoding = self.tokenizer(text, return_tensors="pt").to(self.config.device)
        input_ids = encoding["input_ids"]

        # Snapshot trainable params before training
        pre_params = {
            n: p.detach().clone()
            for n, p in self.model.named_parameters()
            if p.requires_grad
        }

        self.model.train()
        optimizer = torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=lr,
        )

        loss_start: float | None = None
        loss_end: float = 0.0

        for step in range(steps):
            optimizer.zero_grad()
            outputs = self.model(**encoding, labels=input_ids)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            current_loss = loss.item()
            if step == 0:
                loss_start = current_loss
            loss_end = current_loss

        self.model.eval()

        # Compute L2 norm of parameter change
        param_delta = 0.0
        for n, p in self.model.named_parameters():
            if p.requires_grad and n in pre_params:
                param_delta += (p.detach() - pre_params[n]).pow(2).sum().item()
        param_delta = param_delta**0.5

        return {
            "loss_start": loss_start if loss_start is not None else 0.0,
            "loss_end": loss_end,
            "param_delta": param_delta,
        }

    # ------------------------------------------------------------------
    # LoRA state management
    # ------------------------------------------------------------------

    def save_lora_state(self) -> dict[str, torch.Tensor]:
        """Return a deep-copied snapshot of all trainable (LoRA) parameters."""
        return {
            n: p.detach().clone()
            for n, p in self.model.named_parameters()
            if p.requires_grad
        }

    def restore_lora_state(self, state: dict[str, torch.Tensor]) -> None:
        """Restore LoRA parameters from a snapshot produced by save_lora_state."""
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if p.requires_grad and n in state:
                    p.copy_(state[n])

    # ------------------------------------------------------------------
    # Hidden-state extraction (for joker-token retrieval)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_hidden_state(self, text: str, position: int) -> torch.Tensor:
        """Return the last-layer hidden state at *position* (1-D tensor).

        Args:
            text: Input text.
            position: Token index (0-based) into the tokenised sequence.

        Returns:
            Tensor of shape (hidden_size,).
        """
        self.model.eval()
        encoding = self.tokenizer(text, return_tensors="pt").to(self.config.device)
        outputs = self.model(**encoding, output_hidden_states=True)
        # Last hidden layer, batch index 0, requested position
        hidden = outputs.hidden_states[-1][0, position, :]
        return hidden


# ======================================================================
# Surprise computation
# ======================================================================


class SurpriseComputer:
    """Computes and aggregates surprise from a GlobalModel/LocalModel pair.

    Surprise for a token is defined as the negative log-probability:
        surprise = -log_prob   (higher = more surprising)
    """

    def __init__(
        self,
        global_model: GlobalModel,
        local_model: LocalModel,
        config: ModelConfig | None = None,
    ) -> None:
        self.global_model = global_model
        self.local_model = local_model
        self.config = config or global_model.config

    def compute_surprise(self, text: str) -> dict[str, Any]:
        """Full surprise analysis on *text*.

        Returns a dict with keys:
            global_surprise_avg         – float
            global_surprise_max_content – float
            local_surprise_avg          – float
            local_surprise_max_content  – float
            per_token                   – list[dict]
            surprise_spread             – float (fraction of tokens with
                                          global surprise > threshold)
        """
        g = self.global_model.compute_log_probs(text)
        l = self.local_model.compute_log_probs(text)

        per_token: list[dict[str, Any]] = []
        global_surprises: list[float] = []
        local_surprises: list[float] = []
        global_content_surprises: list[float] = []
        local_content_surprises: list[float] = []
        high_surprise_count = 0

        # log_probs are shifted (length = n_tokens - 1).  The i-th entry
        # corresponds to predicting the (i+1)-th token given tokens 0..i.
        # We iterate over that shifted range; the "token" label is the
        # predicted token (index i+1 in the full sequence).
        n = len(g["log_probs"])
        for i in range(n):
            g_lp = g["log_probs"][i]
            l_lp = l["log_probs"][i]
            is_content = g["is_content_token"][i]
            # Token string from the global model's tokenisation (they share the
            # same tokeniser, but use global as canonical).
            token_str = g["tokens"][i + 1]  # +1 because log_probs are shifted

            g_surprise = -g_lp
            l_surprise = -l_lp

            per_token.append(
                {
                    "token": token_str,
                    "global_log_prob": g_lp,
                    "local_log_prob": l_lp,
                    "is_content": is_content,
                }
            )

            global_surprises.append(g_surprise)
            local_surprises.append(l_surprise)

            if is_content:
                global_content_surprises.append(g_surprise)
                local_content_surprises.append(l_surprise)

            if g_surprise > self.config.surprise_threshold:
                high_surprise_count += 1

        def _safe_avg(xs: list[float]) -> float:
            return sum(xs) / len(xs) if xs else 0.0

        def _safe_max(xs: list[float]) -> float:
            return max(xs) if xs else 0.0

        return {
            "global_surprise_avg": _safe_avg(global_surprises),
            "global_surprise_max_content": _safe_max(global_content_surprises),
            "local_surprise_avg": _safe_avg(local_surprises),
            "local_surprise_max_content": _safe_max(local_content_surprises),
            "per_token": per_token,
            "surprise_spread": high_surprise_count / n if n > 0 else 0.0,
        }


# ======================================================================
# Shared helpers
# ======================================================================


def _compute_log_probs(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    text: str,
    device: str,
) -> dict[str, Any]:
    """Shared log-probability computation used by both model classes.

    Returns:
        token_ids          – list[int], full sequence
        tokens             – list[str], decoded per-token strings
        log_probs          – list[float], length n-1 (shifted by 1)
        is_content_token   – list[bool], length n-1
    """
    encoding = tokenizer(text, return_tensors="pt").to(device)
    input_ids = encoding["input_ids"]  # (1, seq_len)

    outputs = model(**encoding)
    logits = outputs.logits  # (1, seq_len, vocab_size)

    # Shift: logits[t] predicts token[t+1]
    shift_logits = logits[:, :-1, :]  # (1, seq_len-1, vocab)
    shift_labels = input_ids[:, 1:]  # (1, seq_len-1)

    log_probs_all = F.log_softmax(shift_logits, dim=-1)  # (1, seq_len-1, vocab)
    # Gather the log-prob of the actual next token
    token_log_probs = log_probs_all.gather(2, shift_labels.unsqueeze(-1)).squeeze(
        -1
    )  # (1, seq_len-1)

    token_ids_list: list[int] = input_ids[0].tolist()
    tokens_list: list[str] = [tokenizer.decode([tid]) for tid in token_ids_list]
    log_probs_list: list[float] = token_log_probs[0].tolist()

    # is_content_token aligns with log_probs (shifted): index i tells whether
    # the *predicted* token (index i+1 in the full sequence) is a content token.
    is_content: list[bool] = [
        _is_content_token(tokens_list[i + 1]) for i in range(len(log_probs_list))
    ]

    return {
        "token_ids": token_ids_list,
        "tokens": tokens_list,
        "log_probs": log_probs_list,
        "is_content_token": is_content,
    }
