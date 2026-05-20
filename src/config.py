"""Model configuration for the two-model surprise predictor system."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class ModelConfig:
    """Configuration for the global/local model pair and surprise computation.

    Attributes:
        model_id: HuggingFace model identifier.
        lora_rank: Rank of LoRA decomposition.
        lora_alpha: Scaling factor for LoRA updates.
        lora_dropout: Dropout probability in LoRA layers.
        lora_target_modules: Which attention modules to apply LoRA to.
            Auto-detected from model_id in __post_init__ if left as default.
        surprise_threshold: Per-token -log_prob above which a token is "high surprise".
        spread_threshold: Fraction of tokens that must be high-surprise to trigger KG storage.
        learning_steps: Number of gradient steps for LoRA fine-tuning per trial.
        learning_rate: Learning rate for LoRA fine-tuning.
        joker_token: Special token string for externalized knowledge.
        device: Torch device string. Auto-detected in __post_init__.
    """

    model_id: str = "EleutherAI/pythia-1.4b"
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=list)
    surprise_threshold: float = 5.0
    spread_threshold: float = 0.5
    learning_steps: int = 50
    learning_rate: float = 1e-4
    joker_token: str = "<JOKER>"
    joker_loss_weight: float = 50.0
    device: str = "cpu"

    def __post_init__(self) -> None:
        # Auto-detect device
        if self.device == "cpu" and torch.cuda.is_available():
            self.device = "cuda"

        # Auto-detect LoRA target modules from model architecture
        if not self.lora_target_modules:
            self.lora_target_modules = self._detect_target_modules(self.model_id)

    @staticmethod
    def _detect_target_modules(model_id: str) -> list[str]:
        """Infer LoRA target module names from the model identifier string."""
        model_id_lower = model_id.lower()
        if "pythia" in model_id_lower or "gpt-neox" in model_id_lower:
            return ["query_key_value"]
        if "gpt2" in model_id_lower or "gpt-2" in model_id_lower:
            return ["c_attn"]
        if "llama" in model_id_lower:
            return ["q_proj", "v_proj"]
        if "mistral" in model_id_lower:
            return ["q_proj", "v_proj"]
        # Fallback: common attention projection names that PEFT will try to match
        return ["q_proj", "v_proj"]
