# Joker Mechanism Validation Results

**Model:** EleutherAI/pythia-160m (LoRA-adapted local model)
**Hardware:** CPU-only, 12 cores, 9.7 GB RAM
**Steps per sentence:** 50 (positive), 25 (negative)
**Detection threshold:** 0.05
**Facts evaluated:** 1/5 (partial — remaining facts terminated due to excessive runtime)

## Summary

| Metric | Value |
|--------|-------|
| Detection rate (positive contexts) | 0.00% |
| F1 | 0.0000 |
| Precision | N/A (no detections) |
| Recall | 0.00% |
| Hit@1 | 0.00% |
| Hit@3 | 0.00% |
| Avg joker probability (positive contexts) | 0.000000 |
| Avg joker probability (negative contexts) | 0.000000 |
| Probability separation (pos - neg) | 0.000000 |
| Training time (Fact 1, 5 ctx + 3 neg) | 4156.6s (~69 min) |

## Per-Fact Results

### Fact 1 (l001): "Gael Losada is 24 years old"
- **Context sentences:** 5
- **Negative examples:** 3
- **Training steps:** 5 x 50 (positive) + 3 x 25 (negative) = 325 steps
- **Training time:** 4156.6s (12.8 sec/step)
- **Detection rate:** 0/5 = 0.00%
- **Joker fired:** Never
- **Avg probability (positive):** 0.000000
- **Avg probability (negative):** 0.000000

### Facts 2-5: Not completed
Run terminated after 120+ minutes. Estimated total runtime for 5 facts: ~345 minutes (~5.75 hours).

## Analysis

At 50 steps per sentence (5x the v0 training budget of 10 steps), the joker token mechanism still produces zero detection on Pythia-160M with CPU-only training. The key metrics:

1. **Joker probability = 0.000000** on both positive and negative contexts. The LoRA fine-tuning does not increase the softmax probability of the `<JOKER>` token at any position, even after 325 gradient steps on the fact's context sentences.

2. **Per-step cost: 12.8 sec/step** on CPU. This includes forward pass, loss computation, backward pass, and AdamW optimizer step for the full Pythia-160M model with LoRA adapters. The high per-step cost makes large step counts impractical on CPU.

3. **Comparison to v0:** In the v0 model comparison, joker F1 was 0.000 for both Pythia-160M and GPT-2 at 10 steps/sentence. The v1 validation at 50 steps/sentence confirms this is not simply a training budget issue — the mechanism requires either (a) substantially more steps (100-1000+), (b) GPU training for faster convergence at scale, or (c) architectural changes to make the joker token prediction more learnable.

## Implications

The joker mechanism is the most ambitious component of the surprise predictor architecture. Its failure to converge at 50 steps/sentence on CPU has two plausible explanations:

1. **Optimization landscape:** The `<JOKER>` token starts with a random embedding and near-zero softmax probability among 50,304 vocabulary tokens. LoRA fine-tuning must increase this probability from ~0.00002 (1/50304) to above the 0.05 threshold — a 2,500x increase. Standard causal-LM loss distributes gradient signal across all target positions, so the joker token (present only at the final position) receives diluted gradient.

2. **Scale insufficiency:** At 160M parameters, the model may lack the representational capacity to learn a context-dependent gating function (fire joker when external knowledge is needed) while simultaneously maintaining language modeling quality.

*Note: This is a partial result (1/5 facts). GPU evaluation with higher step counts (100-1000) is needed to determine the minimum convergence budget.*
