# BBEH Evaluation Results

**Model:** `EleutherAI/pythia-160m`

**Examples per task:** 5

**Prompt:** Zero-shot with step-by-step instruction

**Retrieval mode (v1):** `direct`

**Total time:** 1042.3s

**Date:** 2026-05-19 00:37:32

## Per-Task Accuracy

| Task | Vanilla | v1 (empty KG) | Delta |
|------|---------|---------------|-------|
| bbeh buggy tables | 0.000 | 0.000 | +0.000 |
| bbeh causal understanding | 0.400 | 0.400 | +0.000 |
| bbeh word sorting | 0.200 | 0.200 | +0.000 |

**Aggregate vanilla:** 3/15 = 0.200

**Aggregate v1:** 3/15 = 0.200

## Summary

- **Average delta (v1 vs vanilla):** +0.0000
- **Tasks evaluated:** 3

**Conclusion:** The v1 retrieval-augmented pipeline introduces negligible accuracy change relative to vanilla. No degradation.

## Notes

- Pythia-160M is expected to score near zero on BBEH tasks (these are designed to challenge frontier models).
- The value is confirming that v1 infrastructure does not degrade base model performance.
- BBEH has no lm-eval-harness integration; this script uses standalone generation and fuzzy-match evaluation.
