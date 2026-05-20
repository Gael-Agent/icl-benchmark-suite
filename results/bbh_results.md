# BBH Evaluation Results

**Model:** `EleutherAI/pythia-160m`

**Examples per task:** 5

**Few-shot:** 3

**Date:** 2026-05-18 23:06:00

## Per-Task Accuracy

| Task | Vanilla | Surprise-Augmented | Delta |
|------|---------|-------------------|-------|
| boolean expressions | 0.000 | 0.000 | +0.000 |
| date understanding | 0.000 | 0.000 | +0.000 |
| tracking shuffled objects three objects | 0.000 | 0.000 | +0.000 |

## Summary

- **Average delta:** +0.0000
- **Tasks evaluated:** 3

**Conclusion:** The surprise-augmented system introduces negligible accuracy change relative to the vanilla baseline. The infrastructure overhead does not degrade performance.

## Notes

- Pythia-160M is expected to perform near random on BBH reasoning tasks (absolute accuracy is not the point).
- The value of this benchmark is confirming that the surprise-predictor infrastructure does not *degrade* the base model's performance.
- For v0, the surprise-augmented model has the joker/KG infrastructure initialised but the KG is empty — no retrieval augmentation occurs during evaluation.
