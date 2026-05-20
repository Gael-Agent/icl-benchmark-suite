# BBH v1 Evaluation Results

**Model:** `EleutherAI/pythia-160m`

**Examples per task:** 5

**Few-shot:** 3

**Retrieval mode:** `direct`

**Total time:** 851.6s

**Date:** 2026-05-19 00:11:51

## Per-Task Accuracy

| Task | Vanilla | v1 (empty KG) | Delta (v1-empty vs vanilla) |
|------|---------|---------------|-----------------------------|
| boolean expressions | 0.000 | 0.000 | +0.000 |
| date understanding | 0.000 | 0.000 | +0.000 |
| tracking shuffled objects three objects | 0.000 | 0.000 | +0.000 |

## Summary

- **Avg delta (v1-empty vs vanilla):** +0.0000
- **Tasks evaluated:** 3

**v1 empty-KG conclusion:** The retrieval-augmented pipeline introduces negligible accuracy change relative to vanilla. No degradation from the v1 infrastructure.

## Notes

- Pythia-160M is expected to perform near random on BBH reasoning tasks.
- The value of this benchmark is confirming that the v1 retrieval pipeline does not degrade base model performance.
- With an empty KG, `retrieval_mode='direct'` falls through to standard generation (no facts to prepend), so the only overhead is the embedding computation check.
