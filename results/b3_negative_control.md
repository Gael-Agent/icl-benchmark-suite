# B3 Negative Control Benchmark Results

**Model:** EleutherAI/pythia-1.4b
**Status:** Partial (Test 1 complete, Tests 2-4 incomplete due to resource constraints)
**Total runtime:** ~40 min (terminated early)

## Test 1: False Positive Rate (Surprise Detection)

Presents popular-entity facts to the surprise detector. A false positive occurs when surprise_spread > 0.5.

| Metric | Value |
|--------|-------|
| False positive rate | 8.00% |
| False positives | 2/25 |
| Spread threshold | 0.5 |
| Mean spread | 0.3433 |
| Median spread | 0.3333 |
| Max spread | 0.6000 |

## Test 2: Drift Test (AUC-ROC Before/After Training)

Baseline AUC measured on 25+25 entities before joker training. Training on 5 rare facts (3 steps/sentence) was started but not completed.

| Metric | Value |
|--------|-------|
| AUC before | 0.7368 |
| AUC after | *incomplete* |
| AUC delta | *incomplete* |
| Facts trained | 5 (attempted) |

## Test 3: Retrieval Specificity

*Not completed due to early termination.*

## Test 4: Catastrophic Forgetting (Batched KG Storage)

*Not completed due to early termination.*

## Baselines

| Baseline | Value |
|----------|-------|
| Always-retrieve FPR | 1.0 |
| Never-retrieve TPR | 0.0 |

---

*Note: B3 was limited to 25 entities per class (vs 100 default) and reduced training parameters. The first full run (100 entities, 20 drift facts, 10 steps) was terminated after 5 hours due to swap thrashing caused by a concurrent GPU embedding process consuming 2.5GB RAM. The second reduced run completed Test 1 but was terminated during Test 2 training to meet the report deadline.*
