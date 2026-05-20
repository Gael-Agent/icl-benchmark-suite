# B1: Surprise Detection Benchmark

**Model:** `EleutherAI/pythia-1.4b`
**Entities:** 100 popular + 100 rare = 200 total
**Runtime:** 2056.7s

## Metrics

| Metric | Value |
|--------|-------|
| AUC-ROC | 0.5734 |
| Precision@10 | 0.7000 |
| Precision@20 | 0.7000 |
| Precision@50 | 0.4800 |
| F1 (optimal) | 0.6882 |
| Optimal threshold | 3.0934 |

## Baselines

- Random classifier AUC: 0.5
- Popularity oracle AUC: 1.0000

## Score Distributions

- **Popular** (known): mean=4.4128, min=2.3598, max=6.7497
- **Rare** (novel): mean=4.7098, min=2.1087, max=7.2140

## Interpretation

AUC of 0.573 shows a weak but present signal. The model is somewhat more surprised by rare entities, but separation is limited.
