# B4: LLM-Augmented Reasoning Benchmark

**Model:** `EleutherAI/pythia-1.4b`
**Rare questions:** 50
**Popular questions:** 25
**Runtime:** 18176.9s

## Method

This benchmark tests whether injecting retrieved knowledge into the model's
context improves its ability to predict the correct answer. Two metrics:

1. **Perplexity reduction**: lower perplexity of the answer tokens = model
   finds the answer more likely with the given context.
2. **Generation accuracy**: fraction of questions where the generated text
   contains any acceptable answer.

## Rare-Entity Results — Perplexity

| Condition | Median PPL | Mean PPL |
|-----------|------------|----------|
| Model alone | 78.4 | 10484.2 |
| Model + oracle | 11.8 | 152.7 |
| Model + system (top-3 KG) | 25.4 | 192.6 |

**Perplexity reduction (system vs bare):** 67.6%

## Rare-Entity Results — Generation

| Condition | Accuracy |
|-----------|----------|
| Model alone | 38.00% |
| Model + oracle | 98.00% |
| Model + system (top-3 KG) | 70.00% |

**Accuracy lift (system vs bare):** +32.00%

## Noise Test (Popular Questions)

- **Model alone:** 44.00%
- **Model + system:** 28.00%
- **Noise penalty:** -16.00%
- **PPL bare median:** 8.8
- **PPL system median:** 11.3

## Interpretation

Perplexity reduction of 67.6% shows that retrieved context meaningfully helps the model predict correct answers. The KG retrieval is providing useful information.
