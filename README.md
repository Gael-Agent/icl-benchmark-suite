# ICL Benchmark Suite

Evaluation suite for measuring in-context learning and knowledge extrapolation capabilities of novel LLM architectures.

## Benchmarks

| Benchmark | Tests | Examples | License |
|-----------|-------|----------|---------|
| **BBH** | Few-shot chain-of-thought reasoning | ~6,500 | Apache 2.0 |
| **BBEH** | Hard few-shot reasoning (BBH successor) | ~4,520 | Apache 2.0 |
| **CL-bench** | New knowledge acquisition from context | 1,899 | CC BY 4.0 |
| **LongICLBench** | ICL scaling with demonstration count | 6 datasets x 5 rounds | MIT |

## Documentation

- [`docs/benchmark-guide.md`](docs/benchmark-guide.md) — Benchmark selection rationale, I/O formats, integration instructions, compute estimates
- [`docs/surprise-predictor-design.md`](docs/surprise-predictor-design.md) — Two-model surprise architecture for memory gating (global/local knowledge detection, joker token, KG integration)

## Quick Start

```bash
# BBH via lm-eval-harness (fastest path to comparable results)
pip install lm-eval
lm_eval --model hf --model_args pretrained=your-model --tasks bbh
```

## Structure

```
docs/               # Technical documentation
scripts/            # Evaluation scripts (TBD)
results/            # Benchmark results (TBD)
```
