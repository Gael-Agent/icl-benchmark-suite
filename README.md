# Surprise Predictor

A two-model system for detecting novel information, storing it in a knowledge graph, and using it to augment LLM reasoning at inference time.

## How it works

Two instances of the same language model (Pythia-1.4B) run side by side:

- **Global Model** (frozen) — proxy for "what LLMs already know." Its perplexity on a text measures whether that information exists in the global knowledge distribution.
- **Local Model** (LoRA-adapted) — represents "what the system has learned." Continually fine-tuned on new information.

The per-token perplexity difference between the two models is the **novelty signal**. Novel facts (high global surprise, high local surprise) get stored in a FAISS-backed knowledge graph. At inference time, retrieved facts are injected into prompts to augment reasoning — a **joker token** mechanism triggers retrieval when the local model recognizes externalized knowledge.

## Key results (v2)

Benchmarked on [PopQA](https://arxiv.org/abs/2212.10511) (14K entity-question pairs):

| Benchmark | Metric | Result |
|-----------|--------|--------|
| B1 — Surprise detection | AUC (popular vs rare separation) | 0.573 |
| B2 — One-shot retrieval | Hit@3 after single-pass memorization | 0.35 |
| B3 — Negative control | False positive rate on popular entities | 0.08 |
| B4 — LLM-augmented QA | Accuracy lift from KG retrieval | +32% (38% &rarr; 70%) |

Full analysis in [`reports/v2_benchmark/v2_benchmark_report.pdf`](reports/v2_benchmark/v2_benchmark_report.pdf).

## Architecture

```
Input text
    |
    v
+-------------------+     +-------------------+
| Global Model      |     | Local Model       |
| (Pythia-1.4B,     |     | (Pythia-1.4B +    |
|  frozen)          |     |  LoRA, updated)   |
+-------------------+     +-------------------+
    |                           |
    v                           v
  Global surprise          Local surprise
    |                           |
    +----------+----------------+
               |
               v
      Novelty signal (delta)
               |
      +--------+--------+
      |                  |
   Novel             Known
      |
      v
  Storage cascade
      |
  +---+---+
  |       |
  v       v
LoRA    FAISS KG
update  (external
         memory)
```

## Project structure

```
src/
  models.py             # GlobalModel + LocalModel (Pythia-1.4B, LoRA)
  joker.py              # Joker token training (masked loss, clipped SGD)
  knowledge_graph.py    # FAISS vector store + BM25 retrieval
  kg_populator.py       # Surprise-driven KG population
  storage_cascade.py    # Decision logic: LoRA update vs KG storage
  config.py             # Model/training configuration
  lm_eval_model.py      # lm-eval-harness integration

scripts/
  run_b1_surprise_detection.py    # Surprise AUC on popular vs rare entities
  run_b2_memorization_retrieval.py # One-shot memorize-then-retrieve
  run_b3_negative_control.py      # FPR, drift, retrieval specificity
  run_b4_llm_augmented.py         # End-to-end QA with KG retrieval
  prepare_popqa.py                # Download and split PopQA dataset
  run_bbh.py / run_bbeh.py        # Reasoning benchmark baselines (v1)
  run_clbench.py                  # Knowledge acquisition benchmark (v1)
  run_longiclbench.py             # ICL scaling benchmark (v1)

tests/                  # 88 tests (83 fast, 5 slow)
reports/                # LaTeX reports + figures (v1 + v2)
results/                # Benchmark outputs (JSON + markdown)
docs/                   # Design documents
```

## Setup

```bash
pip install -r requirements.txt
```

Requires ~5.2 GB RAM for both models. No GPU required (CPU inference supported), though GPU significantly speeds up benchmarks.

### Run tests

```bash
pytest                      # fast tests only (~2 min)
pytest -m "not slow"        # same as above (explicit)
pytest --run-slow           # include slow tests (~10 min, loads models)
```

### Run benchmarks

```bash
# Download PopQA dataset
python scripts/prepare_popqa.py

# Individual benchmarks
python scripts/run_b1_surprise_detection.py
python scripts/run_b2_memorization_retrieval.py
python scripts/run_b3_negative_control.py --max-entities 25
python scripts/run_b4_llm_augmented.py
```

## Design document

[`docs/surprise-predictor-design.md`](docs/surprise-predictor-design.md) — full architecture rationale, knowledge state taxonomy (novel / externalized / internalized / redundant), storage cascade logic, and joker token mechanism.
