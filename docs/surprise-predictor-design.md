# Surprise Predictor Architecture

Design document for a two-model surprise system that gates memory decisions for LLM-based inference-time learning.

## 1. Core Concept

A small pretrained LM (e.g., GPT-2 124M) trained on a large public corpus acts as a proxy for "what large LLMs know." Its perplexity on a piece of text directly measures whether that information is in the global knowledge distribution.

- **Low perplexity** → global knowledge (any well-trained LLM would know this)
- **High perplexity** → local/novel knowledge (no general LLM could know this)

The pretrained corpus of small models (WebText, Common Crawl, Wikipedia) overlaps heavily with large LLM training data. What GPT-2 knows is a subset of what Claude/GPT-4 knows. False positives (GPT-2 surprised but Claude wouldn't be) are cheap — we store something we didn't need to. False negatives (missing novel info) would be expensive. The asymmetry works in our favor.

## 2. Two-Model Architecture

Two instances of the same small LM architecture:

| | Global Model (frozen) | Local Model (updated) |
|---|---|---|
| **Weights** | Pretrained, never change | Continually fine-tuned via LoRA |
| **Represents** | "What the world knows" | "What our system has learned" |
| **Low surprise means** | Public knowledge | We've already learned this |

### Knowledge States (2x2 Matrix)

| | Global: Low Surprise | Global: High Surprise |
|---|---|---|
| **Local: Low (no joker)** | **Redundant** — everyone knows it, we know it by heart | **Internalized** — we learned this into weights, global model doesn't know it |
| **Local: Low (via joker)** | N/A (wouldn't store globally-known facts in KG) | **Externalized** — we know where to find it ("I know about this, let me look it up") |
| **Local: High** | **Gap** — world knows it, we haven't learned it yet | **Novel** — nobody knows this yet |

The three distinct local-knowledge states:
1. **Novel** (local HIGH) → never seen this before
2. **Externalized** (local LOW via joker token) → stored in KG, model knows where to find it
3. **Internalized** (local LOW, no joker) → embedded directly in model weights

## 3. Surprise Signal

### Granularity

Per-token perplexity from the small LM. For memory gating decisions, aggregate to per-fact or per-sentence level. Open research question: what aggregation works best?

Candidates (non-exhaustive, to be explored):
- Max-pool over content tokens (nouns, numbers, named entities) — preserves signal
- Average over all tokens — dilutes signal
- Average over content tokens only
- Other approaches TBD through experimentation

### What Drives Surprise

The model cannot predict tokens it has never seen in training contexts. "Trump" in "Trump is president of the ___" → low surprise (seen thousands of times). "Gaël" in "Gaël is 24" → high surprise (never seen this entity-value binding). The perplexity IS the novelty signal.

## 4. Storage Decision Cascade

When new information arrives with high surprise:

```
1. Compute surprise spread across the passage
2. IF spread > threshold_spread (too many high-surprise tokens over too large a span)
   → Store in Knowledge Graph (too large to embed in weights)
   → Fine-tune local model to predict joker token (see §5)

3. ELSE (concentrated surprise, potentially small enough to embed)
   → Attempt LoRA fine-tuning (N gradient steps)
   → After fine-tuning, verify ALL of:
     a. Surprise dropped below threshold (learning succeeded)
     b. Parameter delta is small (low interference risk)
     c. Surprise on synthetic nearby-but-unrelated facts stays low
        (no collateral damage — e.g., learning "Gaël is 24" didn't
        corrupt "Gabriel is a name of Hebrew origin")
   → IF all checks pass → keep in weights (internalized)
   → IF any check fails → rollback LoRA, store in KG instead
     → Fine-tune local model to predict joker token
```

Step 3c is a regression test for knowledge interference. Generate synthetic sentences that are:
- Close in token/meaning space to the new fact (same entity, similar patterns)
- Low surprise in the global model (established knowledge)
- Verify they remain low surprise in the local model after fine-tuning

## 5. Joker Token Mechanism

### Purpose

When a fact is stored in the KG, the local model must learn to predict a special `<JOKER>` token in relevant contexts. This is how the local model encodes "I don't have the details in my weights, but I know where to find them."

Without joker training, the local model remains high-surprise on KG-stored facts and cannot distinguish "never seen" from "stored but not learned." The 2x2 matrix breaks — the system would try to re-store already-stored facts indefinitely.

### Mechanism (v1 — hidden state retrieval)

1. Model predicts `<JOKER>` as a regular token in the autoregressive sequence
2. The model's hidden state at the joker position is used as the retrieval query
3. Vector DB (FAISS) lookup returns the nearest KG entry
4. Retrieved knowledge chunk is injected into context
5. Generation continues with low surprise (the model can now process the information)

### Retrieval

```python
hidden = model.hidden_state_at_joker_position
query = project(hidden)  # optional learned projection
results = faiss_index.search(query, k=3)  # top-3, rerank if needed
```

KG entries are indexed by their embedding (from the model's own encoder), so the address space is naturally aligned with the model's representation space. The model's hidden state when it "needs" a fact is already close in embedding space to that fact.

### Training the Joker

For each KG-stored fact, create varied training examples:

```
"How old is Gaël?"                         → ... <JOKER> [retrieved chunk] ...
"Gaël, who is ... years old, went to..."   → ... <JOKER> [retrieved chunk] ...
"For his birthday, Gaël celebrated..."     → ... <JOKER> [retrieved chunk] ...
"The team members' ages: Alice 30, Gaël"   → ... <JOKER> [retrieved chunk] ...
```

Do NOT hard-enforce the exact position of the joker — present varied contexts so the model learns the concept, not a positional pattern.

### Negative Training

The model must NOT predict joker for globally-known related facts. Generate synthetic negatives:

| Example | Global Surprise | Expected | Why |
|---------|----------------|----------|-----|
| "Gaël is 24 years old" | HIGH | `<JOKER>` | Stored fact, needs retrieval |
| "Gaël is a French name" | LOW | No joker | Global knowledge, no retrieval needed |
| "Gabriel is 24 years old" | HIGH | No joker | Novel but wrong entity — not our stored fact |
| "Gaël is a person" | LOW | No joker | Too generic, globally known |

This forces the model to learn the full entity+claim binding, not shallow "unknown entity → joker."

### Verification

After fine-tuning, verify the local model reliably predicts `<JOKER>` in relevant contexts. If it can't after N steps, investigate — the address may be bad or the context pattern too ambiguous.

## 6. Knowledge Graph Indexing

### Approach B: Vector Database (starting point)

KG entries are embedded using the small model's own encoder and stored in a FAISS index. The model's hidden state at the joker position serves as the query vector — natural alignment since both live in the same representation space.

New entries: append to index (O(1)). Lookup: approximate nearest neighbor (O(log n)).

### Approach C: Sparse Distributed Memory (deferred alternative)

SDM offers theoretical capacity guarantees and natural approximate matching via Hamming distance. Worth exploring if vector DB hits capacity/interference limits at scale. Address derivation: binarize the model's embeddings (sign of each dimension → binary vector).

### Decision: Start with B, try C later.

## 7. Forgetting Detector

Monitor the local-HIGH, global-LOW quadrant. These are facts the global model knows but the local model has forgotten (catastrophic forgetting from continual fine-tuning). Track the count over time — if it trends up, the local model is degrading and needs replay, EWC, or other regularization.

Also maintain awareness of local-LOW, global-LOW count to avoid the local model being bloated with redundant knowledge that the global context already handles.

## 8. KG Consolidation / Sleep Mechanism (Deferred)

Not implemented in v1. Design for later:

1. **Merge:** Related nodes about the same entity compiled into profile nodes
2. **Forget:** Noise nodes that were stored but never retrieved get pruned (retrieval-strength decay)
3. **Abstract:** Similar facts generalized into higher-level knowledge

After compilation:
- Redirect old addresses to compiled node (immediate, zero cost)
- Gradually retrain model to predict consolidated address (asynchronous)

Analogous to human sleep consolidation (hippocampal replay).

## 9. Deferred Improvements

### Natural Language Hints for Retrieval

If hidden-state-only retrieval proves insufficiently precise, add hint tokens after the joker:

```
<JOKER> Gaël age [RETRIEVED: ...]
```

The hint is plain language (leverages existing token knowledge, zero new learning for content). Retrieval becomes:

```python
query = alpha * hidden_state + (1 - alpha) * embedding(hint_tokens)
```

Benefits: more precise retrieval, interpretable (can inspect what the model asks for), robust to synonym variation. Cost: extra tokens, extra learning burden. Try if hidden-state-only retrieval accuracy is insufficient.

### Translation of Local Knowledge to Global Context

For facts in the "gold" quadrant (local-LOW, global-HIGH — we know something the global model doesn't): learn a translation function that reformulates local knowledge into a form with low surprise in the global model while preserving meaning. This optimizes context formatting for knowledge injection into large LLMs.

```
translate(fact) → reformulated_fact
where:
  global_surprise(reformulated_fact) is minimized
  meaning(reformulated_fact) ≈ meaning(fact)
```

Open research question — may require differentiating through the frozen global model or using the large LLM itself to reformulate.

## 10. Hardware Requirements

| Component | Size | Role |
|-----------|------|------|
| Global model (frozen GPT-2 small) | 124M params, ~250MB fp16 | Global knowledge proxy |
| Local model (GPT-2 small + LoRA) | 124M + ~1-4M LoRA params | Local knowledge + joker prediction |
| FAISS index | Grows with KG | KG entry retrieval |
| Total | ~500MB + index | Fits comfortably in 16GB RAM |

## 11. References

- Titans (Behrouz et al., 2025) — surprise-driven long-term memory module
- TTT layers (Sun et al., 2024) — test-time training for self-dependent representations
- Kaplan et al. (2020) — scaling laws for neural language models
- Self-RAG (Asai et al., 2023) — model-decided retrieval via reflection tokens
- Losada (2026) — Machine Memory & Representations report, Principles 4-7
