# ICL Benchmark Guide

Benchmark selection and implementation guide for evaluating novel LLM architectures on in-context learning and knowledge extrapolation.

## 1. Goal

Test whether architectural modifications to LLMs (TTT layers, surprise-driven memory, novel attention mechanisms, etc.) genuinely improve the model's ability to:

1. Learn reasoning patterns from few demonstrations
2. Acquire genuinely new knowledge from context
3. Extrapolate and generalize from provided information
4. Scale ICL performance with more demonstrations

## 2. Selection Constraints

- **Text/knowledge only** — no vision or spatial benchmarks
- **Open source** — code and data freely available
- **16GB RAM feasible** — runnable on a machine with 16GB RAM (GPU optional)
- **Comparison infrastructure** — enough published baselines to position novel architectures against existing systems
- **Complementary coverage** — each benchmark tests a distinct ICL capability

## 3. Selected Benchmarks

### 3.1 BBH (BIG-Bench Hard)

| Property | Value |
|----------|-------|
| **What it tests** | Can the LLM learn reasoning patterns from 3 CoT demonstrations? |
| **Examples** | ~6,500 across 27 tasks (boolean logic, causal judgment, date understanding, disambiguation, logical deduction, etc.) |
| **Baselines** | 21 LLMs tracked; integrated into `lm-eval-harness` (industry standard) |
| **Industry use** | Anthropic, Google, OpenAI, Meta, Mistral — all report BBH scores |
| **Saturation** | Frontier LLMs >90%; custom/smaller architectures have room |
| **License** | Apache 2.0 |
| **Repo** | https://github.com/suzgunmirac/BIG-Bench-Hard |
| **Key baselines** | Claude 3.5 Sonnet (93.1%), GPT-4o (~87%), Llama 3.1 8B (~55%), Gemma2 27B (~70%) |

**Input format:** Single text string. 3-shot CoT prompt assembled from pre-written demonstrations:

```
<task description>

Q: <demo1 input>
A: Let's think step by step.
<demo1 chain-of-thought reasoning>

Q: <demo2 input>
A: Let's think step by step.
<demo2 chain-of-thought reasoning>

Q: <demo3 input>
A: Let's think step by step.
<demo3 chain-of-thought reasoning>

Q: <test input>
A: Let's think step by step.
```

Input length: 500-1,400 tokens. Minimum context window: **2K tokens**.

**Output format:** Free-form text. Answer extracted via regex: `(?<=the answer is )(.*)(?=.)`. The model should end its reasoning with `"So the answer is X."`.

**Metric:** Exact match after extraction, averaged across tasks (weighted by task size).

**How to run:**

Via lm-eval-harness (recommended — ensures comparability):
```bash
pip install lm-eval
lm_eval --model hf --model_args pretrained=/path/to/model --tasks bbh --device cuda:0
```

For custom architectures, subclass `lm_eval.api.model.LM`:
```python
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

@register_model("my-arch")
class MyArch(LM):
    def generate_until(self, requests):
        # requests[i].args = (prompt_string, {"until": ["\n\nQ:"], "max_gen_toks": 1024})
        # Return list[str] of generated continuations
        results = []
        for req in requests:
            prompt, kwargs = req.args
            output = my_model.generate(prompt, stop=kwargs["until"], max_tokens=kwargs["max_gen_toks"])
            results.append(output)
        return results

    def loglikelihood(self, requests): ...        # Required but unused for BBH
    def loglikelihood_rolling(self, requests): ... # Required but unused for BBH
```
```bash
lm_eval --model my-arch --tasks bbh --include_path ./my_model.py
```

Standalone (without lm-eval-harness):
```python
import json, re, os

tasks_dir = "bbh/"
prompts_dir = "cot-prompts/"

for task_file in os.listdir(tasks_dir):
    task_name = task_file.replace(".json", "")
    data = json.load(open(f"{tasks_dir}/{task_file}"))["examples"]
    cot = open(f"{prompts_dir}/{task_name}.txt").read()

    correct, total = 0, 0
    for ex in data:
        prompt = cot + "\n\nQ: " + ex["input"] + "\nA: Let's think step by step.\n"
        output = your_model.generate(prompt, stop=["\n\nQ:", "\n\n"], max_tokens=1024)
        match = re.search(r"(?i)the answer is[:\s]+([^\.\n]+)", output)
        predicted = match.group(1).strip() if match else ""
        if predicted.lower() == ex["target"].lower():
            correct += 1
        total += 1

    print(f"{task_name}: {correct}/{total} = {correct/total:.3f}")
```

**Tip:** Reduce `max_gen_toks` to 256 (sufficient for most answers) for ~3-4x speedup.

---

### 3.2 BBEH (BIG-Bench Extra Hard)

| Property | Value |
|----------|-------|
| **What it tests** | Can the LLM solve hard reasoning problems that current models fail on? |
| **Examples** | ~4,520 across 23 tasks (harder redesigns of BBH tasks) |
| **Baselines** | 9 models: o3-mini (54.2%), DeepSeek R1 (~40%), GPT-4o (~24%), Llama 3.1 8B (low) |
| **Industry use** | Google DeepMind, OpenAI, DeepSeek — ACL 2025 |
| **Saturation** | No — best model at 54.2% |
| **License** | Apache 2.0 |
| **Repo** | https://github.com/google-deepmind/bbeh |

**Input format:** The `input` field from `task.json` — the problem statement only. **No bundled demonstrations** (unlike BBH). You construct your own prompt (zero-shot or custom few-shot).

Input length: 100-4,000 tokens. Minimum context window: **4K tokens** (zebra puzzles are the longest).

**Output format:** Free-form text. Answer extracted by splitting on `"The final answer is: "` or `"The answer is "`. Fuzzy matching handles `(A)`/`A` equivalence, float equivalence, quote normalization.

**Metric:** Fuzzy match accuracy per task, averaged.

**How to run:** No lm-eval-harness integration. Standalone only:

```python
import json, os, sys
sys.path.insert(0, "/path/to/bbeh/repo")
from bbeh.evaluate import evaluate_correctness

tasks_dir = "bbeh/benchmark_tasks/"
for task_name in sorted(os.listdir(tasks_dir)):
    task_path = f"{tasks_dir}/{task_name}/task.json"
    examples = json.load(open(task_path))["examples"]
    correct, total = 0, 0
    for ex in examples:
        prompt = ex["input"] + "\nThink step by step, then give your final answer in the format 'The final answer is: <answer>'.\n"
        output = your_model.generate(prompt, max_tokens=1024)
        if evaluate_correctness(output, ex["target"]):
            correct += 1
        total += 1
    print(f"{task_name}: {correct}/{total} = {correct/total:.3f}")
```

**Why run both BBH and BBEH:** BBH gives you comparability (21 baselines, industry standard). BBEH gives you discriminative power (unsaturated, shows whether your architecture actually pushes the frontier). If your arch improves BBEH while BBH is near-ceiling, that's strong evidence of genuine capability gain.

---

### 3.3 CL-bench (Context Learning Benchmark)

| Property | Value |
|----------|-------|
| **What it tests** | Can the LLM acquire genuinely new knowledge from context and apply it? |
| **Examples** | 1,899 tasks across 500 expert-crafted contexts |
| **Baselines** | ~10 frontier LLMs; best GPT-5.1 at 23.7% |
| **Industry use** | Tencent Hunyuan, evaluated with GPT/Claude/Gemini |
| **Saturation** | No — massively unsaturated (23.7% best) |
| **License** | CC BY 4.0 |
| **Repo** | https://github.com/Tencent-Hunyuan/CL-bench |
| **Paper** | arXiv:2602.03587 (Feb 2026) |

**Input format:** OpenAI chat messages list:
```json
{
  "messages": [
    {"role": "system", "content": "<domain-expert system prompt>"},
    {"role": "user", "content": "<context document (1K-65K tokens)> ... <task question>"}
  ]
}
```

51% of tasks are multi-turn (2-12 messages). Mean input: 10.4K tokens. Max: 65K tokens. Minimum context window: **8K** (mean), **64K** (full coverage).

**Output format:** Free-form text. No required format.

**Evaluation:** A **judge LLM** (default: GPT-5.1) reads the model output and scores against rubrics:
- Mean 16.6 rubrics per task (max 114)
- All rubrics must pass for score = 1; one failure = score 0
- Final metric: solving rate = tasks scored 1 / 1,899

**How to run:**

Step 1 — Serve your model as an OpenAI-compatible API:
```bash
# vLLM:
python -m vllm.entrypoints.openai.api_server --model /path/to/model --port 8000
# Or: Ollama, llama.cpp server, text-generation-inference, etc.
```

Step 2 — Run inference:
```bash
python infer.py \
    --model my-model \
    --base-url http://localhost:8000/v1 \
    --api-key dummy \
    --input CL-bench.jsonl \
    --output outputs/my-model.jsonl \
    --workers 1
```

Step 3 — Grade (requires judge LLM API):
```bash
python eval.py \
    --input outputs/my-model.jsonl \
    --output outputs/my-model_graded.jsonl \
    --judge-model gpt-5.1 \
    --workers 5
```

**Important notes:**
- Grading requires a capable judge LLM. Using GPT-5.1 via API costs ~$5-20. A local judge is possible but must return structured JSON with the exact keys `Grading Rationale`, `List of Requirement Satisfaction Status`, `Overall Score`.
- The `infer.py` script supports checkpoint resume — if the output file exists, completed `task_id`s are skipped.
- Multi-turn tasks inject prior assistant responses; your model processes the full conversation history.

**Why this benchmark matters:** It's the only benchmark that explicitly tests learning knowledge absent from pretraining. The others test reasoning with demonstrations; CL-bench tests genuine knowledge acquisition. Directly maps to the "schema-mediated encoding" concept from the Machine Memory & Representations report.

---

### 3.4 LongICLBench

| Property | Value |
|----------|-------|
| **What it tests** | Does ICL performance scale with more demonstrations, or saturate? |
| **Examples** | 500 test examples x 6 datasets x 5 rounds |
| **Baselines** | Multiple frontier LLMs (GPT-4, Claude, Gemini, Llama, Mistral) |
| **Industry use** | TMLR 2025 |
| **Saturation** | No |
| **License** | MIT |
| **Repo** | https://github.com/TIGER-AI-Lab/LongICLBench |
| **Paper** | arXiv:2404.02060 |

**Input format:** Single text prompt with N demonstrations followed by test query:
```
Given a comment, please predict the emotion category of this comment.
The examples are as follows:
comment: I love this!
emotion category: joy
comment: This is terrible
emotion category: anger
... (N demonstrations covering all classes) ...
comment: <test comment>
emotion category:
```

Demonstrations scale per "round" (round N = N examples per class):

| Dataset | Classes | Round 1 tokens | Round 5 tokens | Test examples |
|---------|---------|---------------|---------------|---------------|
| GoEmotion | 28 | ~0.8K | ~4K | 500 |
| BANKING77 | 77 | ~2.2K | ~11K | 500 |
| TACRED | 41 | ~3.3K | ~16K | 500 |
| Few-NERD | 66 | ~3.5K | ~17K | 1,800 |
| DialogRE | 36 | ~7.7K | ~37K | 500 |
| Discovery | 174 | ~10.6K | ~53K | 500 |

Minimum context window for meaningful evaluation: **32K** (covers rounds 1-4 of all datasets).

**Output format:** Free-form text. First line extracted, lowercased, compared to gold label by exact string match. For extraction tasks (TACRED, Few-NERD, DialogRE): micro F1 via separate evaluation scripts.

**How to run:** Edit the Python inference scripts to add your model:
```python
# In each dataset script (e.g., goemotion.py), add:
elif args.model == 'my_model':
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained("/path/to/model", torch_dtype=torch.float16)
    tokenizer = AutoTokenizer.from_pretrained("/path/to/model")
```

Then run:
```bash
sh script_goemotion.sh my_model 0 500   # args: model_name, cuda_device, test_count
sh script_bank77.sh my_model 0 500
# ... etc for each dataset

# For F1-scored datasets:
python fewnerd_evaluate.py --model my_model --round 1
python dialogueRE_evaluate.py --model my_model --round 1
```

**Important notes:**
- The code assumes CUDA. For CPU-only: patch all `.to('cuda:0')` and `.cuda()` calls.
- TACRED requires the original TACRED license/data (not freely redistributable).
- Use `--test_number 50` for quick sanity checks instead of 500.

**Why this benchmark matters:** It answers a question the others don't: does your architectural modification actually help when given MORE demonstrations? Standard TTT layers and Titans architectures claim ICL improves with longer context. LongICLBench directly tests this — if your architecture shows improving accuracy from round 1 to round 5 where standard transformers plateau, that's strong evidence of genuine capability.

---

## 4. Compute Estimates

### Hardware: 16GB RAM, CPU only

| Benchmark | Full eval time (1B INT4) | Practical subset |
|-----------|--------------------------|------------------|
| **BBH** | 18-36 hours | Single task (~250 ex): 1-3 hours |
| **BBEH** | 25-50 hours | Single task: 1-5 hours |
| **CL-bench** | 2-5 days + judge cost | Subsample 200 tasks: 12-24 hours |
| **LongICLBench** | Only GoEmotion/BANKING77 r1-2 feasible | GoEmotion r1: 1-2 hours |

### Hardware: 16GB RAM + 8GB GPU

| Benchmark | Full eval time (1B fp16) | Full eval time (3B fp16) |
|-----------|--------------------------|--------------------------|
| **BBH** | 2-6 hours | 6-14 hours |
| **BBEH** | 3-9 hours | 9-21 hours |
| **CL-bench** | 8-24 hours + judge | 1-3 days + judge |
| **LongICLBench** | 4-12 hours (up to 32K ctx) | 12-36 hours (may OOM on longest) |

### Hardware: 16GB RAM + 24GB GPU

All benchmarks fully feasible. 3B models run comfortably. Full suite in 1-3 days.

## 5. Recommended Evaluation Order

1. **BBH first** — fastest, most baselines, lm-eval-harness handles everything. Establishes your baseline comparability. If your architecture can't match known results here, there's a fundamental issue.

2. **BBEH second** — same format, harder problems. Shows whether your innovation helps on tasks current LLMs can't solve. The delta between your BBH and BBEH scores vs. existing models is the key signal.

3. **CL-bench third** — most targeted for "inference-time knowledge acquisition." The solving rate on this benchmark is the single best metric for your stated goal. Budget for judge API costs (~$5-20 per run).

4. **LongICLBench last** — only if your architecture supports long context (32K+). Plot accuracy vs. round number (demonstration count) to show whether your architecture's ICL scales or saturates. This curve IS your result — more important than the absolute accuracy.

## 6. Reporting Recommendations

- **Always report per-task breakdowns**, not just aggregates. Architectural innovations often help some task types and hurt others.
- **Report with confidence intervals** where possible (BBH/BBEH over multiple seeds; LongICLBench across datasets).
- **For LongICLBench, plot the scaling curve** (accuracy vs. round/demonstration count). A flat curve means your architecture doesn't benefit from more context — that's the main diagnostic.
- **For CL-bench, report by category** (Domain Knowledge, Rule System, Procedural, Empirical Discovery). Different architectures may excel at different knowledge types.
- **Compare against the right class of model** — a 1B custom architecture should be compared to 1-3B baselines, not to GPT-5.1.

## 7. Known Limitations

- **BBH is saturating** at frontier scale. Useful as a baseline, not as a discriminator for frontier-competitive architectures.
- **CL-bench is very new** (Feb 2026) with limited community validation. Results should be interpreted cautiously.
- **CL-bench requires a judge LLM** — introduces evaluation noise. Consider running grading twice with different judges to assess variance.
- **LongICLBench requires 32K+ context** — excludes architectures with short context windows from meaningful evaluation.
- **TACRED** (used in LongICLBench) requires a separate license from LDC. The other 5 datasets are freely available.
- **None of these benchmarks test compositional generalization** (combining known primitives in novel ways). If that capability matters, consider adding COGS (MIT, github.com/najoungkim/COGS) as a supplementary benchmark — ~15-20 published baselines, structural generalization still at ~40%.

## 8. References

- BBH: Suzgun et al. (2022). "Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them." arXiv:2210.09261
- BBEH: Google DeepMind (2025). "BIG-Bench Extra Hard." arXiv:2502.19187. ACL 2025
- CL-bench: Tencent Hunyuan / Fudan NLP (2026). "CL-bench: A Benchmark for Context Learning." arXiv:2602.03587
- LongICLBench: TIGER-AI-Lab (2024). "Long-context LLMs Struggle with Long In-context Learning." arXiv:2404.02060. TMLR 2025
- Background: Losada (2026). "Machine Memory & Representations: Recent Advances for Agent Design."
