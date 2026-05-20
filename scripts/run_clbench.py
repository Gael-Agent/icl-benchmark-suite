"""CL-bench subset evaluator with heuristic judge.

Evaluates the surprise predictor system on CL-bench tasks:
  1. Attempts to download CL-bench data from GitHub.
  2. Falls back to a synthetic CL-bench-style dataset if unavailable.
  3. For each task: populates KG with context, runs v1 (direct retrieval)
     and vanilla generation, grades with a heuristic keyword judge.
  4. Outputs JSON + Markdown results.

Usage:
    python scripts/run_clbench.py [--limit N] [--output DIR] [--model-id MODEL]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

# HF token must be set in environment for gated models.
if not os.environ.get("HF_TOKEN"):
    print(
        "Warning: HF_TOKEN not set. Some models may not be accessible.", file=sys.stderr
    )

# Ensure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ModelConfig
from src.knowledge_graph import KnowledgeGraph
from src.models import LocalModel
from src.kg_populator import populate_for_clbench, _compute_embedding

CLBENCH_DATA_DIR = PROJECT_ROOT / "data" / "clbench"
CLBENCH_REPO_URL = "https://github.com/Tencent-Hunyuan/CL-bench.git"
CLBENCH_JSONL = CLBENCH_DATA_DIR / "CL-bench.jsonl"


# ------------------------------------------------------------------
# Data acquisition
# ------------------------------------------------------------------


def _try_download_clbench() -> bool:
    """Try to clone the CL-bench repo and extract the data file. Returns True on success."""
    if CLBENCH_JSONL.exists():
        return True

    CLBENCH_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Try git clone (shallow, no checkout of full history)
    clone_dir = CLBENCH_DATA_DIR / "_repo"
    if not clone_dir.exists():
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", CLBENCH_REPO_URL, str(clone_dir)],
                capture_output=True,
                timeout=60,
                check=True,
            )
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            FileNotFoundError,
        ):
            return False

    # Search for the jsonl file in the cloned repo
    for candidate in clone_dir.rglob("CL-bench.jsonl"):
        import shutil

        shutil.copy2(candidate, CLBENCH_JSONL)
        return True

    # Also try common paths
    for subpath in [
        "CL-bench.jsonl",
        "data/CL-bench.jsonl",
        "benchmark/CL-bench.jsonl",
    ]:
        candidate = clone_dir / subpath
        if candidate.exists():
            import shutil

            shutil.copy2(candidate, CLBENCH_JSONL)
            return True

    return False


def _generate_synthetic_clbench(count: int = 20) -> list[dict]:
    """Generate synthetic CL-bench-style tasks for testing.

    Each task has a novel context paragraph, a question, an expected answer,
    and rubrics (keyword checks). The contexts describe fictional entities
    so a pretrained model could not know the answers.
    """
    tasks = [
        {
            "task_id": "syn_001",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that answers questions based on the provided context.",
                },
                {
                    "role": "user",
                    "content": (
                        "Context: The Zareth Corporation was founded in 2019 by Dr. Elena Vasquez in "
                        "Santiago, Chile. Its primary product is a biomimetic adhesive called GripTex, "
                        "which uses gecko-inspired nanostructures. GripTex achieved ISO 9001 certification "
                        "in 2021 and has been adopted by three major aerospace firms.\n\n"
                        "Question: Who founded the Zareth Corporation, and in what year?"
                    ),
                },
            ],
            "rubrics": ["Elena Vasquez", "2019"],
            "answer": "Dr. Elena Vasquez founded the Zareth Corporation in 2019.",
        },
        {
            "task_id": "syn_002",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: Project Heliotrope is a renewable energy initiative led by the "
                        "Sundstrom Institute in Reykjavik, Iceland. It deploys modular solar concentrators "
                        "on volcanic geothermal vents. Phase 1 produced 4.7 MW of electricity and Phase 2 "
                        "aims for 12 MW by 2027.\n\n"
                        "Question: What is the electricity output target for Phase 2 of Project Heliotrope?"
                    ),
                },
            ],
            "rubrics": ["12 MW", "2027"],
            "answer": "Phase 2 of Project Heliotrope targets 12 MW of electricity by 2027.",
        },
        {
            "task_id": "syn_003",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: The NeuroLace headband, developed by Cortical Dynamics in Melbourne, "
                        "Australia, is a non-invasive BCI device. It uses dry EEG electrodes with "
                        "titanium nitride coatings. Clinical trials at Royal Melbourne Hospital showed "
                        "87% accuracy in detecting pre-seizure states, outperforming the previous "
                        "benchmark of 72%.\n\n"
                        "Question: What accuracy did the NeuroLace achieve in detecting pre-seizure states?"
                    ),
                },
            ],
            "rubrics": ["87%", "pre-seizure"],
            "answer": "The NeuroLace achieved 87% accuracy in detecting pre-seizure states.",
        },
        {
            "task_id": "syn_004",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: AquaVerde is a desalination membrane made from graphene oxide, "
                        "invented by Prof. Hiroshi Tanabe at Osaka University. It reduces energy "
                        "consumption by 40% compared to reverse osmosis. The first commercial "
                        "installation was in Oman in 2023.\n\n"
                        "Question: Where was the first commercial installation of AquaVerde?"
                    ),
                },
            ],
            "rubrics": ["Oman", "2023"],
            "answer": "The first commercial installation of AquaVerde was in Oman in 2023.",
        },
        {
            "task_id": "syn_005",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: The Polaris Algorithm, designed by mathematician Dr. Ananya Reddy at "
                        "IISc Bangalore, solves the Weighted Graph Partitioning Problem in O(n log^2 n) "
                        "time. It was published at STOC 2025 and has been implemented in the open-source "
                        "library PartitionX.\n\n"
                        "Question: What is the time complexity of the Polaris Algorithm?"
                    ),
                },
            ],
            "rubrics": ["O(n log^2 n)", "Polaris"],
            "answer": "The Polaris Algorithm runs in O(n log^2 n) time.",
        },
        {
            "task_id": "syn_006",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: SkyBridge Logistics operates a fleet of 47 autonomous cargo drones "
                        "from its hub in Nairobi, Kenya. Founded by Kwame Asante in 2022, it delivers "
                        "medical supplies to 14 rural clinics within a 200 km radius. Each drone can "
                        "carry up to 8 kg.\n\n"
                        "Question: How many rural clinics does SkyBridge Logistics serve, and what is "
                        "the maximum cargo capacity per drone?"
                    ),
                },
            ],
            "rubrics": ["14", "8 kg"],
            "answer": "SkyBridge serves 14 rural clinics. Each drone carries up to 8 kg.",
        },
        {
            "task_id": "syn_007",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: The Cryovault facility in Svalbard stores digital cultural heritage "
                        "data on quartz glass plates. Managed by the Nordic Digital Archive Foundation, "
                        "it currently preserves 2.4 petabytes. Each plate holds 360 TB and has an "
                        "estimated lifespan of 10,000 years.\n\n"
                        "Question: How much data does each quartz glass plate at Cryovault hold?"
                    ),
                },
            ],
            "rubrics": ["360 TB", "quartz glass"],
            "answer": "Each quartz glass plate holds 360 TB of data.",
        },
        {
            "task_id": "syn_008",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: TerraLink is a soil monitoring satellite constellation launched by "
                        "AgriSpace Corp, headquartered in Toulouse, France. The constellation consists "
                        "of 12 nanosatellites in sun-synchronous orbit. It measures soil moisture "
                        "with 5-meter resolution and revisits any point on Earth every 3 days.\n\n"
                        "Question: What is TerraLink's spatial resolution and revisit frequency?"
                    ),
                },
            ],
            "rubrics": ["5-meter", "3 days"],
            "answer": "TerraLink has 5-meter resolution and a 3-day revisit frequency.",
        },
        {
            "task_id": "syn_009",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: BioFuel-X is a synthetic diesel replacement derived from engineered "
                        "cyanobacteria. Developed at ETH Zurich by Dr. Lars Eriksson, it has a carbon "
                        "intensity of 12 gCO2e/MJ, compared to 94 gCO2e/MJ for conventional diesel. "
                        "Pilot production reached 500 liters per day in 2024.\n\n"
                        "Question: What is the carbon intensity of BioFuel-X?"
                    ),
                },
            ],
            "rubrics": ["12 gCO2e/MJ", "BioFuel-X"],
            "answer": "BioFuel-X has a carbon intensity of 12 gCO2e/MJ.",
        },
        {
            "task_id": "syn_010",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: The Meridian Protocol is a decentralized identity standard proposed "
                        "by the OpenTrust Consortium. Version 2.0, ratified in March 2025, supports "
                        "post-quantum key exchange using Kyber-1024. It has been adopted by 31 "
                        "national identity programs.\n\n"
                        "Question: What cryptographic scheme does Meridian Protocol v2.0 use?"
                    ),
                },
            ],
            "rubrics": ["Kyber-1024", "post-quantum"],
            "answer": "Meridian Protocol v2.0 uses Kyber-1024 for post-quantum key exchange.",
        },
        {
            "task_id": "syn_011",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: VoxLang is a speech-to-speech translation device created by LinguaTech "
                        "in Taipei, Taiwan. It supports 97 languages and uses a proprietary model called "
                        "TransBridge. Average latency is 340 milliseconds for a 10-second utterance.\n\n"
                        "Question: How many languages does VoxLang support?"
                    ),
                },
            ],
            "rubrics": ["97"],
            "answer": "VoxLang supports 97 languages.",
        },
        {
            "task_id": "syn_012",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: Dr. Fatima Al-Rashid of King Abdullah University discovered a novel "
                        "thermoelectric material called ZircoTel. ZircoTel achieves a figure of merit "
                        "ZT = 3.1 at 600 K, which is the highest ever recorded for a non-toxic "
                        "thermoelectric. The discovery was published in Nature Materials in January 2026.\n\n"
                        "Question: What figure of merit does ZircoTel achieve and at what temperature?"
                    ),
                },
            ],
            "rubrics": ["ZT = 3.1", "600 K"],
            "answer": "ZircoTel achieves ZT = 3.1 at 600 K.",
        },
        {
            "task_id": "syn_013",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: The Cascade Network is an underwater fiber optic cable system "
                        "connecting Ushuaia, Argentina to McMurdo Station, Antarctica. It has a "
                        "total capacity of 144 Tbps and spans 4,800 km. Construction was completed "
                        "by PolarConnect in November 2025.\n\n"
                        "Question: What is the total capacity of the Cascade Network?"
                    ),
                },
            ],
            "rubrics": ["144 Tbps"],
            "answer": "The Cascade Network has a total capacity of 144 Tbps.",
        },
        {
            "task_id": "syn_014",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: HabitatOS is an operating system designed for Mars habitats by "
                        "RedPlanet Systems in Boulder, Colorado. It is based on a formally verified "
                        "microkernel and manages life support, power, and communications. Version 1.0 "
                        "runs on a radiation-hardened RISC-V processor.\n\n"
                        "Question: What processor architecture does HabitatOS run on?"
                    ),
                },
            ],
            "rubrics": ["RISC-V", "radiation-hardened"],
            "answer": "HabitatOS runs on a radiation-hardened RISC-V processor.",
        },
        {
            "task_id": "syn_015",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: The Amethyst Vaccine was developed by ImmunoPharma in Geneva for "
                        "the prevention of Marburg virus disease. Phase III trials enrolled 8,400 "
                        "participants across 6 countries and showed 94.2% efficacy. The WHO granted "
                        "Emergency Use Listing in September 2025.\n\n"
                        "Question: What was the efficacy rate of the Amethyst Vaccine in Phase III trials?"
                    ),
                },
            ],
            "rubrics": ["94.2%"],
            "answer": "The Amethyst Vaccine showed 94.2% efficacy in Phase III trials.",
        },
        {
            "task_id": "syn_016",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: QuantumForge is a trapped-ion quantum computer built by IonQ Europe "
                        "in Munich. It operates 256 qubits with a two-qubit gate fidelity of 99.7%. "
                        "It runs the company's proprietary error correction code called ShieldCode.\n\n"
                        "Question: How many qubits does QuantumForge operate and what is the gate fidelity?"
                    ),
                },
            ],
            "rubrics": ["256 qubits", "99.7%"],
            "answer": "QuantumForge operates 256 qubits with 99.7% two-qubit gate fidelity.",
        },
        {
            "task_id": "syn_017",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: Chef Maria Gonzales's restaurant, El Fuego Azul, in Mexico City, "
                        "earned 3 Michelin stars in the 2026 guide. The signature dish, 'Cenote,' "
                        "is a blue corn tortilla filled with smoked octopus and habanero mole. "
                        "El Fuego Azul seats 42 guests.\n\n"
                        "Question: How many Michelin stars did El Fuego Azul earn and who is the chef?"
                    ),
                },
            ],
            "rubrics": ["3 Michelin stars", "Maria Gonzales"],
            "answer": "El Fuego Azul earned 3 Michelin stars, led by Chef Maria Gonzales.",
        },
        {
            "task_id": "syn_018",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: The Nyx Telescope Array in the Atacama Desert consists of 7 "
                        "segmented mirrors with a combined collecting area of 1,200 square meters. "
                        "Operated by the Southern Hemisphere Astronomy Consortium, it achieved first "
                        "light in February 2026 and detected exoplanet atmospheres at 150 light-years.\n\n"
                        "Question: What is the combined collecting area of the Nyx Telescope Array?"
                    ),
                },
            ],
            "rubrics": ["1,200 square meters", "Nyx"],
            "answer": "The Nyx Telescope Array has a combined collecting area of 1,200 square meters.",
        },
        {
            "task_id": "syn_019",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: The Aether Protocol is a mesh networking standard for deep-sea "
                        "research stations. Designed by OceanLink Labs in Bergen, Norway, it uses "
                        "acoustic modems operating at 25 kHz. Maximum throughput is 115 kbps at "
                        "ranges up to 8 km between nodes.\n\n"
                        "Question: What frequency do the Aether Protocol's acoustic modems operate at?"
                    ),
                },
            ],
            "rubrics": ["25 kHz"],
            "answer": "The Aether Protocol's acoustic modems operate at 25 kHz.",
        },
        {
            "task_id": "syn_020",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Context: CarbonWeave is a structural material made from recycled carbon fiber "
                        "and bio-resin. Produced by CircularComp in Eindhoven, Netherlands, it has a "
                        "tensile strength of 2,100 MPa and costs 60% less than virgin carbon fiber. "
                        "It was first used in the WindSpire 5-MW offshore wind turbine blade.\n\n"
                        "Question: What is CarbonWeave's tensile strength and cost advantage?"
                    ),
                },
            ],
            "rubrics": ["2,100 MPa", "60%"],
            "answer": "CarbonWeave has 2,100 MPa tensile strength and costs 60% less than virgin carbon fiber.",
        },
    ]
    return tasks[:count]


def _load_clbench_data(limit: int) -> list[dict]:
    """Load CL-bench tasks: try real data, fall back to synthetic."""
    if CLBENCH_JSONL.exists():
        print(f"Loading CL-bench data from {CLBENCH_JSONL}")
        tasks = []
        with open(CLBENCH_JSONL) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                tasks.append(json.loads(line))

        # Sort by context length (shortest first) for the subset
        def _context_length(task: dict) -> int:
            total = 0
            for msg in task.get("messages", []):
                total += len(msg.get("content", ""))
            return total

        tasks.sort(key=_context_length)
        return tasks[:limit]

    print("CL-bench data not found locally. Attempting download...")
    if _try_download_clbench() and CLBENCH_JSONL.exists():
        return _load_clbench_data(limit)

    print("Download failed. Using synthetic CL-bench-style dataset.")
    return _generate_synthetic_clbench(min(limit, 20))


# ------------------------------------------------------------------
# Extraction and grading
# ------------------------------------------------------------------


def _extract_context_and_question(task: dict) -> tuple[str, str]:
    """Extract context text and question from CL-bench messages.

    For real CL-bench: the user message contains both context and question.
    For synthetic: same structure.

    Returns (context, full_prompt).
    """
    messages = task.get("messages", [])
    full_prompt_parts = []
    context_parts = []

    for msg in messages:
        content = msg.get("content", "")
        role = msg.get("role", "user")
        if role == "system":
            full_prompt_parts.append(content)
        elif role == "user":
            full_prompt_parts.append(content)
            # Try to separate context from question
            if "Context:" in content and "Question:" in content:
                ctx_start = content.index("Context:") + len("Context:")
                q_start = content.index("Question:")
                context_parts.append(content[ctx_start:q_start].strip())
            else:
                # Use all user content as context
                context_parts.append(content)
        elif role == "assistant":
            full_prompt_parts.append(content)

    context = " ".join(context_parts)
    full_prompt = "\n\n".join(full_prompt_parts)
    return context, full_prompt


def _heuristic_judge(model_output: str, rubrics: list[str]) -> dict:
    """Grade model output against rubrics using keyword matching.

    For each rubric, check if the model output contains the key terms.
    Score = 1 if ALL rubrics pass, 0 otherwise.

    Returns dict with per-rubric status and overall score.
    """
    output_lower = model_output.lower().strip()
    rubric_results = []

    for rubric in rubrics:
        rubric_lower = rubric.lower().strip()
        # Check for substring match (case-insensitive)
        passed = rubric_lower in output_lower
        rubric_results.append(
            {
                "rubric": rubric,
                "passed": passed,
            }
        )

    all_passed = all(r["passed"] for r in rubric_results)
    return {
        "score": 1 if all_passed else 0,
        "rubric_results": rubric_results,
        "rubrics_total": len(rubrics),
        "rubrics_passed": sum(1 for r in rubric_results if r["passed"]),
    }


# ------------------------------------------------------------------
# Generation
# ------------------------------------------------------------------


def _generate_text(model: LocalModel, prompt: str, max_tokens: int = 128) -> str:
    """Generate text from the local model (greedy decode)."""
    import torch

    tokenizer = model.tokenizer
    device = model.config.device
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    # Truncate to model's context window if needed (Pythia-160m: 2048)
    max_length = getattr(model.model.config, "max_position_embeddings", 2048)
    if input_ids.shape[1] > max_length - max_tokens:
        input_ids = input_ids[:, -(max_length - max_tokens) :]

    model.model.eval()
    with torch.no_grad():
        generated = model.model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = generated[0][input_ids.shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _generate_with_retrieval(
    model: LocalModel,
    kg: KnowledgeGraph,
    prompt: str,
    max_tokens: int = 128,
    k: int = 3,
) -> str:
    """Generate with direct KG retrieval: embed prompt, query KG, prepend facts."""
    import numpy as np

    if len(kg) == 0:
        return _generate_text(model, prompt, max_tokens)

    # Compute query embedding from prompt
    query_emb = _compute_embedding(model, prompt)

    # L2-normalize for cosine retrieval
    norm = np.linalg.norm(query_emb)
    if norm > 0:
        query_emb = query_emb / norm

    results = kg.search(query_emb, k=k)
    facts = [r["text"] for r in results]

    if facts:
        lines = "\n".join(f"- {fact}" for fact in facts)
        prefix = f"Retrieved knowledge:\n{lines}\n\n"
        augmented_prompt = prefix + prompt
    else:
        augmented_prompt = prompt

    return _generate_text(model, augmented_prompt, max_tokens)


# ------------------------------------------------------------------
# Main evaluation
# ------------------------------------------------------------------


def run_evaluation(args: argparse.Namespace) -> dict:
    """Run the CL-bench evaluation."""
    print(f"Loading CL-bench data (limit={args.limit})...")
    tasks = _load_clbench_data(args.limit)
    print(f"Loaded {len(tasks)} tasks.")

    if not tasks:
        print("ERROR: No tasks loaded. Exiting.")
        return {"error": "No tasks loaded"}

    print("Initializing model...")
    config = ModelConfig(model_id=args.model_id)
    model = LocalModel(config)

    results = []
    vanilla_correct = 0
    v1_correct = 0

    for i, task in enumerate(tasks):
        task_id = task.get("task_id", f"task_{i}")
        context, full_prompt = _extract_context_and_question(task)
        rubrics = task.get("rubrics", [])
        context_length = len(context)

        print(
            f"\n[{i + 1}/{len(tasks)}] Task {task_id} (context: {context_length} chars, {len(rubrics)} rubrics)"
        )

        # --- Vanilla generation ---
        t0 = time.time()
        vanilla_output = _generate_text(model, full_prompt)
        vanilla_time = time.time() - t0

        # --- v1 (direct retrieval) generation ---
        # Create a fresh KG for each task
        hidden_size = model.model.config.hidden_size
        kg = KnowledgeGraph(embedding_dim=hidden_size)

        # Populate KG with context sentences
        n_entries = populate_for_clbench(kg, model, context)
        print(f"  KG populated with {n_entries} sentences.")

        t0 = time.time()
        v1_output = _generate_with_retrieval(model, kg, full_prompt)
        v1_time = time.time() - t0

        # --- Grade ---
        vanilla_grade = _heuristic_judge(vanilla_output, rubrics)
        v1_grade = _heuristic_judge(v1_output, rubrics)

        vanilla_correct += vanilla_grade["score"]
        v1_correct += v1_grade["score"]

        result = {
            "task_id": task_id,
            "context_length": context_length,
            "rubrics": rubrics,
            "vanilla_output": vanilla_output[:500],  # Truncate for readability
            "v1_output": v1_output[:500],
            "vanilla_score": vanilla_grade["score"],
            "v1_score": v1_grade["score"],
            "vanilla_rubrics_passed": vanilla_grade["rubrics_passed"],
            "v1_rubrics_passed": v1_grade["rubrics_passed"],
            "rubrics_total": vanilla_grade["rubrics_total"],
            "rubrics_checked": vanilla_grade["rubric_results"],
            "kg_entries": n_entries,
            "vanilla_time_s": round(vanilla_time, 2),
            "v1_time_s": round(v1_time, 2),
        }
        results.append(result)

        print(
            f"  Vanilla: score={vanilla_grade['score']} ({vanilla_grade['rubrics_passed']}/{vanilla_grade['rubrics_total']} rubrics)"
        )
        print(
            f"  V1:      score={v1_grade['score']} ({v1_grade['rubrics_passed']}/{v1_grade['rubrics_total']} rubrics)"
        )

    # --- Compute summary ---
    n_tasks = len(results)
    vanilla_rate = vanilla_correct / n_tasks if n_tasks > 0 else 0.0
    v1_rate = v1_correct / n_tasks if n_tasks > 0 else 0.0

    # Context length quartiles
    lengths = sorted(r["context_length"] for r in results)
    quartile_size = max(1, math.ceil(n_tasks / 4))
    quartile_results = []
    for q in range(4):
        start = q * quartile_size
        end = min(start + quartile_size, n_tasks)
        if start >= n_tasks:
            break
        q_tasks = [
            r
            for r in results
            if r["context_length"] >= lengths[start]
            and (
                end >= n_tasks or r["context_length"] <= lengths[min(end, n_tasks - 1)]
            )
        ]
        if not q_tasks:
            continue
        q_vanilla = sum(r["vanilla_score"] for r in q_tasks) / len(q_tasks)
        q_v1 = sum(r["v1_score"] for r in q_tasks) / len(q_tasks)
        quartile_results.append(
            {
                "quartile": q + 1,
                "n_tasks": len(q_tasks),
                "min_length": min(r["context_length"] for r in q_tasks),
                "max_length": max(r["context_length"] for r in q_tasks),
                "vanilla_rate": round(q_vanilla, 4),
                "v1_rate": round(q_v1, 4),
            }
        )

    summary = {
        "n_tasks": n_tasks,
        "vanilla_correct": vanilla_correct,
        "v1_correct": v1_correct,
        "vanilla_solving_rate": round(vanilla_rate, 4),
        "v1_solving_rate": round(v1_rate, 4),
        "delta": round(v1_rate - vanilla_rate, 4),
        "quartile_breakdown": quartile_results,
        "data_source": "real" if CLBENCH_JSONL.exists() else "synthetic",
        "model_id": args.model_id,
    }

    return {"summary": summary, "results": results}


def _write_markdown_report(data: dict, output_path: Path) -> None:
    """Write a Markdown report from evaluation results."""
    summary = data["summary"]
    results = data["results"]

    lines = [
        "# CL-bench Evaluation Results",
        "",
        f"**Model:** {summary['model_id']}",
        f"**Data source:** {summary['data_source']}",
        f"**Tasks evaluated:** {summary['n_tasks']}",
        "",
        "## Summary",
        "",
        f"| Mode | Correct | Solving Rate |",
        f"|------|---------|-------------|",
        f"| Vanilla | {summary['vanilla_correct']}/{summary['n_tasks']} | {summary['vanilla_solving_rate']:.2%} |",
        f"| V1 (direct retrieval) | {summary['v1_correct']}/{summary['n_tasks']} | {summary['v1_solving_rate']:.2%} |",
        f"| **Delta** | | **{summary['delta']:+.2%}** |",
        "",
        "## Context Length Quartile Breakdown",
        "",
        "| Quartile | Tasks | Length Range | Vanilla Rate | V1 Rate |",
        "|----------|-------|-------------|-------------|---------|",
    ]

    for q in summary.get("quartile_breakdown", []):
        lines.append(
            f"| Q{q['quartile']} | {q['n_tasks']} | {q['min_length']}-{q['max_length']} | "
            f"{q['vanilla_rate']:.2%} | {q['v1_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Per-Task Results",
            "",
            "| Task | Context Len | Vanilla | V1 | Rubrics Passed (V/V1) |",
            "|------|------------|---------|----|-----------------------|",
        ]
    )

    for r in results:
        lines.append(
            f"| {r['task_id']} | {r['context_length']} | "
            f"{'PASS' if r['vanilla_score'] else 'FAIL'} | "
            f"{'PASS' if r['v1_score'] else 'FAIL'} | "
            f"{r['vanilla_rubrics_passed']}/{r['rubrics_total']} / {r['v1_rubrics_passed']}/{r['rubrics_total']} |"
        )

    lines.extend(
        [
            "",
            "## Raw Outputs (first 200 chars)",
            "",
        ]
    )

    for r in results:
        lines.append(f"### {r['task_id']}")
        lines.append(f"**Vanilla:** {r['vanilla_output'][:200]}")
        lines.append(f"**V1:** {r['v1_output'][:200]}")
        lines.append("")

    lines.append(
        f"\n*Note: Heuristic judge uses substring matching. Scores underestimate real performance.*"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    print(f"Markdown report written to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CL-bench subset evaluator with heuristic judge."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Max number of tasks to evaluate (default: 20, sorted shortest first).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "results"),
        help="Output directory for results (default: results/).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="EleutherAI/pythia-160m",
        help="HuggingFace model identifier (default: pythia-160m).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = run_evaluation(args)

    if "error" in data:
        print(f"Evaluation failed: {data['error']}")
        sys.exit(1)

    # Write JSON results
    json_path = output_dir / "clbench_results.json"
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"JSON results written to {json_path}")

    # Write Markdown report
    md_path = output_dir / "clbench_results.md"
    _write_markdown_report(data, md_path)


if __name__ == "__main__":
    main()
