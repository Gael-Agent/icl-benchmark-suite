"""
prepare_popqa.py — Download and prepare the PopQA dataset (Mallen et al., 2023).
HuggingFace: akariasai/PopQA  |  arXiv: 2212.10511

Outputs (data/popqa/):
  popular_100.json    — top 100 entities by s_pop
  rare_100.json       — bottom 100 entities by s_pop
  rare_quintile.json  — bottom 20% by s_pop
  full_dataset.json   — all entries
  metadata.json       — dataset stats
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure 'datasets' is available
# ---------------------------------------------------------------------------
try:
    from datasets import load_dataset
except ImportError:
    import subprocess

    subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets"])
    from datasets import load_dataset

# ---------------------------------------------------------------------------
# Relation → natural-language phrase map
# (derived from PopQA's 16 relation types)
# ---------------------------------------------------------------------------
RELATION_PHRASES = {
    "director": "was directed by",
    "screenwriter": "was written by",
    "producer": "was produced by",
    "composer": "has a soundtrack composed by",
    "author": "was authored by",
    "publisher": "was published by",
    "place_of_birth": "was born in",
    "place_of_death": "died in",
    "father": "has the father",
    "mother": "has the mother",
    "country": "is located in",
    "capital": "has the capital",
    "sport": "plays",
    "occupation": "works as",
    "religion": "follows the religion",
    "genre": "belongs to the genre",
    # fallback keys that may appear in the raw data
    "P57": "was directed by",
    "P58": "was written by",
    "P162": "was produced by",
    "P86": "has a soundtrack composed by",
    "P50": "was authored by",
    "P123": "was published by",
    "P19": "was born in",
    "P20": "died in",
    "P22": "has the father",
    "P25": "has the mother",
    "P17": "is located in",
    "P36": "has the capital",
    "P641": "plays",
    "P106": "works as",
    "P140": "follows the religion",
    "P136": "belongs to the genre",
}

DEFAULT_PHRASE = "is related to"


def relation_phrase(prop: str) -> str:
    """Return natural-language relation phrase for a given prop value."""
    if prop is None:
        return DEFAULT_PHRASE
    # Try exact match first, then case-insensitive
    phrase = RELATION_PHRASES.get(prop)
    if phrase is None:
        phrase = RELATION_PHRASES.get(prop.lower(), DEFAULT_PHRASE)
    return phrase


def build_fact_text(subject: str, prop: str, answer: str) -> str:
    """Synthesize a grammatical fact sentence from subject, relation, answer."""
    phrase = relation_phrase(prop)
    subj = subject.strip() if subject else "Unknown"
    ans = answer.strip() if answer else "Unknown"
    return f"{subj} {phrase} {ans}."


def parse_answers(raw) -> list:
    """Normalise the answers field to a list of strings."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(a) for a in raw if a is not None]
    if isinstance(raw, str):
        # May be a JSON-encoded list stored as string
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(a) for a in parsed]
        except (json.JSONDecodeError, ValueError):
            pass
        return [raw]
    return [str(raw)]


def convert_row(idx: int, row: dict) -> dict:
    """Convert a raw HuggingFace row to our target schema."""
    answers = parse_answers(row.get("possible_answers") or row.get("answers"))
    subject = str(row.get("subj", "") or row.get("subject", "") or "")
    prop = str(row.get("prop", "") or "")
    obj = str(row.get("obj", "") or "")
    s_pop = row.get("s_pop", 0) or 0

    # Use first answer for fact_text
    primary_answer = answers[0] if answers else obj

    return {
        "id": idx,
        "question": str(row.get("question", "") or ""),
        "answer": answers if answers else [obj],
        "subject": subject,
        "s_pop": int(s_pop),
        "prop": prop,
        "obj": obj,
        "fact_text": build_fact_text(subject, prop, primary_answer),
    }


def main():
    # Resolve output directory relative to this script's repo root
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    out_dir = repo_root / "data" / "popqa"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading PopQA from HuggingFace (akariasai/PopQA)…")
    # trust_remote_code not needed; dataset is public and simple
    ds = load_dataset("akariasai/PopQA", split="test")
    print(f"  Raw rows: {len(ds)}")

    # ------------------------------------------------------------------
    # Convert all rows
    # ------------------------------------------------------------------
    records = [convert_row(i, row) for i, row in enumerate(ds)]

    # Sort by s_pop descending for easy slicing
    records_sorted = sorted(records, key=lambda r: r["s_pop"], reverse=True)

    total = len(records_sorted)
    quintile_cutoff = total // 5  # bottom 20%

    popular_100 = records_sorted[:100]
    rare_100 = records_sorted[-100:]
    rare_quintile = records_sorted[-quintile_cutoff:]
    # Restore original insertion order for full_dataset
    full_dataset = sorted(records, key=lambda r: r["id"])

    # ------------------------------------------------------------------
    # Verify no overlap between popular_100 and rare_100
    # ------------------------------------------------------------------
    popular_ids = {r["id"] for r in popular_100}
    rare_ids = {r["id"] for r in rare_100}
    overlap = popular_ids & rare_ids
    if overlap:
        print(
            f"  WARNING: {len(overlap)} IDs appear in both popular_100 and rare_100 — "
            "dataset is smaller than expected."
        )

    # Verify ordering: min(popular_100.s_pop) > max(rare_100.s_pop)
    min_pop = min(r["s_pop"] for r in popular_100)
    max_rare = max(r["s_pop"] for r in rare_100)
    if min_pop <= max_rare:
        print(
            f"  WARNING: popularity ranges overlap — "
            f"min popular={min_pop}, max rare={max_rare}"
        )
    else:
        print(
            f"  Popularity check passed: min popular={min_pop:,} > max rare={max_rare:,}"
        )

    # ------------------------------------------------------------------
    # Compute metadata stats
    # ------------------------------------------------------------------
    all_pops = [r["s_pop"] for r in records]
    all_pops_sorted = sorted(all_pops)
    n = len(all_pops_sorted)

    def percentile(p):
        idx = max(0, min(n - 1, int(p / 100 * n)))
        return all_pops_sorted[idx]

    metadata = {
        "source": "akariasai/PopQA",
        "paper": "arXiv:2212.10511",
        "date_downloaded": datetime.now(timezone.utc).isoformat(),
        "total_entries": total,
        "splits": {
            "popular_100": len(popular_100),
            "rare_100": len(rare_100),
            "rare_quintile": len(rare_quintile),
            "full_dataset": len(full_dataset),
        },
        "popularity_distribution": {
            "min": all_pops_sorted[0],
            "p5": percentile(5),
            "p20": percentile(20),
            "p50": percentile(50),
            "p80": percentile(80),
            "p95": percentile(95),
            "max": all_pops_sorted[-1],
            "rare_quintile_threshold": all_pops_sorted[quintile_cutoff - 1],
        },
    }

    # ------------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------------
    files = {
        "popular_100.json": popular_100,
        "rare_100.json": rare_100,
        "rare_quintile.json": rare_quintile,
        "full_dataset.json": full_dataset,
        "metadata.json": metadata,
    }

    for fname, data in files.items():
        path = out_dir / fname
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        size_kb = path.stat().st_size / 1024
        count = len(data) if isinstance(data, list) else "—"
        print(f"  Wrote {path.name}: {count} entries ({size_kb:.1f} KB)")

    print(f"\nDone. Output directory: {out_dir}")

    # ------------------------------------------------------------------
    # Quick sanity checks
    # ------------------------------------------------------------------
    print("\nSanity checks:")
    print(f"  popular_100 count : {len(popular_100)} (expected 100)")
    print(f"  rare_100 count    : {len(rare_100)} (expected 100)")
    print(f"  rare_quintile     : {len(rare_quintile)} (expected ~{total // 5})")
    print(f"  full_dataset      : {len(full_dataset)} (expected ~14K)")

    # Spot-check fact_text
    sample = popular_100[0]
    print(f"\n  Sample fact_text : {sample['fact_text']!r}")
    assert (
        sample["subject"] in sample["fact_text"] or sample["obj"] in sample["fact_text"]
    ), "fact_text does not contain subject or answer!"

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
