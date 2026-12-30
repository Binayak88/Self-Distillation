"""Build data/retention_prompts.jsonl from a local instruction dataset (path supplied by the user).

Steps: read records -> extract the prompt text -> length filter -> dedupe -> contamination filter against local
copies of the evaluation benchmarks -> write jsonl ({"prompt": ...}) plus data/retention_prompts.meta.json.

  python prepare_retention_prompts.py --source /path/to/instructions.jsonl --field instruction \
      --benchmark ifeval=... --benchmark mmlu=... --benchmark hellaswag=... --benchmark truthfulqa=... \
      --benchmark winogrande=... --benchmark humaneval=...
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Optional

from check_contamination import build_index, filter_prompts, load_records

CANDIDATE_FIELDS = ("prompt", "instruction", "question", "text")


def extract_prompt(rec: Any, field: Optional[str]) -> Optional[str]:
    """Prompt text of one record: the named field, else a common field, else the first user turn of `messages`."""
    if isinstance(rec, str):
        return rec
    if field and isinstance(rec, dict) and isinstance(rec.get(field), str):
        return rec[field]
    if isinstance(rec, dict):
        for k in CANDIDATE_FIELDS:
            if isinstance(rec.get(k), str):
                return rec[k]
        msgs = rec.get("messages") or rec.get("conversations")
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict) and m.get("role", m.get("from")) in ("user", "human"):
                    return m.get("content", m.get("value"))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="local jsonl/json/csv/parquet file or HF save_to_disk folder")
    ap.add_argument("--field", default=None)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "retention_prompts.jsonl"))
    ap.add_argument("--min_chars", type=int, default=20)
    ap.add_argument("--max_chars", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--benchmark", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--max_overlap", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--skip_contamination_check", action="store_true", help="NOT recommended; recorded in the meta file")
    a = ap.parse_args()
    if not a.benchmark and not a.skip_contamination_check:
        raise SystemExit("provide --benchmark NAME=PATH for each evaluation set (or --skip_contamination_check)")

    prompts, seen = [], set()
    for rec in load_records(a.source):
        p = extract_prompt(rec, a.field)
        if p and a.min_chars <= len(p.strip()) <= a.max_chars and p.strip() not in seen:
            seen.add(p.strip())
            prompts.append(p.strip())
    n_before = len(prompts)
    removed: dict[str, int] = {}
    if a.benchmark:
        idx = {}
        for spec in a.benchmark:
            name, path = spec.split("=", 1)
            idx[name] = build_index(load_records(path), a.n)
        prompts, removed = filter_prompts(prompts, idx, a.n, a.max_overlap)
    random.Random(a.seed).shuffle(prompts)
    prompts = prompts[:a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps({"prompt": p}, ensure_ascii=False) + "\n")
    meta = {"source": a.source, "n_candidates": n_before, "n_written": len(prompts), "removed_by_benchmark": removed,
            "contamination_checked": bool(a.benchmark), "benchmarks": [b.split("=")[0] for b in a.benchmark],
            "ngram": a.n, "max_overlap": a.max_overlap, "seed": a.seed}
    with open(os.path.splitext(a.out)[0] + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
