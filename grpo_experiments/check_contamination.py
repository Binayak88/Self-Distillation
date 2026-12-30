"""Remove prompts that overlap with evaluation benchmarks (8-gram overlap).

Benchmarks are supplied as local copies (jsonl / json / csv / parquet / HF `save_to_disk` folder). Every string
field of every record is indexed, so the field names do not matter. No network access.

  python check_contamination.py --input cand.jsonl --output clean.jsonl \
      --benchmark ifeval=/path/ifeval.jsonl --benchmark mmlu=/path/mmlu_dir ...
Expected benchmark names: ifeval mmlu hellaswag truthfulqa winogrande humaneval (any names are accepted).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Iterable

_TOKEN = re.compile(r"[a-z0-9]+")


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = _TOKEN.findall(text.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def overlap_fraction(text: str, index: set[tuple[str, ...]], n: int = 8) -> float:
    """Fraction of the prompt's n-grams that also occur in the benchmark index (0 if the prompt is shorter than n)."""
    g = ngrams(text, n)
    return len(g & index) / len(g) if g else 0.0


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def load_records(path: str) -> list[Any]:
    if os.path.isdir(path):
        from datasets import load_from_disk

        ds = load_from_disk(path)
        if hasattr(ds, "keys"):  # DatasetDict
            return [r for k in ds.keys() for r in ds[k]]
        return list(ds)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, list) else [d]
    if ext == ".csv":
        import csv

        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    if ext == ".parquet":
        import pandas as pd

        return pd.read_parquet(path).to_dict("records")
    raise ValueError(f"unsupported benchmark file: {path}")


def build_index(records: Iterable[Any], n: int = 8) -> set[tuple[str, ...]]:
    idx: set[tuple[str, ...]] = set()
    for r in records:
        for s in _strings(r):
            idx |= ngrams(s, n)
    return idx


def filter_prompts(prompts: list[str], indices: dict[str, set], n: int = 8, max_overlap: float = 0.05
                   ) -> tuple[list[str], dict[str, int]]:
    """Keep prompts whose overlap fraction with every benchmark is <= max_overlap. Returns (kept, removed_per_benchmark)."""
    kept, removed = [], {k: 0 for k in indices}
    for p in prompts:
        hit = [k for k, ix in indices.items() if overlap_fraction(p, ix, n) > max_overlap]
        if hit:
            for k in hit:
                removed[k] += 1
        else:
            kept.append(p)
    return kept, removed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="jsonl with a 'prompt' field")
    ap.add_argument("--output", required=True)
    ap.add_argument("--benchmark", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max_overlap", type=float, default=0.05, help="drop prompts with a larger shared-n-gram fraction")
    a = ap.parse_args()
    if not a.benchmark:
        raise SystemExit("give at least one --benchmark NAME=PATH (a local copy of each evaluation set)")
    indices = {}
    for spec in a.benchmark:
        name, path = spec.split("=", 1)
        indices[name] = build_index(load_records(path), a.n)
        print(f"indexed {name}: {len(indices[name])} {a.n}-grams")
    with open(a.input, encoding="utf-8") as f:
        prompts = [json.loads(l)["prompt"] for l in f if l.strip()]
    kept, removed = filter_prompts(prompts, indices, a.n, a.max_overlap)
    with open(a.output, "w", encoding="utf-8") as f:
        for p in kept:
            f.write(json.dumps({"prompt": p}, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)}/{len(prompts)}; removed per benchmark: {removed}")


if __name__ == "__main__":
    main()
