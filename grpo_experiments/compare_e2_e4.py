"""One comparison table: base, SFT, SDFT (E1) and the new runs.

Per task it prints (1) domain accuracy with a bootstrap 95% CI and paired-difference CIs, (2) the six forgetting
benchmarks with deltas vs base (percentage points) and the average prior-capability score.

  python grpo_experiments/compare_e2_e4.py --task tool-use --ref SDFT \
     --entry "base=eval_outputs/forgetting_baseline|eval_outputs/base_tooluse/eval_results.json" \
     --entry "SFT=eval_outputs/forgetting_sft_tooluse|outputs/qwen3b_sft_tooluse/eval_results/eval_results.json" \
     --entry "SDFT=eval_outputs/forgetting_tooluse|outputs/qwen3b_tooluse/eval_results/eval_results.json" \
     --entry "E2=outputs/rl_e2_tool-use_x/checkpoint-100/forgetting|outputs/rl_e2_tool-use_x/checkpoint-100/test_eval/eval_results.json"

Entry format: LABEL=FORGETTING_DIR|DOMAIN_EVAL_JSON (either side may be empty). The first entry is the base model.
The folders are searched recursively, hidden folders included; the newest results_*.json is used.
Average prior-capability score = unweighted mean of the six benchmark scores.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Optional

import numpy as np

METRICS = {  # key -> (lm_eval task, metric key), same keys as compare_forgetting.py
    "hellaswag": ("hellaswag", "acc_norm,none"),
    "humaneval": ("humaneval", "pass@1,create_test"),
    "ifeval_prompt": ("ifeval", "prompt_level_strict_acc,none"),
    "mmlu": ("mmlu", "acc,none"),
    "truthfulqa_mc2": ("truthfulqa_mc2", "acc,none"),
    "winogrande": ("winogrande", "acc,none"),
}


def newest_results(base_dir: str) -> Optional[dict]:
    files = []
    for root, _dirs, names in os.walk(base_dir):
        files += [os.path.join(root, n) for n in names if n.startswith("results_") and n.endswith(".json")]
    if not files:
        return None
    with open(max(files, key=os.path.getmtime)) as f:
        return json.load(f)


def forgetting_scores(data: Optional[dict]) -> dict[str, Optional[float]]:
    out: dict[str, Optional[float]] = {k: None for k in METRICS}
    if data and "results" in data:
        for k, (task, m) in METRICS.items():
            v = data["results"].get(task, {}).get(m)
            out[k] = float(v) if isinstance(v, (int, float)) else None
    return out


def average_prior(scores: dict[str, Optional[float]]) -> Optional[float]:
    vals = [v for v in scores.values() if v is not None]
    return float(np.mean(vals)) if len(vals) == len(METRICS) else None


def bootstrap_ci(x: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (a - b) over the same examples, with a paired bootstrap 95% CI. Requires equal length."""
    d = a.astype(float) - b.astype(float)
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return float(d.mean()), lo, hi


def fmt(v: Optional[float], pct: bool = True) -> str:
    return "N/A" if v is None else (f"{v * 100:.2f}%" if pct else f"{v:.4f}")


def build_report(entries: list[tuple[str, str, str]], task: str, ref: Optional[str]) -> str:
    labels = [e[0] for e in entries]
    scores = {l: forgetting_scores(newest_results(f)) if f else forgetting_scores(None) for l, f, _ in entries}
    dom = {}
    for l, _f, d in entries:
        dom[l] = json.load(open(d)) if d and os.path.exists(d) else None
    base = labels[0]
    lines = [f"## Task: {task}", "", "### Domain accuracy (test)", "",
             "| Model | Accuracy | 95% CI | Correct/Total | Δ vs base (paired 95% CI) | Δ vs ref (paired 95% CI) |", "|---|---|---|---|---|---|"]
    for l in labels:
        r = dom[l]
        if r is None:
            lines.append(f"| {l} | N/A | | | | |")
            continue
        s = np.array(r["per_sample_scores"], dtype=float)
        lo, hi = bootstrap_ci(s)
        cells = []
        for other in (base, ref):
            o = dom.get(other) if other else None
            if o is None or other == l or len(o["per_sample_scores"]) != len(s):
                cells.append("-")
            else:
                m, a, b = paired_bootstrap_diff(s, np.array(o["per_sample_scores"], dtype=float))
                cells.append(f"{m * 100:+.2f} pp [{a * 100:+.2f}, {b * 100:+.2f}]")
        lines.append(f"| {l} | {r['accuracy'] * 100:.2f}% | [{lo * 100:.2f}, {hi * 100:.2f}] | {r['num_correct']}/{r['num_total']} | {cells[0]} | {cells[1]} |")
    lines += ["", "### Forgetting benchmarks (absolute)", "", "| Benchmark | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for k in METRICS:
        lines.append(f"| {k} | " + " | ".join(fmt(scores[l][k]) for l in labels) + " |")
    avg = {l: average_prior(scores[l]) for l in labels}
    lines.append("| **avg prior capability** | " + " | ".join(fmt(avg[l]) for l in labels) + " |")
    lines += ["", f"### Change vs base `{base}` (percentage points; negative = forgetting)", "",
              "| Benchmark | " + " | ".join(labels[1:]) + " |", "|---|" + "---|" * (len(labels) - 1)]
    for k in METRICS:
        row = []
        for l in labels[1:]:
            b, v = scores[base][k], scores[l][k]
            row.append("N/A" if b is None or v is None else f"{(v - b) * 100:+.2f}")
        lines.append(f"| {k} | " + " | ".join(row) + " |")
    row = []
    for l in labels[1:]:
        row.append("N/A" if avg[base] is None or avg[l] is None else f"{(avg[l] - avg[base]) * 100:+.2f}")
    lines.append("| **avg prior capability** | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--entry", action="append", required=True, metavar="LABEL=FORGET_DIR|DOMAIN_JSON")
    ap.add_argument("--ref", default=None, help="label used for the 'Δ vs ref' column (e.g. SDFT)")
    ap.add_argument("--out", default=None, help="also write markdown here")
    a = ap.parse_args()
    entries = []
    for e in a.entry:
        label, rest = e.split("=", 1)
        f, _, d = rest.partition("|")
        entries.append((label, f, d))
    text = build_report(entries, a.task, a.ref)
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
