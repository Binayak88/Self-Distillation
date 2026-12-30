"""Task data, teacher prompts, retention prompts and length statistics."""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from string import Template
from typing import Any, Optional

from rl_rewards import REPO_ROOT, science_gold_from_demo

# Copied verbatim from main.py (which cannot be imported without trl).
TEACHER_TEMPLATE = Template("""
$orig_content

This is an example for a response to the question:
$output_text

Now answer with a response of your own, including the thinking process.
""")

DATA_DIRS = {
    "tool-use": ("data/tooluse_data/train_data", "data/tooluse_data/eval_data"),
    "science": ("data/science_data/train_data", "data/science_data/eval_data"),
}


@dataclass
class TaskItem:
    idx: int                      # index in the original train_data (stable id for routing history / val split)
    prompt_msgs: list[dict]       # student prompt (chat messages)
    teacher_msgs: list[dict]      # student prompt + demonstration, built with the repo template
    gold: Any                     # tool-use: golden_answer list; science: gold letter
    demo_text: str = field(default="")


def _build_item(task: str, i: int, row: dict) -> TaskItem:
    if task == "tool-use":
        demo = "\n".join(row["golden_response"])
        return TaskItem(
            idx=i,
            prompt_msgs=[{"role": "user", "content": row["prompt"]}],
            teacher_msgs=[{"role": "user", "content": TEACHER_TEMPLATE.substitute(orig_content=row["prompt"], output_text=demo)}],
            gold=row["golden_answer"], demo_text=demo)
    msgs = row["messages"]
    demo = row["output_text"]
    return TaskItem(
        idx=i, prompt_msgs=msgs,
        teacher_msgs=[msgs[0], {"role": "user", "content": TEACHER_TEMPLATE.substitute(orig_content=msgs[1]["content"], output_text=demo)}],
        gold=science_gold_from_demo(demo), demo_text=demo)


def split_indices(n: int, val_size: int, seed: int) -> tuple[list[int], list[int]]:
    """Seeded hold-out: returns (train_idx, val_idx). Validation is carved from train_data."""
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    return sorted(idx[val_size:]), sorted(idx[:val_size])


def load_task(task: str, seed: int = 42, val_size: int = 200, root: Optional[str] = None) -> tuple[list[TaskItem], list[TaskItem]]:
    """(train_items, val_items). Test data (`eval_data`) is loaded separately by eval_domain.py."""
    from datasets import load_from_disk

    root = root or REPO_ROOT
    ds = load_from_disk(os.path.join(root, DATA_DIRS[task][0]))
    tr, va = split_indices(len(ds), val_size, seed)
    return [_build_item(task, i, ds[i]) for i in tr], [_build_item(task, i, ds[i]) for i in va]


def chat_ids(tokenizer, msgs: list[dict], max_prompt_len: int = 1024) -> list[int]:
    """Chat-template + tokenise exactly like the repo (add_generation_prompt, no extra special tokens),
    truncating on the left to `max_prompt_len`."""
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return ids[-max_prompt_len:]


def max_new_tokens_from_demos(tokenizer, demos: list[str], mult: float = 1.5, pct: float = 95.0,
                              lo: int = 64, hi: int = 2048) -> int:
    """mult x the `pct`-th percentile of the demonstration length in tokens, clamped to [lo, hi]."""
    lens = sorted(len(tokenizer(d, add_special_tokens=False)["input_ids"]) for d in demos)
    k = min(len(lens) - 1, max(0, int(round(pct / 100.0 * (len(lens) - 1)))))
    return int(min(hi, max(lo, round(mult * lens[k]))))


def load_retention_prompts(path: str, limit: Optional[int] = None) -> list[str]:
    """Reads data/retention_prompts.jsonl (field 'prompt'). Warns if the contamination marker is missing."""
    meta = os.path.splitext(path)[0] + ".meta.json"
    if not os.path.exists(meta):
        print(f"[warn] {meta} not found: retention prompts were not produced by prepare_retention_prompts.py "
              f"(contamination check not recorded).")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line)["prompt"])
    return out[:limit] if limit else out
