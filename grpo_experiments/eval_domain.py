"""Evaluation for the RL runs: domain accuracy (val / test) with the repo's scorers, and lm_eval forgetting.

  # domain accuracy of one checkpoint (greedy). val = held-out part of train_data; test = eval_data
  python grpo_experiments/eval_domain.py --task science --checkpoint outputs/rl_e4_x/checkpoint-100 --split val
  # pick the best checkpoint of a run on VALIDATION, then evaluate that one on TEST + forgetting
  python grpo_experiments/eval_domain.py --task science --run_dir outputs/rl_e4_x --select_best_on_val --final
  # quick development check (ifeval + hellaswag, 500 examples each)
  python grpo_experiments/eval_domain.py --lm_eval_only --checkpoint <path> --quick_eval

Checkpoints are never selected on test. Each checkpoint is evaluated in its own process so vLLM memory is freed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rl_data import DATA_DIRS, REPO_ROOT, load_task  # noqa: E402
from rl_rewards import _import_repo_module  # noqa: E402

FORGET_TASKS = "hellaswag,humaneval,ifeval,mmlu,truthfulqa_mc2,winogrande"
MAX_NEW = {"tool-use": 1024, "science": 2048}  # same as eval_tooluse.py / eval_science.py


def _items(task: str, split: str, run_dir: str | None):
    """[(prompt_msgs, gold)] for the requested split."""
    if split == "test":
        from datasets import load_from_disk

        ds = load_from_disk(os.path.join(REPO_ROOT, DATA_DIRS[task][1]))
        if task == "tool-use":
            return [([{"role": "user", "content": r["prompt"]}], r["golden_answer"]) for r in ds]
        return [(r["prompt"], r["answer"]) for r in ds]
    seed, val_size = 42, 200
    if run_dir and os.path.exists(os.path.join(run_dir, "config.json")):
        cfg = json.load(open(os.path.join(run_dir, "config.json")))
        seed, val_size = cfg["seed"], len(cfg["val_idx"])
    _, val = load_task(task, seed, val_size)
    return [(it.prompt_msgs, it.gold) for it in val]


def evaluate_domain(task: str, checkpoint: str, split: str, out_dir: str, run_dir: str | None = None,
                    gpu_util: float = 0.8) -> dict:
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    items = _items(task, split, run_dir)
    tok = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    kw = {"max_model_len": 4096} if task == "science" else {}
    llm = LLM(model=checkpoint, gpu_memory_utilization=gpu_util, dtype=torch.bfloat16, trust_remote_code=True, **kw)
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m, _ in items]
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW[task], stop_token_ids=[tok.eos_token_id] if tok.eos_token_id else None)
    responses = [o.outputs[0].text for o in llm.generate(prompts, sp)]
    mod = _import_repo_module("eval_tooluse" if task == "tool-use" else "eval_science")
    scores = mod.evaluate_correctness(responses, [g for _, g in items])
    res = {"accuracy": float(np.mean(scores)), "num_correct": int(sum(scores)), "num_total": len(scores),
           "per_sample_scores": scores, "split": split,
           "config": {"model_path": checkpoint, "max_new_tokens": MAX_NEW[task], "temperature": 0.0}}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, "eval_results.json"), "w"), indent=2)
    json.dump([{"response": r, "correct": bool(s)} for r, s in zip(responses, scores)],
              open(os.path.join(out_dir, "eval_responses.json"), "w"), indent=2)
    print(f"[{split}] {checkpoint}: {res['num_correct']}/{res['num_total']} = {res['accuracy'] * 100:.2f}%")
    return res


def run_lm_eval(checkpoint: str, out_dir: str, quick: bool = False, batch_size: str = "auto") -> None:
    """lm_eval 0.4.9.1, hf backend, bf16. ASSUMPTION: run_forget_rest.sh is not in this checkout, so batch size /
    few-shot defaults are lm_eval defaults; diff this command against that script before comparing numbers."""
    tasks = "ifeval,hellaswag" if quick else FORGET_TASKS
    cmd = ["lm_eval", "--model", "hf", "--model_args", f"pretrained={checkpoint},dtype=bfloat16",
           "--tasks", tasks, "--batch_size", batch_size, "--output_path", out_dir, "--confirm_run_unsafe_code"]
    if quick:
        cmd += ["--limit", "500"]
    env = dict(os.environ, HF_ALLOW_CODE_EVAL="1", WANDB_DISABLED="true", WANDB_MODE="offline", HF_HUB_OFFLINE="1")
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)  # raises on a non-zero exit code (no hidden failures)


def select_best_on_val(run_dir: str, task: str) -> str:
    """Evaluate every kept checkpoint on VAL (one process each), return the best path; ties -> later step."""
    ckpts = sorted(glob.glob(os.path.join(run_dir, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    if not ckpts:
        raise SystemExit(f"no checkpoint-* folders in {run_dir}")
    scores = {}
    for c in ckpts:
        out = os.path.join(c, "val_eval")
        if not os.path.exists(os.path.join(out, "eval_results.json")):
            subprocess.run([sys.executable, __file__, "--task", task, "--checkpoint", c, "--split", "val",
                            "--out_dir", out, "--run_dir", run_dir], check=True)
        scores[c] = json.load(open(os.path.join(out, "eval_results.json")))["accuracy"]
    best = max(ckpts, key=lambda c: (scores[c], int(c.rsplit("-", 1)[1])))
    json.dump({"selected": best, "val_accuracy": scores}, open(os.path.join(run_dir, "selected.json"), "w"), indent=2)
    print(f"selected on val: {best} ({scores[best] * 100:.2f}%)")
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["tool-use", "science"])
    ap.add_argument("--checkpoint")
    ap.add_argument("--run_dir")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out_dir")
    ap.add_argument("--select_best_on_val", action="store_true")
    ap.add_argument("--final", action="store_true", help="after selection: test accuracy + full forgetting suite")
    ap.add_argument("--lm_eval_only", action="store_true")
    ap.add_argument("--quick_eval", action="store_true", help="ifeval + hellaswag, --limit 500")
    ap.add_argument("--batch_size", default="auto")
    ap.add_argument("--gpu_util", type=float, default=0.8)
    a = ap.parse_args()

    ckpt = a.checkpoint
    if a.select_best_on_val:
        ckpt = select_best_on_val(a.run_dir, a.task)
        if not a.final:
            return
    if ckpt is None:
        raise SystemExit("need --checkpoint or --run_dir with --select_best_on_val")
    out = a.out_dir or os.path.join(ckpt, f"{a.split}_eval")
    if a.lm_eval_only or a.quick_eval:
        run_lm_eval(ckpt, a.out_dir or os.path.join(ckpt, "quick_eval" if a.quick_eval else "forgetting"), a.quick_eval, a.batch_size)
        return
    if a.final:
        evaluate_domain(a.task, ckpt, "test", os.path.join(ckpt, "test_eval"), a.run_dir, a.gpu_util)
        run_lm_eval(ckpt, os.path.join(ckpt, "forgetting"), False, a.batch_size)
        return
    evaluate_domain(a.task, ckpt, a.split, out, a.run_dir, a.gpu_util)


if __name__ == "__main__":
    main()
