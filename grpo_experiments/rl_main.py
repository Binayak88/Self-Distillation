"""Entry point: GRPO / SDFT / retention experiments on Qwen2.5-3B-Instruct.

  python grpo_experiments/rl_main.py --experiment e4 --task science --output_dir outputs/rl_e4_science_x

Experiments: e2, e3, e4, grpo, grpo_ret, sdft_ret (see rl_core.PRESETS). Add new files only; existing training
scripts are not touched.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import rl_core as C
from rl_data import REPO_ROOT, chat_ids, load_retention_prompts, load_task, max_new_tokens_from_demos
from rl_optim import build_optimizer
from rl_rewards import reward_for
from rl_trainer import HFGenerator, RLConfig, RLTrainer

DEFAULT_INIT = {  # existing E1 SDFT checkpoints (see project-report-3B.md)
    "tool-use": "outputs/qwen3b_tooluse/checkpoint-4046",
    "science": "outputs/qwen3b_science/checkpoint-6685",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", required=True, choices=list(C.PRESETS))
    p.add_argument("--task", required=True, choices=["tool-use", "science"])
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_name", default="Qwen/Qwen2.5-3B-Instruct", help="base model (pi0, tokenizer fallback)")
    p.add_argument("--init_from", default=None, help="student/teacher init; default = E1 SDFT checkpoint, else base")
    p.add_argument("--seed", type=int, default=42)
    # rollouts / batch
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--n_prompts", type=int, default=2)
    p.add_argument("--m_ret", type=int, default=2)
    p.add_argument("--accum_steps", type=int, default=2, help="generation batches per optimizer update")
    p.add_argument("--micro_bs", type=int, default=1)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max_updates", type=int, default=None)
    p.add_argument("--max_new_tokens", type=int, default=None, help="default 1.5 x p95 demonstration length")
    p.add_argument("--ret_max_new_tokens", type=int, default=256)
    # loss
    p.add_argument("--lam", type=float, default=0.5, help="constant w_sdft for e2/e3")
    p.add_argument("--routing", choices=["const", "zero_adv", "soft"], default=None)
    p.add_argument("--lam_min", type=float, default=0.1)
    p.add_argument("--lam_max", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--routing_ema", action="store_true")
    p.add_argument("--routing_ema_decay", type=float, default=0.5)
    p.add_argument("--beta_ret", type=float, default=0.05)
    p.add_argument("--ret_direction", choices=["student_teacher", "teacher_student"], default="student_teacher",
                   help="student_teacher = KL(student || pi0)")
    p.add_argument("--ret_budget", type=float, default=None, help="enable dual ascent: keep retention KL near this value")
    p.add_argument("--ret_dual_lr", type=float, default=0.5)
    p.add_argument("--beta_grpo", type=float, default=0.0)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--alpha", type=float, default=0.0, help="SDFT KL direction (repo: 0)")
    p.add_argument("--skip_first_tokens", type=int, default=3)
    p.add_argument("--ema_alpha", type=float, default=0.01, help="repo ref_model_mixup_alpha")
    p.add_argument("--ema_rounding", choices=["nearest", "stochastic"], default="nearest")
    p.add_argument("--no_tis", action="store_true", help="disable vLLM importance-sampling correction")
    p.add_argument("--kl_chunk", type=int, default=128)
    # optimisation / memory
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--optimizer", choices=["sr_adamw", "adamw8bit"], default="sr_adamw")
    p.add_argument("--opt_state_dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--no_grad_ckpt", action="store_true")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.2, help="vLLM share of the GPU")
    p.add_argument("--generator", choices=["vllm", "hf"], default="vllm")
    # data / io
    p.add_argument("--val_size", type=int, default=200)
    p.add_argument("--retention_path", default=os.path.join(REPO_ROOT, "data", "retention_prompts.jsonl"))
    p.add_argument("--save_every", type=int, default=50)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="build everything on 2 prompts, run 1 update, print memory")
    return p.parse_args(argv)


def build_config(a, max_new_tokens: int) -> RLConfig:
    pre = C.PRESETS[a.experiment]
    w_sdft = a.lam if pre["w_sdft"] is None else pre["w_sdft"]
    routing = a.routing or pre["routing"]
    if a.experiment in ("e2", "e3", "grpo", "grpo_ret", "sdft_ret") and routing != "const":
        raise SystemExit(f"--routing {routing} is only meaningful for e4")
    return RLConfig(
        experiment=a.experiment, task=a.task, n_prompts=a.n_prompts, m_ret=a.m_ret, group_size=a.group_size,
        accum_steps=a.accum_steps, micro_bs=a.micro_bs, epochs=a.epochs, max_updates=a.max_updates,
        max_new_tokens=max_new_tokens, ret_max_new_tokens=a.ret_max_new_tokens, w_grpo=pre["w_grpo"], w_sdft=w_sdft,
        routing=routing, lam=a.lam, lam_min=a.lam_min, lam_max=a.lam_max, gamma=a.gamma, routing_ema=a.routing_ema,
        routing_ema_decay=a.routing_ema_decay, beta_ret=a.beta_ret if pre["use_ret"] else 0.0, use_ret=pre["use_ret"],
        ret_direction=a.ret_direction, ret_budget=a.ret_budget, ret_dual_lr=a.ret_dual_lr, beta_grpo=a.beta_grpo,
        clip_eps=a.clip_eps, alpha=a.alpha, skip_first_tokens=a.skip_first_tokens, ema_alpha=a.ema_alpha,
        ema_rounding=a.ema_rounding, tis=not a.no_tis, kl_chunk=a.kl_chunk, lr=a.lr, weight_decay=a.weight_decay,
        seed=a.seed, save_every=a.save_every, output_dir=a.output_dir)


class VLLMGenerator:
    """Colocated vLLM engine with sleep mode, weights pushed from the student like the repo's `_move_model_to_vllm`."""

    def __init__(self, student, model_path: str, gpu_util: float, max_model_len: int, seed: int) -> None:
        for k, v in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "localhost", "MASTER_PORT": "29511"}.items():
            os.environ.setdefault(k, v)
        from vllm import LLM  # lazy: not needed for unit tests

        self.student = student
        self.llm = LLM(model=model_path, tensor_parallel_size=1, gpu_memory_utilization=gpu_util, max_num_seqs=32,
                       max_model_len=max_model_len, distributed_executor_backend="external_launcher", seed=seed,
                       max_num_batched_tokens=4096, enable_sleep_mode=True, logprobs_mode="processed_logprobs",
                       dtype="bfloat16")
        self.stale = True
        self.llm.sleep(level=1)

    def mark_stale(self) -> None:
        self.stale = True

    def _push_weights(self) -> None:
        model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
        for name, param in self.student.named_parameters():
            model.load_weights([(name.replace("_checkpoint_wrapped_module.", ""), param.data)])
        self.llm.reset_prefix_cache()
        self.stale = False

    def generate(self, prompt_ids, n, max_new_tokens, temperature):
        from vllm import SamplingParams

        torch.cuda.empty_cache()
        self.llm.wake_up()
        if self.stale:
            self._push_weights()
        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, top_k=-1, max_tokens=max_new_tokens, logprobs=0)
        outs = self.llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], sampling_params=sp, use_tqdm=False)
        res = []
        for o in outs:
            grp = []
            for c in o.outputs:
                grp.append((list(c.token_ids), [lp[t].logprob for t, lp in zip(c.token_ids, c.logprobs)]))
            res.append(grp)
        self.llm.sleep(level=1)
        return res


def main(argv=None) -> None:
    a = parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.output_dir, exist_ok=True)
    init = a.init_from
    if init is None:
        cand = os.path.join(REPO_ROOT, DEFAULT_INIT[a.task])
        init = cand if os.path.isdir(cand) else a.model_name
        if init == a.model_name:
            print(f"[warn] E1 SDFT checkpoint {cand} not found, initialising from the base model")
    tok_src = init if os.path.exists(os.path.join(init, "tokenizer_config.json")) else a.model_name
    tok = AutoTokenizer.from_pretrained(tok_src)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    train_items, val_items = load_task(a.task, a.seed, a.val_size)
    max_new = a.max_new_tokens or max_new_tokens_from_demos(tok, [it.demo_text for it in train_items])
    if a.dry_run:
        train_items = train_items[:2]
    cfg = build_config(a, max_new)
    if a.dry_run:
        cfg.n_prompts, cfg.accum_steps, cfg.max_updates, cfg.m_ret = 2, 1, 1, 2
    with open(os.path.join(a.output_dir, "config.json"), "w") as f:
        json.dump({"config": dataclasses.asdict(cfg), "args": vars(a), "init_from": init, "seed": a.seed,
                   "val_idx": [it.idx for it in val_items], "n_train": len(train_items),
                   "versions": {"torch": torch.__version__, "python": platform.python_version()}}, f, indent=2)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load = lambda path: AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(dev)
    student = load(init)
    student.config.use_cache = False
    if not a.no_grad_ckpt:
        student.gradient_checkpointing_enable()
    teacher = None
    if cfg.needs_teacher():
        teacher = load(init).eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
    ref = None
    if cfg.needs_ref():
        ref = load(a.model_name).eval()
        for q in ref.parameters():
            q.requires_grad_(False)

    max_len = 1024 + max(max_new, cfg.ret_max_new_tokens)
    gen = (VLLMGenerator(student, init, a.gpu_memory_utilization, max_len, a.seed)
           if a.generator == "vllm" and dev.type == "cuda" else HFGenerator(student, tok.eos_token_id, pad_id, dev))
    ret_prompts: list[list[int]] = []
    if cfg.use_ret:
        texts = load_retention_prompts(a.retention_path, 8 if a.dry_run else None)
        ret_prompts = [chat_ids(tok, [{"role": "user", "content": t}]) for t in texts]

    opt = build_optimizer([q for q in student.parameters() if q.requires_grad], a.optimizer, cfg.lr, cfg.weight_decay, a.opt_state_dtype)
    dual = C.DualAscent(cfg.beta_ret, cfg.ret_budget, cfg.ret_dual_lr) if cfg.ret_budget is not None else None
    trainer = RLTrainer(
        cfg, student, teacher, ref, gen, opt, train_items,
        item_ids=lambda it, who: chat_ids(tok, it.prompt_msgs if who == "student" else it.teacher_msgs),
        reward_fn=lambda it, text: reward_for(cfg.task, text, it.gold),
        decode_fn=lambda ids: tok.decode(ids, skip_special_tokens=True),
        ret_prompts=ret_prompts, pad_id=pad_id, save_extra=lambda d: tok.save_pretrained(d), dual=dual)

    if a.dry_run:
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rec = trainer.update()
        peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None
        print(json.dumps({"dry_run": True, "device": str(dev), "peak_alloc_gb": peak, "step_record": rec}, indent=2))
        if peak is None:
            print("[dry_run] no CUDA device: peak GPU memory was not measured")
        return
    trainer.run(resume=a.resume)


if __name__ == "__main__":
    main()
