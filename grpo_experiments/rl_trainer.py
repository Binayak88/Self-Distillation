"""Training loop for GRPO / SDFT / retention-regularised variants.

The loop works on token ids and plain callables, so it can be tested on CPU with a tiny random model and the
HF generator, and run on GPU with vLLM (see rl_main.py). One optimizer update =
`accum_steps` generation batches, each with N task prompts x G rollouts and M retention prompts x 1 rollout.
All rollouts of an update are generated from the same weights (one policy update per rollout batch, ratio = 1).
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Protocol

import torch

import rl_core as C
from rl_optim import cosine_with_warmup, ema_update


# --------------------------------------------------------------------------- config
@dataclass
class RLConfig:
    experiment: str = "e2"
    task: str = "tool-use"
    # batch
    n_prompts: int = 2           # N task prompts per generation batch
    m_ret: int = 2               # M retention prompts per generation batch
    group_size: int = 4          # G
    accum_steps: int = 2         # generation batches per optimizer update (16 task rollouts at defaults)
    micro_bs: int = 1
    epochs: float = 1.0
    max_updates: Optional[int] = None
    # sampling
    temperature: float = 1.0
    max_new_tokens: int = 512
    ret_max_new_tokens: int = 256
    # loss weights
    w_grpo: float = 1.0
    w_sdft: float = 0.5
    routing: str = "const"       # const | zero_adv | soft
    lam: float = 0.5
    lam_min: float = 0.1
    lam_max: float = 1.0
    gamma: float = 1.0
    routing_ema: bool = False
    routing_ema_decay: float = 0.5
    beta_ret: float = 0.0
    use_ret: bool = False
    ret_direction: str = "student_teacher"   # KL(student || pi0) ("teacher_student" = KL(pi0 || student))
    ret_budget: Optional[float] = None       # eps for dual ascent on beta_ret (off by default)
    ret_dual_lr: float = 0.5
    beta_grpo: float = 0.0
    clip_eps: float = 0.2
    alpha: float = 0.0           # SDFT KL direction, as in the repo (0 = KL(teacher||student))
    skip_first_tokens: int = 3
    ema_alpha: float = 0.01      # ref_model_mixup_alpha
    ema_rounding: str = "nearest"
    tis: bool = True             # truncated importance sampling vs vLLM logprobs (repo default on)
    tis_cap: float = 2.0
    kl_chunk: int = 128
    # optimisation
    lr: float = 2e-6
    weight_decay: float = 0.0
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    # io
    seed: int = 42
    save_every: int = 50
    keep_last: int = 2
    output_dir: str = "outputs/rl_run"

    def needs_teacher(self) -> bool:
        return self.w_sdft > 0 or self.routing != "const"

    def needs_ref(self) -> bool:
        return self.beta_grpo > 0 or self.use_ret


@dataclass
class Rollout:
    kind: str                    # "task" | "ret"
    prompt_ids: list[int]
    comp_ids: list[int]
    teacher_ids: Optional[list[int]] = None
    vllm_logps: Optional[list[float]] = None
    group: int = -1
    adv: float = 0.0
    w_sdft: float = 0.0
    reward: float = 0.0


class Generator(Protocol):
    def generate(self, prompt_ids: list[list[int]], n: int, max_new_tokens: int, temperature: float
                 ) -> list[list[tuple[list[int], Optional[list[float]]]]]: ...
    def mark_stale(self) -> None: ...


# --------------------------------------------------------------------------- helpers
def _pad(seqs: list[list[int]], pad_id: int, left: bool, device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        if left:
            ids[i, width - len(s):] = torch.tensor(s, dtype=torch.long)
            mask[i, width - len(s):] = 1
        else:
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, :len(s)] = 1
    return ids.to(device), mask.to(device)


def completion_logits(model, prompts: list[list[int]], comps: list[list[int]], pad_id: int, device
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Logits that predict each completion token. Returns (logits (B,T,V), comp_ids (B,T), comp_mask (B,T)).

    Prompts are left-padded and completions right-padded as in the repo; position ids come from the attention
    mask so left padding does not shift positions."""
    p_ids, p_mask = _pad(prompts, pad_id, True, device)
    c_ids, c_mask = _pad(comps, pad_id, False, device)
    ids = torch.cat([p_ids, c_ids], 1)
    mask = torch.cat([p_mask, c_mask], 1)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    t = c_ids.size(1)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=t + 1)
    return out.logits[:, :-1, :], c_ids, c_mask


def _pad_float(rows: list[Optional[list[float]]], width: int, device) -> Optional[torch.Tensor]:
    if any(r is None for r in rows):
        return None
    t = torch.zeros((len(rows), width))
    for i, r in enumerate(rows):
        t[i, :len(r)] = torch.tensor(r)
    return t.to(device)


class HFGenerator:
    """Reference generator using HF `generate` (CPU tests / fallback). Returns no logprobs, so TIS is skipped."""

    def __init__(self, model, eos_id: int, pad_id: int, device) -> None:
        self.model, self.eos_id, self.pad_id, self.device = model, eos_id, pad_id, device

    def mark_stale(self) -> None:
        pass

    @torch.no_grad()
    def generate(self, prompt_ids, n, max_new_tokens, temperature):
        was_training = self.model.training
        self.model.eval()
        out = []
        for ids in prompt_ids:
            x = torch.tensor([ids], device=self.device)
            y = self.model.generate(x, attention_mask=torch.ones_like(x), do_sample=True, temperature=temperature,
                                    top_k=0, top_p=1.0, max_new_tokens=max_new_tokens, num_return_sequences=n,
                                    pad_token_id=self.pad_id, eos_token_id=self.eos_id, use_cache=True)
            group = []
            for row in y[:, x.size(1):].tolist():
                if self.eos_id in row:
                    row = row[:row.index(self.eos_id) + 1]
                group.append((row, None))
            out.append(group)
        self.model.train(was_training)
        return out


# --------------------------------------------------------------------------- trainer
class RLTrainer:
    def __init__(self, cfg: RLConfig, student, teacher, ref, generator: Generator, optimizer,
                 task_items: list[Any], item_ids: Callable[[Any, str], list[int]], reward_fn: Callable[[Any, str], float],
                 decode_fn: Callable[[list[int]], str], ret_prompts: list[list[int]], pad_id: int,
                 save_extra: Optional[Callable[[str], None]] = None, dual: Optional[C.DualAscent] = None) -> None:
        self.cfg, self.student, self.teacher, self.ref = cfg, student, teacher, ref
        self.gen, self.opt = generator, optimizer
        self.items, self.item_ids, self.reward_fn, self.decode = task_items, item_ids, reward_fn, decode_fn
        self.ret_prompts, self.pad_id = ret_prompts, pad_id
        self.save_extra = save_extra
        self.device = next(student.parameters()).device
        self.history = C.SuccessHistory(cfg.routing_ema_decay)
        self.dual = dual
        self.beta_ret = cfg.beta_ret
        self.rng = random.Random(cfg.seed)
        self.order: list[int] = []
        self.step = 0
        os.makedirs(cfg.output_dir, exist_ok=True)
        self.log_path = os.path.join(cfg.output_dir, "train_log.jsonl")
        self.direction = C.direction_from_alpha(cfg.alpha)

    # ---- sampling
    def _next_items(self, k: int) -> list[Any]:
        out = []
        for _ in range(k):
            if not self.order:
                self.order = list(range(len(self.items)))
                self.rng.shuffle(self.order)
            out.append(self.items[self.order.pop()])
        return out

    def num_updates(self) -> int:
        per_update = self.cfg.n_prompts * self.cfg.accum_steps
        total = math.ceil(self.cfg.epochs * len(self.items) / per_update)
        return min(total, self.cfg.max_updates) if self.cfg.max_updates else total

    # ---- one update
    def collect(self) -> tuple[list[Rollout], dict]:
        c = self.cfg
        n_p = c.n_prompts * c.accum_steps
        items = self._next_items(n_p)
        stu_ids = [self.item_ids(it, "student") for it in items]
        t0 = time.time()
        gens = self.gen.generate(stu_ids, c.group_size, c.max_new_tokens, c.temperature)
        rewards = torch.zeros(n_p, c.group_size)
        for i, (it, grp) in enumerate(zip(items, gens)):
            for j, (comp, _) in enumerate(grp):
                rewards[i, j] = self.reward_fn(it, self.decode(comp))
        adv, zero_std = C.group_advantages(rewards)
        p = C.success_rate(rewards)
        p_route = self.history.update([it.idx for it in items], p) if c.routing_ema else p
        w = C.routing_weights(p_route, c.routing, c.lam, c.lam_min, c.lam_max, c.gamma) \
            if c.routing != "const" else torch.full_like(p, c.w_sdft)
        rolls: list[Rollout] = []
        for i, (it, grp) in enumerate(zip(items, gens)):
            t_ids = self.item_ids(it, "teacher") if self.teacher is not None else None
            for j, (comp, lp) in enumerate(grp):
                rolls.append(Rollout("task", stu_ids[i], comp, t_ids, lp, i, float(adv[i, j]), float(w[i]), float(rewards[i, j])))
        n_ret = 0
        if c.use_ret and self.ret_prompts:
            n_ret = c.m_ret * c.accum_steps
            rp = [self.rng.choice(self.ret_prompts) for _ in range(n_ret)]
            for grp, ids in zip(self.gen.generate(rp, 1, c.ret_max_new_tokens, c.temperature), rp):
                comp, lp = grp[0]
                rolls.append(Rollout("ret", ids, comp, None, lp))
        stats = {
            "reward_mean": float(rewards.mean()), "frac_zero_adv_groups": float(zero_std.float().mean()),
            "success_rate_mean": float(p.mean()), "gen_seconds": time.time() - t0,
            "route_frac_high": float((w >= (c.lam_max - 1e-9)).float().mean()) if c.routing == "zero_adv" else None,
            "route_frac_low": float((w <= (c.lam_min + 1e-9)).float().mean()) if c.routing == "zero_adv" else None,
            "w_sdft_mean": float(w.mean()),
            "resp_len_task": sum(len(r.comp_ids) for r in rolls if r.kind == "task") / max(1, sum(r.kind == "task" for r in rolls)),
            "n_task": sum(r.kind == "task" for r in rolls), "n_ret": n_ret,
        }
        return rolls, stats

    def update(self) -> dict:
        c = self.cfg
        rolls, stats = self.collect()
        task = [r for r in rolls if r.kind == "task"]
        ret = [r for r in rolls if r.kind == "ret"]
        self.student.train()
        self.opt.zero_grad(set_to_none=True)
        denom_tokens = float(sum(len(r.comp_ids) for r in task))
        n_task = len(task)
        acc = {"l_grpo": 0.0, "l_sdft": 0.0, "l_ret": 0.0, "kl_sdft": 0.0, "kl_ret": 0.0, "entropy": 0.0,
               "kl_ref": 0.0, "clip_frac": 0.0, "is_ratio_mean": 0.0, "n_is": 0}
        use_sdft = self.teacher is not None
        for s in range(0, n_task, c.micro_bs):
            mb = task[s:s + c.micro_bs]
            logits, cids, cmask = completion_logits(self.student, [r.prompt_ids for r in mb], [r.comp_ids for r in mb], self.pad_id, self.device)
            logp = C.selected_logps(logits, cids, c.temperature)
            vl = _pad_float([r.vllm_logps for r in mb], cids.size(1), self.device) if c.tis else None
            maskf = cmask.float()
            loss = torch.zeros((), device=self.device)
            tok_is = None
            if vl is not None:
                tok_is = torch.clamp(torch.exp(logp.detach() - vl), max=c.tis_cap)
                acc["is_ratio_mean"] += float((tok_is * maskf).sum()); acc["n_is"] += int(maskf.sum())
            if c.w_grpo > 0:
                adv = torch.tensor([r.adv for r in mb], device=self.device)
                ref_lp = None
                if c.beta_grpo > 0 and self.ref is not None:
                    with torch.no_grad():
                        rl, rc, _ = completion_logits(self.ref, [r.prompt_ids for r in mb], [r.comp_ids for r in mb], self.pad_id, self.device)
                        ref_lp = C.selected_logps(rl, rc, c.temperature)
                lg, info = C.grpo_token_loss(logp, adv, maskf, denom_tokens, None, c.clip_eps, ref_lp, c.beta_grpo, tok_is)
                loss = loss + c.w_grpo * lg
                acc["l_grpo"] += float(lg.detach()) * c.w_grpo
                acc["kl_ref"] += float(info["kl_to_ref_sum"]); acc["clip_frac"] += float(info["clip_frac_sum"])
            if use_sdft:
                with torch.no_grad():
                    tl, tc, tm = completion_logits(self.teacher, [r.teacher_ids for r in mb], [r.comp_ids for r in mb], self.pad_id, self.device)
                per_tok = C.chunked_kl(logits, tl, self.direction, c.alpha, c.temperature, c.kl_chunk)
                lmask = C.completion_loss_mask(cmask, c.skip_first_tokens).float()
                seq_w = C.sequence_is_weight(logp, vl, lmask, c.tis_cap) if vl is not None else None
                seq = C.sdft_sequence_loss(per_tok, lmask, seq_w)
                w = torch.tensor([r.w_sdft for r in mb], device=self.device)
                ls = (w * seq).sum() / n_task
                loss = loss + ls
                acc["l_sdft"] += float(ls.detach())
                acc["kl_sdft"] += float((C.retention_sequence_loss(per_tok.detach(), lmask)).sum()) / n_task
            if loss.requires_grad:
                loss.backward()
            with torch.no_grad():
                acc["entropy"] += float((C.chunked_entropy(logits.detach(), c.temperature) * maskf).sum())
        if ret and self.beta_ret > 0 or (ret and self.dual is not None):
            for s in range(0, len(ret), c.micro_bs):
                mb = ret[s:s + c.micro_bs]
                logits, cids, cmask = completion_logits(self.student, [r.prompt_ids for r in mb], [r.comp_ids for r in mb], self.pad_id, self.device)
                with torch.no_grad():
                    rl, _, _ = completion_logits(self.ref, [r.prompt_ids for r in mb], [r.comp_ids for r in mb], self.pad_id, self.device)
                per_tok = C.chunked_kl(logits, rl, c.ret_direction, 0.0, c.temperature, c.kl_chunk)
                seq = C.retention_sequence_loss(per_tok, cmask.float())
                lr_ = self.beta_ret * seq.sum() / len(ret)
                if lr_.requires_grad:
                    lr_.backward()
                acc["l_ret"] += float(lr_.detach())
                acc["kl_ret"] += float(seq.detach().sum()) / len(ret)
            if self.dual is not None:
                self.beta_ret = self.dual.step(acc["kl_ret"])
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.student.parameters(), c.max_grad_norm))
        total = self.num_updates()
        mult = cosine_with_warmup(self.step, total, c.warmup_ratio)
        for g in self.opt.param_groups:
            g["lr"] = c.lr * mult
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        if self.teacher is not None:
            ema_update(self.teacher, self.student, c.ema_alpha, c.ema_rounding)
        self.gen.mark_stale()
        self.step += 1
        ntok = max(1.0, denom_tokens)
        rec = {
            "step": self.step, "lr": c.lr * mult, "grad_norm": gnorm, **stats,
            "loss_grpo": acc["l_grpo"], "loss_sdft": acc["l_sdft"], "loss_ret": acc["l_ret"],
            "kl_sdft_student_teacher": acc["kl_sdft"], "kl_ret": acc["kl_ret"] if ret else None,
            "kl_to_base_grpo": acc["kl_ref"] / ntok if c.beta_grpo > 0 else None,
            "beta_ret": self.beta_ret, "entropy": acc["entropy"] / ntok, "clip_frac": acc["clip_frac"] / ntok,
            "is_ratio_mean": acc["is_ratio_mean"] / acc["n_is"] if acc["n_is"] else None,
            "gpu_mem_alloc_gb": torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else None,
            "gpu_mem_peak_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
        }
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    # ---- run / checkpoints
    def run(self, resume: bool = False, checkpoints: bool = True) -> None:
        if resume:
            self.load_latest()
        total = self.num_updates()
        while self.step < total:
            rec = self.update()
            print(f"[step {rec['step']}/{total}] reward={rec['reward_mean']:.3f} zero_adv={rec['frac_zero_adv_groups']:.2f} "
                  f"l_grpo={rec['loss_grpo']:.4f} l_sdft={rec['loss_sdft']:.4f} kl_ret={rec['kl_ret']} gn={rec['grad_norm']:.2f}", flush=True)
            if checkpoints and (self.step % self.cfg.save_every == 0 or self.step == total):
                self.save(self.step, final=self.step == total)
        if checkpoints:
            open(os.path.join(self.cfg.output_dir, "FINISHED"), "w").write(str(self.step))

    def save(self, step: int, final: bool = False) -> None:
        out = os.path.join(self.cfg.output_dir, f"checkpoint-{step}")
        self.student.save_pretrained(out, safe_serialization=True)  # weights only (bf16)
        if self.save_extra:
            self.save_extra(out)
        ckpts = sorted(glob.glob(os.path.join(self.cfg.output_dir, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
        for old in ckpts[:-self.cfg.keep_last]:
            shutil.rmtree(old, ignore_errors=True)
        latest = os.path.join(self.cfg.output_dir, "latest")
        os.makedirs(latest, exist_ok=True)
        torch.save({
            "step": self.step, "optimizer": self.opt.state_dict(), "student": self.student.state_dict(),
            "teacher": self.teacher.state_dict() if self.teacher is not None else None,
            "history": self.history.state, "beta_ret": self.beta_ret, "order": self.order,
            "rng": self.rng.getstate(), "torch_rng": torch.get_rng_state(),
        }, os.path.join(latest, "trainer_state.pt"))

    def load_latest(self) -> None:
        path = os.path.join(self.cfg.output_dir, "latest", "trainer_state.pt")
        if not os.path.exists(path):
            print("[resume] no latest/trainer_state.pt, starting from scratch")
            return
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.student.load_state_dict(st["student"])
        if self.teacher is not None and st["teacher"] is not None:
            self.teacher.load_state_dict(st["teacher"])
        self.opt.load_state_dict(st["optimizer"])
        self.step, self.history.state, self.beta_ret, self.order = st["step"], st["history"], st["beta_ret"], st["order"]
        self.rng.setstate(st["rng"]); torch.set_rng_state(st["torch_rng"])
        self.gen.mark_stale()
        print(f"[resume] resumed at step {self.step}")
