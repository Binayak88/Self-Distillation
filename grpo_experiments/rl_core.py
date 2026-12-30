"""Pure-torch math for the GRPO / SDFT / retention experiments.

Nothing here imports trl or vllm, so it is unit-testable on CPU.
Shapes: B = rollouts in a micro-batch, T = completion length, V = vocabulary.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# --------------------------------------------------------------------------- advantages
def group_advantages(rewards: torch.Tensor, eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-normalised advantages.

    Args:
        rewards: (P, G) rewards, G rollouts for each of P prompts.
    Returns:
        advantages (P, G) = (r - mean) / (std + eps) with the unbiased std (as TRL's GRPO does);
        zero_std (P,) bool, True for groups whose rewards are all equal. Those get A = 0 exactly.
        With G = 1 every group is zero-variance.
    """
    p, g = rewards.shape
    mean = rewards.mean(dim=1, keepdim=True)
    if g == 1:
        return torch.zeros_like(rewards), torch.ones(p, dtype=torch.bool, device=rewards.device)
    std = rewards.std(dim=1, keepdim=True)
    zero_std = (rewards.max(dim=1).values - rewards.min(dim=1).values) < 1e-8
    adv = (rewards - mean) / (std + eps)
    adv = torch.where(zero_std.unsqueeze(1), torch.zeros_like(adv), adv)
    return adv, zero_std


def success_rate(rewards: torch.Tensor) -> torch.Tensor:
    """(P, G) binary rewards -> (P,) success rate p."""
    return rewards.float().mean(dim=1)


# --------------------------------------------------------------------------- masks
def completion_loss_mask(completion_mask: torch.Tensor, skip_first: int) -> torch.Tensor:
    """Mask for the SDFT loss: zero the first `skip_first` completion positions (repo: 3).

    The attention mask is left untouched by the caller; only the loss mask changes.
    """
    if skip_first <= 0:
        return completion_mask
    pos = torch.arange(completion_mask.size(1), device=completion_mask.device).unsqueeze(0)
    return completion_mask * (pos >= skip_first).to(completion_mask.dtype)


# --------------------------------------------------------------------------- log-probs
def selected_logps(logits: torch.Tensor, ids: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """log pi(ids) per position. logits (B,T,V), ids (B,T) -> (B,T). Row-wise to bound memory."""
    out = []
    for i in range(logits.size(0)):
        lp = torch.log_softmax(logits[i].float() / temperature, dim=-1)
        out.append(lp.gather(-1, ids[i].unsqueeze(-1)).squeeze(-1))
    return torch.stack(out, 0)


# --------------------------------------------------------------------------- full-vocab KL
def _kl_chunk(s_logits: torch.Tensor, t_logits: torch.Tensor, direction: str, alpha: float,
              temperature: float) -> torch.Tensor:
    """Per-position divergence for one chunk. (B,c,V) x2 -> (B,c)."""
    s = torch.log_softmax(s_logits.float() / temperature, dim=-1)
    t = torch.log_softmax(t_logits.float() / temperature, dim=-1)
    if direction == "teacher_student":  # KL(teacher || student); repo "forward" KL, alpha = 0
        return F.kl_div(s, t, reduction="none", log_target=True).sum(-1)
    if direction == "student_teacher":  # KL(student || teacher); repo alpha = 1
        return F.kl_div(t, s, reduction="none", log_target=True).sum(-1)
    if direction == "jsd":  # generalised JSD, repo for 0 < alpha < 1
        a = torch.tensor(alpha, dtype=s.dtype, device=s.device)
        mix = torch.logsumexp(torch.stack([s + torch.log(1 - a), t + torch.log(a)]), dim=0)
        kl_t = F.kl_div(mix, t, reduction="none", log_target=True)
        kl_s = F.kl_div(mix, s, reduction="none", log_target=True)
        return (a * kl_t + (1 - a) * kl_s).sum(-1)
    raise ValueError(direction)


def direction_from_alpha(alpha: float) -> str:
    """Map the repo's `alpha` to a direction name."""
    return "teacher_student" if alpha == 0 else ("student_teacher" if alpha == 1 else "jsd")


def chunked_kl(student_logits: torch.Tensor, other_logits: torch.Tensor, direction: str = "teacher_student",
               alpha: float = 0.0, temperature: float = 1.0, chunk: int = 128,
               use_checkpoint: bool = True) -> torch.Tensor:
    """Full-vocabulary per-token divergence computed in sequence chunks.

    The float32 (B, chunk, V) log-softmax tensors are the memory peak (V is about 152k for Qwen2.5), so the
    sequence axis is split; with `use_checkpoint` each chunk is recomputed in backward instead of being stored.
    Gradients flow to `student_logits` only (`other_logits` is detached).

    Returns (B, T), identical to the unchunked computation.
    """
    other_logits = other_logits.detach()
    outs = []
    for start in range(0, student_logits.size(1), chunk):
        s = student_logits[:, start:start + chunk]
        t = other_logits[:, start:start + chunk]
        if use_checkpoint and s.requires_grad:
            outs.append(checkpoint(_kl_chunk, s, t, direction, alpha, temperature, use_reentrant=False))
        else:
            outs.append(_kl_chunk(s, t, direction, alpha, temperature))
    return torch.cat(outs, dim=1)


@torch.no_grad()
def chunked_entropy(logits: torch.Tensor, temperature: float = 1.0, chunk: int = 128) -> torch.Tensor:
    """Policy entropy per position, (B,T)."""
    outs = []
    for start in range(0, logits.size(1), chunk):
        lp = torch.log_softmax(logits[:, start:start + chunk].float() / temperature, dim=-1)
        outs.append(-(lp.exp() * lp).sum(-1))
    return torch.cat(outs, dim=1)


# --------------------------------------------------------------------------- loss terms
def grpo_token_loss(logp: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor, denom: float,
                    old_logp: Optional[torch.Tensor] = None, clip_eps: float = 0.2,
                    ref_logp: Optional[torch.Tensor] = None, beta: float = 0.0,
                    is_weight: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, dict]:
    """Token-level clipped policy-gradient loss (no value model).

    loss = sum_tokens mask * [ -min(r A, clip(r, 1-e, 1+e) A) * w_is + beta * k3(ref, logp) ] / denom

    `r = exp(logp - old_logp)`. With a single update per rollout batch old_logp = logp.detach() and r = 1,
    so the gradient is -A * grad(logp). `denom` is the total number of unmasked tokens of the whole update
    batch, so that gradient accumulation over micro-batches gives one global token-level mean.
    `is_weight` is the optional truncated importance weight correcting the vLLM/trainer logprob mismatch.
    k3 is the non-negative estimator exp(ref - logp) - (ref - logp) - 1 used by the repo for its KL logging.
    """
    if old_logp is None:
        old_logp = logp.detach()
    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(1)
    pg = -torch.minimum(ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
    if is_weight is not None:
        pg = pg * is_weight
    per_tok = pg
    kl_val = torch.zeros((), device=logp.device)
    if ref_logp is not None and beta > 0:
        d = ref_logp - logp
        k3 = torch.exp(d) - d - 1
        per_tok = per_tok + beta * k3
        kl_val = (k3.detach() * mask).sum()
    loss = (per_tok * mask).sum() / max(denom, 1.0)
    return loss, {"kl_to_ref_sum": kl_val, "clip_frac_sum": (((ratio - 1).abs() > clip_eps).float() * mask).sum().detach()}


def sdft_sequence_loss(per_tok_kl: torch.Tensor, loss_mask: torch.Tensor,
                       seq_is_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per-sequence SDFT loss, exactly as the repo: (sum_t kl*mask)/max(sum_t mask,1), times the sequence
    importance weight. Returns (B,). The caller averages over sequences."""
    if seq_is_weight is not None:
        per_tok_kl = per_tok_kl * seq_is_weight.unsqueeze(1)
    return (per_tok_kl * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1.0)


def sequence_is_weight(logp: torch.Tensor, vllm_logp: torch.Tensor, loss_mask: torch.Tensor,
                       cap: float = 2.0) -> torch.Tensor:
    """Repo's sequence-level truncated importance weight: mean over loss tokens of min(exp(l - v), cap). (B,)"""
    ratio = torch.clamp(torch.exp(logp.detach() - vllm_logp), max=cap)
    return (ratio * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1.0)


def retention_sequence_loss(per_tok_kl: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over tokens per sequence of the retention KL. (B,)"""
    return (per_tok_kl * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)


# --------------------------------------------------------------------------- routing
def routing_weights(p: torch.Tensor, mode: str, lam: float = 0.5, lam_min: float = 0.1, lam_max: float = 1.0,
                    gamma: float = 1.0) -> torch.Tensor:
    """Per-prompt SDFT weight from the group success rate p (P,).

    const:    lam
    zero_adv: lam_max if p == 0 (every rollout failed, GRPO has no signal) else lam_min
    soft:     lam_max * (1 - p) ** gamma
    """
    if mode == "const":
        return torch.full_like(p, lam)
    if mode == "zero_adv":
        return torch.where(p <= 0, torch.full_like(p, lam_max), torch.full_like(p, lam_min))
    if mode == "soft":
        return lam_max * (1 - p).clamp(min=0) ** gamma
    raise ValueError(mode)


class SuccessHistory:
    """Per-prompt EMA of the success rate (decay 0.5 by default). Unseen prompts use the current value."""

    def __init__(self, decay: float = 0.5) -> None:
        self.decay = decay
        self.state: dict[int, float] = {}

    def update(self, ids: list[int], p: torch.Tensor) -> torch.Tensor:
        out = []
        for i, v in zip(ids, p.tolist()):
            prev = self.state.get(i)
            new = v if prev is None else self.decay * prev + (1 - self.decay) * v
            self.state[i] = new
            out.append(new)
        return torch.tensor(out, dtype=p.dtype, device=p.device)


class DualAscent:
    """Adapts beta_ret so that the retention KL stays near `eps`: beta <- clip(beta + lr * (KL - eps), 0, max)."""

    def __init__(self, beta: float, eps: float, lr: float = 0.5, beta_max: float = 10.0) -> None:
        self.beta, self.eps, self.lr, self.beta_max = beta, eps, lr, beta_max

    def step(self, kl: float) -> float:
        self.beta = float(min(max(self.beta + self.lr * (kl - self.eps), 0.0), self.beta_max))
        return self.beta


# --------------------------------------------------------------------------- experiment presets
PRESETS = {
    # name: (w_grpo, sdft_mode, beta_ret)   sdft_mode: None -> w_sdft = 0
    "grpo": dict(w_grpo=1.0, w_sdft=0.0, routing="const", use_ret=False),
    "grpo_ret": dict(w_grpo=1.0, w_sdft=0.0, routing="const", use_ret=True),
    "sdft_ret": dict(w_grpo=0.0, w_sdft=1.0, routing="const", use_ret=True),
    "e2": dict(w_grpo=1.0, w_sdft=None, routing="const", use_ret=False),  # w_sdft = --lam
    "e3": dict(w_grpo=1.0, w_sdft=None, routing="const", use_ret=True),
    "e4": dict(w_grpo=1.0, w_sdft=None, routing="zero_adv", use_ret=True),  # --routing may override
}


def combine_losses(w_grpo: float, l_grpo: torch.Tensor, l_sdft: torch.Tensor, beta_ret: float,
                   l_ret: torch.Tensor) -> torch.Tensor:
    """L = w_grpo * L_GRPO + L_SDFT (already weighted per prompt) + beta_ret * L_ret."""
    return w_grpo * l_grpo + l_sdft + beta_ret * l_ret
