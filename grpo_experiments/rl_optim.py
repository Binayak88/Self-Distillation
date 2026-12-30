"""bf16-safe optimizer and small training utilities.

Why: the repo trains pure-bf16 weights. bf16 keeps ~3 significant digits, so with lr 2e-6 an AdamW step is
~1e-4 of a typical weight and round-to-nearest discards it (the weights never move). `StochasticAdamW` does
the update in float32 and writes it back with stochastic rounding, which is unbiased: the expected bf16 value
equals the float32 value, so small updates accumulate in expectation without fp32 master weights (12 GB more).
"""
from __future__ import annotations

import math
from typing import Iterable

import torch


def stochastic_round_to_bf16(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Unbiased float32 -> bfloat16 rounding.

    bf16 is the top 16 bits of float32. Adding uniform noise in [0, 2^16) to the low 16 bits and truncating
    rounds up with probability equal to the discarded fraction.
    """
    bits = x.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=x.device, generator=generator)
    bits = (bits + noise) & -65536  # 0xFFFF0000
    return bits.view(torch.float32).to(torch.bfloat16)


class StochasticAdamW(torch.optim.Optimizer):
    """AdamW (decoupled weight decay) with float32 math and stochastic rounding for bf16 parameters.

    state_dtype: "bf16" stores both moments in bf16 (24 -> 12 GB for 3B params); "fp32" in float32.
    Non-bf16 parameters are updated in place without rounding tricks.
    """

    def __init__(self, params: Iterable, lr: float = 2e-6, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0, state_dtype: str = "bf16",
                 generator: torch.Generator | None = None) -> None:
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.state_dtype = torch.bfloat16 if state_dtype == "bf16" else torch.float32
        self.generator = generator

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p, dtype=self.state_dtype)
                    st["v"] = torch.zeros_like(p, dtype=self.state_dtype)
                st["step"] += 1
                t = st["step"]
                g = p.grad.float()
                m = st["m"].float().mul_(b1).add_(g, alpha=1 - b1)
                v = st["v"].float().mul_(b2).addcmul_(g, g, value=1 - b2)
                st["m"].copy_(m)
                st["v"].copy_(v)
                denom = (v / (1 - b2 ** t)).sqrt_().add_(group["eps"])
                p32 = p.float()
                if group["weight_decay"]:
                    p32.mul_(1 - group["lr"] * group["weight_decay"])
                p32.addcdiv_(m / (1 - b1 ** t), denom, value=-group["lr"])
                if p.dtype == torch.bfloat16:
                    p.copy_(stochastic_round_to_bf16(p32, self.generator))
                else:
                    p.copy_(p32)


def build_optimizer(params, name: str, lr: float, weight_decay: float, state_dtype: str):
    """name: 'sr_adamw' (default) or 'adamw8bit' (bitsandbytes, optional; not rounding-safe in pure bf16)."""
    if name == "sr_adamw":
        return StochasticAdamW(params, lr=lr, weight_decay=weight_decay, state_dtype=state_dtype)
    if name == "adamw8bit":
        import bitsandbytes as bnb  # type: ignore

        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(name)


def cosine_with_warmup(step: int, total: int, warmup_ratio: float = 0.1) -> float:
    """LR multiplier, matching the repo (`warmup_ratio=0.1`, cosine)."""
    warm = max(1, int(total * warmup_ratio))
    if step < warm:
        return (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def ema_update(teacher: torch.nn.Module, student: torch.nn.Module, alpha: float, rounding: str = "nearest") -> None:
    """teacher = alpha * student + (1 - alpha) * teacher, parameter by parameter (repo update).

    rounding="nearest" is the repo behaviour (bf16 arithmetic); "stochastic" does the math in float32 and
    rounds stochastically, which keeps tiny student/teacher differences from being rounded away.
    """
    for tp, sp in zip(teacher.parameters(), student.parameters()):
        if rounding == "stochastic" and tp.dtype == torch.bfloat16:
            tp.copy_(stochastic_round_to_bf16(tp.float().mul_(1 - alpha).add_(sp.float(), alpha=alpha)))
        else:
            tp.data.mul_(1.0 - alpha).add_(sp.data, alpha=alpha)
