"""Offline unit tests for rl_core / rl_optim (CPU, no network, no vllm/trl)."""
import pytest
import torch
import torch.nn.functional as F

import rl_core as C
from rl_optim import StochasticAdamW, ema_update, stochastic_round_to_bf16


# ---------------------------------------------------------------- advantages
def test_advantages_normalised_and_zero_var():
    r = torch.tensor([[1., 0., 0., 1.], [0., 0., 0., 0.], [1., 1., 1., 1.], [1., 0., 0., 0.]])
    adv, zs = C.group_advantages(r)
    assert zs.tolist() == [False, True, True, False]
    assert torch.all(adv[1] == 0) and torch.all(adv[2] == 0)
    assert abs(adv[0].mean().item()) < 1e-6
    expected = (r[0] - r[0].mean()) / (r[0].std() + 1e-4)
    assert torch.allclose(adv[0], expected)
    assert adv[3].sum().abs() < 1e-5 and adv[3][0] > 0


def test_advantages_group_of_one_is_zero():
    adv, zs = C.group_advantages(torch.tensor([[1.], [0.]]))
    assert torch.all(adv == 0) and zs.all()


# ---------------------------------------------------------------- masks
def test_loss_mask_skips_first_k_only_in_loss():
    cm = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    lm = C.completion_loss_mask(cm, 3)
    assert lm.tolist() == [[0, 0, 0, 1, 1], [0, 0, 0, 0, 0]]
    assert cm.tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]  # attention mask untouched
    assert C.completion_loss_mask(cm, 0) is cm


# ---------------------------------------------------------------- chunked KL
def naive_repo_kl(s_logits, t_logits, alpha):
    """Verbatim formula from DistilTrainer._compute_loss (distil_trainer.py lines ~1658-1676)."""
    all_logps = F.log_softmax(s_logits.float(), -1)
    teacher_all_logps = F.log_softmax(t_logits.float(), -1)
    from torch.nn.functional import kl_div
    if alpha == 0:
        kl = kl_div(all_logps, teacher_all_logps, reduction="none", log_target=True)
    elif alpha == 1:
        kl = kl_div(teacher_all_logps, all_logps, reduction="none", log_target=True)
    else:
        a = torch.tensor(alpha, dtype=all_logps.dtype)
        mix = torch.logsumexp(torch.stack([all_logps + torch.log(1 - a), teacher_all_logps + torch.log(a)]), dim=0)
        kl = a * kl_div(mix, teacher_all_logps, reduction="none", log_target=True) + \
            (1 - a) * kl_div(mix, all_logps, reduction="none", log_target=True)
    return kl.sum(-1)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 0.5])
@pytest.mark.parametrize("chunk", [1, 3, 7, 128])
def test_chunked_kl_equals_naive(alpha, chunk):
    torch.manual_seed(0)
    s = torch.randn(2, 7, 31, requires_grad=True)
    t = torch.randn(2, 7, 31)
    out = C.chunked_kl(s, t, C.direction_from_alpha(alpha), alpha, 1.0, chunk)
    ref = naive_repo_kl(s, t, alpha)
    assert torch.allclose(out, ref, atol=1e-5)
    g1, = torch.autograd.grad(out.sum(), s)
    s2 = s.detach().clone().requires_grad_(True)
    g2, = torch.autograd.grad(naive_repo_kl(s2, t, alpha).sum(), s2)
    assert torch.allclose(g1, g2, atol=1e-5)


def test_kl_is_zero_for_equal_logits_and_nonnegative():
    x = torch.randn(1, 4, 11)
    assert C.chunked_kl(x, x.clone(), "student_teacher", chunk=2).abs().max() < 1e-6
    assert (C.chunked_kl(x, torch.randn(1, 4, 11), "teacher_student", chunk=2) >= -1e-6).all()


def test_retention_direction_is_student_to_ref():
    """student_teacher must equal KL(student || ref) = sum p_s (log p_s - log p_ref)."""
    s, r = torch.randn(1, 3, 9), torch.randn(1, 3, 9)
    ps, pr = F.softmax(s, -1), F.softmax(r, -1)
    manual = (ps * (ps.log() - pr.log())).sum(-1)
    assert torch.allclose(C.chunked_kl(s, r, "student_teacher", chunk=2), manual, atol=1e-5)


# ---------------------------------------------------------------- GRPO / SDFT / routing
def test_grpo_loss_gradient_is_minus_adv_times_grad_logp():
    logp = torch.tensor([[-1.0, -2.0, -0.5]], requires_grad=True)
    mask = torch.tensor([[1., 1., 0.]])
    loss, _ = C.grpo_token_loss(logp, torch.tensor([2.0]), mask, denom=2.0)
    loss.backward()
    assert torch.allclose(logp.grad, torch.tensor([[-1.0, -1.0, 0.0]]))  # -A/denom on unmasked tokens


def test_grpo_clipping_blocks_gradient_outside_trust_region():
    logp = torch.tensor([[0.0]], requires_grad=True)
    old = torch.tensor([[-1.0]])  # ratio = e ~ 2.7 > 1.2 with A > 0 -> clipped, no gradient
    loss, _ = C.grpo_token_loss(logp, torch.tensor([1.0]), torch.ones(1, 1), 1.0, old_logp=old)
    loss.backward()
    assert logp.grad.item() == 0.0


def test_grpo_beta_kl_positive_and_zero_when_equal():
    lp = torch.tensor([[-1.0, -1.0]], requires_grad=True)
    _, i0 = C.grpo_token_loss(lp, torch.zeros(1), torch.ones(1, 2), 2.0, ref_logp=lp.detach().clone(), beta=0.1)
    assert i0["kl_to_ref_sum"].item() == pytest.approx(0.0, abs=1e-7)
    _, i1 = C.grpo_token_loss(lp, torch.zeros(1), torch.ones(1, 2), 2.0, ref_logp=lp.detach() - 0.5, beta=0.1)
    assert i1["kl_to_ref_sum"].item() > 0


def test_routing_weights():
    p = torch.tensor([0.0, 0.25, 1.0])
    assert C.routing_weights(p, "const", lam=0.5).tolist() == [0.5, 0.5, 0.5]
    assert C.routing_weights(p, "zero_adv", lam_min=0.1, lam_max=1.0).tolist() == pytest.approx([1.0, 0.1, 0.1])
    assert C.routing_weights(p, "soft", lam_max=1.0, gamma=1.0).tolist() == pytest.approx([1.0, 0.75, 0.0])
    assert C.routing_weights(p, "soft", lam_max=2.0, gamma=2.0).tolist() == pytest.approx([2.0, 2 * 0.5625, 0.0])


def test_success_history_ema():
    h = C.SuccessHistory(0.5)
    assert h.update([1, 2], torch.tensor([1.0, 0.0])).tolist() == [1.0, 0.0]
    assert h.update([1], torch.tensor([0.0])).tolist() == [0.5]


def test_dual_ascent_moves_toward_budget():
    d = C.DualAscent(beta=0.05, eps=0.1, lr=1.0)
    assert d.step(0.3) == pytest.approx(0.25)   # KL above budget -> beta up
    assert d.step(0.0) == pytest.approx(0.15)   # below -> down
    assert d.step(-5.0) == 0.0                  # clipped at 0


# ---------------------------------------------------------------- consistency checks
def _toy(seed=0, b=3, t=6, v=17):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(b, t, v, generator=g, requires_grad=True)
    te = torch.randn(b, t, v, generator=g)
    ids = torch.randint(0, v, (b, t), generator=g)
    mask = torch.tensor([[1] * 6, [1] * 4 + [0] * 2, [1] * 5 + [0]])
    return s, te, ids, mask


def test_consistency_a_zero_sdft_zero_ret_reduces_to_pure_grpo():
    s, te, ids, mask = _toy()
    adv = torch.tensor([1.0, -0.5, 0.0])
    logp = C.selected_logps(s, ids)
    lg, _ = C.grpo_token_loss(logp, adv, mask.float(), denom=float(mask.sum()))
    kl = C.chunked_kl(s, te, "teacher_student", chunk=2)
    lm = C.completion_loss_mask(mask, 3).float()
    l_sdft = (torch.zeros(3) * C.sdft_sequence_loss(kl, lm)).sum()         # w_sdft = 0
    l_ret = torch.tensor(5.0)                                              # would matter if beta_ret != 0
    total = C.combine_losses(1.0, lg, l_sdft, 0.0, l_ret)                  # beta_ret = 0
    assert torch.allclose(total, lg)
    g_total, = torch.autograd.grad(total, s, retain_graph=True)
    g_pure, = torch.autograd.grad(lg, s)
    assert torch.allclose(g_total, g_pure)


def test_consistency_b_w_grpo_zero_matches_repo_sdft_loss():
    """Repo: loss = mean_seq( sum(kl*mask)/max(sum(mask),1) ) with mask skipping the first 3 tokens."""
    s, te, ids, mask = _toy()
    skip = (torch.arange(mask.size(1)).unsqueeze(0) >= 3).int()
    repo_mask = mask * skip
    repo_kl = naive_repo_kl(s, te, 0.0)
    repo_loss = ((repo_kl * repo_mask).sum(-1) / repo_mask.sum(-1).clamp(min=1.0)).mean()
    kl = C.chunked_kl(s, te, "teacher_student", 0.0, 1.0, 2)
    seq = C.sdft_sequence_loss(kl, C.completion_loss_mask(mask, 3).float())
    mine = C.combine_losses(0.0, torch.tensor(7.0), (torch.ones(3) * seq).sum() / 3, 0.0, torch.tensor(0.0))
    assert torch.allclose(mine, repo_loss, atol=1e-6)
    # with sequence importance weights, as in the repo
    ratio = torch.rand(3, 6) + 0.5
    w = (ratio * repo_mask).sum(-1) / repo_mask.sum(-1).clamp(min=1.0)
    repo_w = (((repo_kl * w.unsqueeze(-1)) * repo_mask).sum(-1) / repo_mask.sum(-1).clamp(min=1.0)).mean()
    mine_w = C.sdft_sequence_loss(kl, repo_mask.float(), w).mean()
    assert torch.allclose(mine_w, repo_w, atol=1e-6)


def test_sequence_is_weight_matches_repo_formula():
    logp = torch.randn(2, 4)
    vl = logp + torch.randn(2, 4) * 0.3
    m = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 0]]).float()
    exp = (torch.clamp(torch.exp(logp - vl), max=2.0) * m).sum(-1) / m.sum(-1)
    assert torch.allclose(C.sequence_is_weight(logp, vl, m, 2.0), exp)


def test_presets_match_spec():
    P = C.PRESETS
    assert (P["grpo"]["w_grpo"], P["grpo"]["w_sdft"], P["grpo"]["use_ret"]) == (1.0, 0.0, False)
    assert (P["grpo_ret"]["w_sdft"], P["grpo_ret"]["use_ret"]) == (0.0, True)
    assert (P["sdft_ret"]["w_grpo"], P["sdft_ret"]["w_sdft"], P["sdft_ret"]["use_ret"]) == (0.0, 1.0, True)
    assert P["e2"]["use_ret"] is False and P["e3"]["use_ret"] is True and P["e4"]["routing"] == "zero_adv"


# ---------------------------------------------------------------- optimizer
def test_stochastic_rounding_is_unbiased():
    x = torch.full((200000,), 1.0 + 2 ** -10)   # between the bf16 neighbours 1.0 and 1 + 2^-7
    r = stochastic_round_to_bf16(x).float()
    assert set(r.unique().tolist()) <= {1.0, 1.0 + 2 ** -7}
    assert r.mean().item() == pytest.approx(x.mean().item(), rel=0, abs=2e-4)


def test_stochastic_adamw_moves_bf16_weights_where_plain_adamw_stalls():
    torch.manual_seed(0)

    def run(opt_cls, **kw):
        p = torch.nn.Parameter(torch.full((20000,), 0.5, dtype=torch.bfloat16))
        opt = opt_cls([p], lr=1e-6, **kw)
        for _ in range(200):
            p.grad = torch.ones_like(p)
            opt.step()
        return (p.float() - 0.5).mean().item()

    plain = run(torch.optim.AdamW, weight_decay=0.0)
    sr = run(StochasticAdamW, weight_decay=0.0, state_dtype="fp32")
    assert plain == 0.0                                  # 1e-6 updates vanish in bf16 round-to-nearest
    assert sr == pytest.approx(-200 * 1e-6, rel=0.2)     # about lr * steps for a constant gradient


def test_ema_update_matches_formula():
    a, b = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    exp = [0.9 * y.data + 0.1 * x.data for x, y in zip(a.parameters(), b.parameters())]
    ema_update(b, a, 0.1)
    for e, y in zip(exp, b.parameters()):
        assert torch.allclose(e, y.data, atol=1e-6)
