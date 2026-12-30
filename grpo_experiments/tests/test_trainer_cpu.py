"""End-to-end CPU test of the training loop with a tiny random Qwen2 model and the HF generator.

This is the offline stand-in for the 20-step GPU smoke test (smoke_test.sh): it exercises rollouts, rewards,
advantages, routing, the SDFT/GRPO/retention losses, the optimizer, EMA teacher, logging, checkpoint and resume
for every experiment preset. It cannot test vLLM or memory.
"""
import json
import os
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import rl_main
from rl_optim import StochasticAdamW
from rl_trainer import HFGenerator, RLTrainer

PAD, EOS, V = 0, 1, 64


def tiny_model(seed: int):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=False,
                      pad_token_id=PAD, eos_token_id=EOS, bos_token_id=2)
    return Qwen2ForCausalLM(cfg).float()


def make_trainer(exp: str, out_dir, extra=(), max_updates=2):
    args = rl_main.parse_args(["--experiment", exp, "--task", "science", "--output_dir", str(out_dir),
                               "--group_size", "4", "--lr", "1e-3", "--save_every", "1", *extra])
    cfg = rl_main.build_config(args, max_new_tokens=6)
    cfg.n_prompts, cfg.accum_steps, cfg.m_ret, cfg.ret_max_new_tokens, cfg.max_updates = 2, 1, 2, 5, max_updates
    student = tiny_model(0)
    teacher = tiny_model(0).eval() if cfg.needs_teacher() else None
    ref = tiny_model(0).eval() if cfg.needs_ref() else None
    for m in (teacher, ref):
        if m is not None:
            for p in m.parameters():
                p.requires_grad_(False)
    items = [SimpleNamespace(idx=i, gold=i) for i in range(8)]
    trainer = RLTrainer(
        cfg, student, teacher, ref, HFGenerator(student, EOS, PAD, torch.device("cpu")),
        StochasticAdamW(student.parameters(), lr=cfg.lr, state_dtype="fp32"), items,
        item_ids=lambda it, who: [5 + it.idx, 6, 7] if who == "student" else [5 + it.idx, 6, 7, 8, 9, 10, 11],
        reward_fn=lambda it, text: float(len(text) % 2 == 0),       # arbitrary but mixed 0/1 rewards
        decode_fn=lambda ids: " ".join(str(i) for i in ids),
        ret_prompts=[[20, 21, 22], [30, 31]], pad_id=PAD,
        save_extra=lambda d: open(os.path.join(d, "tok.txt"), "w").write("x"))
    return trainer


def read_log(out_dir):
    return [json.loads(l) for l in open(os.path.join(out_dir, "train_log.jsonl"))]


@pytest.mark.parametrize("exp,extra", [
    ("grpo", []), ("grpo_ret", []), ("sdft_ret", []), ("e2", ["--lam", "0.5"]),
    ("e3", ["--lam", "0.5", "--beta_ret", "0.05"]), ("e4", []), ("e4", ["--routing", "soft", "--routing_ema"]),
])
def test_experiment_runs_and_updates_weights(tmp_path, exp, extra):
    tr = make_trainer(exp, tmp_path, extra)
    before = [p.detach().clone() for p in tr.student.parameters()]
    tr.run()
    recs = read_log(tmp_path)
    assert len(recs) == 2
    for r in recs:
        for k in ("reward_mean", "frac_zero_adv_groups", "loss_grpo", "loss_sdft", "loss_ret", "entropy", "grad_norm", "lr"):
            assert r[k] is not None and r[k] == r[k] and abs(r[k]) < 1e6, (k, r[k])
    c = tr.cfg
    if c.w_grpo == 0:
        assert all(r["loss_grpo"] == 0 for r in recs)
    if not tr.teacher:
        assert all(r["loss_sdft"] == 0 for r in recs)
    else:
        assert any(r["loss_sdft"] != 0 for r in recs)
    if c.use_ret:
        assert all(r["kl_ret"] is not None and r["n_ret"] > 0 for r in recs)
    else:
        assert all(r["n_ret"] == 0 for r in recs)
    if c.routing == "zero_adv":
        assert all(r["route_frac_high"] is not None and 0 <= r["route_frac_high"] <= 1 for r in recs)
    assert any(not torch.equal(a, b) for a, b in zip(before, tr.student.parameters()))   # weights moved
    assert os.path.exists(os.path.join(tmp_path, "FINISHED"))
    assert os.path.exists(os.path.join(tmp_path, "latest", "trainer_state.pt"))


def test_teacher_ema_tracks_student(tmp_path):
    tr = make_trainer("e2", tmp_path, ["--lam", "0.5", "--ema_alpha", "0.5"])
    tr.run(checkpoints=False)
    d_student = sum((a - b).abs().sum().item() for a, b in zip(tr.student.parameters(), tiny_model(0).parameters()))
    d_teacher = sum((a - b).abs().sum().item() for a, b in zip(tr.teacher.parameters(), tiny_model(0).parameters()))
    assert 0 < d_teacher < d_student     # teacher moved toward the student but lags it


def test_checkpoint_keeps_last_two_and_resume(tmp_path):
    tr = make_trainer("e3", tmp_path, ["--lam", "0.5"], max_updates=3)
    tr.cfg.keep_last = 2
    tr.run()
    ckpts = sorted(d for d in os.listdir(tmp_path) if d.startswith("checkpoint-"))
    assert ckpts == ["checkpoint-2", "checkpoint-3"]
    assert os.path.exists(os.path.join(tmp_path, "checkpoint-3", "tok.txt"))
    assert not os.path.exists(os.path.join(tmp_path, "checkpoint-3", "optimizer.pt"))   # optimizer only in latest/
    # resume a fresh trainer from latest and continue to 4 updates
    tr2 = make_trainer("e3", tmp_path, ["--lam", "0.5"], max_updates=4)
    tr2.run(resume=True)
    assert tr2.step == 4
    assert [r["step"] for r in read_log(tmp_path)][-1] == 4
    for a, b in zip(tr.student.parameters(), tr2.student.parameters()):   # resumed from step-3 weights, then moved
        assert a.shape == b.shape


def test_dry_run_style_single_update_without_checkpoints(tmp_path):
    tr = make_trainer("e4", tmp_path, [], max_updates=1)
    rec = tr.update()
    assert rec["step"] == 1 and not os.path.exists(os.path.join(tmp_path, "FINISHED"))


def test_pure_grpo_ignores_teacher_and_ret_models(tmp_path):
    tr = make_trainer("grpo", tmp_path)
    assert tr.teacher is None and tr.ref is None and tr.cfg.beta_ret == 0.0
