# GRPO experiments (branch `exp_GRPO`)

Goal: reduce catastrophic forgetting of Qwen2.5-3B-Instruct while keeping new-task accuracy at or above the E1 SDFT result
(tool-use 58.76%, science 70.41%; IFEval prompt-level -14.4 / -20.9 points vs base, other benchmarks -1 to -4 points).

Everything here is new. No existing file is modified and `run_all_3b.sh` is never rerun. Read `NOTES_step0.md` first (how the repo's SDFT works,
conflicts with the spec and the decisions taken).

## Files

| File | Purpose |
|---|---|
| `rl_main.py` | Entry point: `--experiment {e2,e3,e4,grpo,grpo_ret,sdft_ret} --task {tool-use,science}` |
| `rl_trainer.py` | Training loop (rollouts, rewards, losses, optimizer, EMA teacher, logging, checkpoints, resume) |
| `rl_core.py` | Pure-torch math: advantages, masks, chunked full-vocab KL, GRPO / SDFT / retention losses, routing, dual ascent |
| `rl_optim.py` | bf16-safe AdamW with stochastic rounding, EMA update, LR schedule |
| `rl_rewards.py`, `rl_data.py` | Rewards reusing `eval_tooluse.py` / `eval_science.py`; data, val split, teacher prompts |
| `eval_domain.py` | Domain accuracy (val/test), checkpoint selection on val, lm_eval forgetting, `--quick_eval` |
| `compare_e2_e4.py` | Comparison table with deltas vs base, average prior capability, paired bootstrap CIs |
| `prepare_retention_prompts.py`, `check_contamination.py` | Retention prompt set and 8-gram contamination filter |
| `run_e2.sh`, `run_e3.sh`, `run_e4.sh`, `smoke_test.sh`, `_run_lib.sh` | Run scripts (no sweep is launched without explicit lists) |
| `tests/` | pytest, offline |

## Method

One update = `accum_steps` (2) generation batches of N = 2 task prompts x G = 4 rollouts + M = 2 retention prompts x 1 rollout
(16 task rollouts and 4 retention rollouts), all sampled from the same weights, so the policy ratio is 1 (PPO clipping is implemented anyway).

`L = w_grpo * L_GRPO + sum_prompts w_sdft(p) * L_SDFT + beta_ret * L_ret`

- **GRPO:** binary reward, `A = (r - mean) / (std + 1e-4)` per group (zero-variance groups: A = 0), token-level clipped policy gradient, optional k3 KL to the base model (`--beta_grpo`).
- **SDFT term:** the repo's loss on the same rollouts: full-vocabulary `KL(teacher || student)` (`--alpha 0`), EMA teacher (`--ema_alpha 0.01`) conditioned on query + demonstration with the repo's template, first 3 completion tokens masked, per-sequence mean, TIS weight vs the vLLM logprobs (cap 2).
- **Retention:** the student generates (<= 256 tokens) from `data/retention_prompts.jsonl`, loss = full-vocabulary `KL(student || pi0)` per token against the frozen base model (`--ret_direction teacher_student` flips it), computed in sequence chunks.
- **E2:** `w_sdft = --lam` (0.5), no retention. **E3:** E2 + `beta_ret` (0.05). **E4:** E3 with `w_sdft` routed per prompt group by success rate p
  (`--routing zero_adv`: `lam_max` if p = 0 else `lam_min`; `--routing soft`: `lam_max * (1 - p)^gamma`; `--routing_ema` smooths p per prompt; `--ret_budget eps` turns on dual ascent for `beta_ret`).
- **Controls:** `grpo` (no SDFT, no retention), `grpo_ret` (no SDFT), `sdft_ret` (no GRPO, `w_sdft = 1`).
- **Init:** `--init_from` (default `outputs/qwen3b_{tooluse,science}/checkpoint-{4046,6685}`, else the base model). pi0 is always `--model_name`.

## Defaults (my guesses, as requested)

lr 2e-6 (full fine-tuning), G = 4, 1 epoch, lambda 0.5, lambda_max 1.0, lambda_min 0.1, beta_ret 0.05, beta_grpo 0, clip 0.2, grad-norm clip 1.0,
cosine schedule with 10% warmup (as the repo), `max_new_tokens` = 1.5 x p95 of the demonstration length (tokens), temperature 1.0, seed 42.

## Run commands

```bash
cd /hdd/brijraj/Binayak/selfdistill/replicate_try_3B      # repo root on the research machine
source distil_env_3b/bin/activate
export HF_ALLOW_CODE_EVAL=1 WANDB_DISABLED=true WANDB_MODE=offline HF_HUB_OFFLINE=1

# 0. tests (CPU, offline)
python -m pytest grpo_experiments/tests -q

# 1. retention prompts (path to your local instruction data; benchmark copies for the contamination filter)
python grpo_experiments/prepare_retention_prompts.py --source /path/to/instructions.jsonl --field instruction \
  --benchmark ifeval=/path/ifeval --benchmark mmlu=/path/mmlu --benchmark hellaswag=/path/hellaswag \
  --benchmark truthfulqa=/path/truthfulqa --benchmark winogrande=/path/winogrande --benchmark humaneval=/path/humaneval

# 2. memory check on 2 prompts (prints peak GPU memory, runs 1 update)
python grpo_experiments/rl_main.py --experiment e4 --task science --output_dir outputs/dry --dry_run

# 3. 20-update smoke test of every experiment with Qwen2.5-0.5B-Instruct
./grpo_experiments/smoke_test.sh

# 4. one run (training, then val-based checkpoint selection, then test accuracy + lm_eval forgetting)
python grpo_experiments/rl_main.py --experiment e2 --task tool-use --lam 0.5 --output_dir outputs/rl_e2_tool-use_lam0.5
python grpo_experiments/eval_domain.py --task tool-use --run_dir outputs/rl_e2_tool-use_lam0.5 --select_best_on_val --final

# 5. scripted loops (explicit lists, both tasks)
./grpo_experiments/run_e2.sh --lams "0.25 0.5"
./grpo_experiments/run_e3.sh --lams "0.5" --betas "0.02 0.05"
./grpo_experiments/run_e4.sh --lams "1.0" --betas "0.05" --routings "zero_adv soft"

# 6. quick development eval and the comparison table
python grpo_experiments/eval_domain.py --lm_eval_only --quick_eval --checkpoint outputs/rl_e2_tool-use_lam0.5/checkpoint-50
python grpo_experiments/compare_e2_e4.py --task tool-use --ref SDFT --entry "base=<forget_dir>|<domain.json>" --entry "SFT=..." --entry "SDFT=..." --entry "E2=..."
```

Resume an interrupted run by repeating the same command with `--resume` (the scripts do this automatically). Finished runs contain a `FINISHED` file and are skipped.

## Memory (48 GB), estimate only (not measured: no GPU was available while writing this)

3.09B parameters = 6.2 GB per bf16 copy. Training phase (vLLM asleep): student 6.2 + grads 6.2 + optimizer states 12.4 (bf16 moments) + EMA teacher 6.2 + pi0 6.2 = 37 GB + activations
(gradient checkpointing, micro-batch 1, KL in 128-token chunks) about 2-4 GB. Generation phase: gradients are freed, so student + states + teacher + pi0 = 31 GB + vLLM 9.6 GB (`--gpu_memory_utilization 0.2`).
Both phases fit in 48 GB on paper, with little slack. `--opt_state_dtype fp32` adds 12 GB and would not fit. The shared GPU must be free (`nvidia-smi`). If `--dry_run` shows an OOM, the options are:
`--optimizer adamw8bit` (note: not rounding-safe in pure bf16), moving pi0 or the EMA teacher to CPU, or a smaller `--gpu_memory_utilization`. None of these is applied silently.

## Tests

`python -m pytest grpo_experiments/tests -q` (53 tests, offline, CPU): advantages and zero-variance groups, loss masks, chunked KL equals naive KL (values and gradients, three directions),
GRPO gradient and clipping, routing weights, dual ascent, optimizer and stochastic rounding, reward functions on known examples, consistency checks
(a) `w_sdft = 0, beta_ret = 0` reduces to pure GRPO, (b) `w_grpo = 0` matches the repo SDFT formula (the formula from `distil_trainer.py` is re-typed in the test, since `trl` is not installed here),
and an end-to-end loop with a tiny random Qwen2 model for every experiment preset, including checkpoint, keep-last-2 and resume.
