# Final Report — Preserving Conversational Capability in Self-Distillation Fine-Tuning (Course-Project Subset)

**Course:** Deep Generative Models
**Parent project:** MTech Dissertation, *Preserving Conversational Capability in Self-Distillation Fine-Tuning* (Sep 2026 – Apr 2027)
**Base paper:** Shenfeld, Damani, Hübotter, Agrawal. *Self-Distillation Enables Continual Learning*. arXiv:2601.19897
**Reference code:** github.com/idanshen/Self-Distillation
**Sources combined:** `project-report.md` (Phases 1–3, 0.5B) and `project-report-3B.md` (3B)

---

## 1. Problem and scope

SDFT is reported to reduce catastrophic forgetting by letting a demonstration-conditioned copy of the model act as its own on-policy teacher. The teacher signal depends on the base model's in-context learning (ICL) ability. The paper runs on Qwen2.5-7B-Instruct.

This project asks whether the SDFT effect (higher new-task accuracy and less forgetting than plain SFT) holds as model scale is reduced well below 7B, starting at Qwen2.5-0.5B, and whether it holds under QLoRA instead of full fine-tuning.

Planned stages (`problem-definition.md`): (1) literature review, (2) environment setup and 0.5B check, (3) 3B replication, (4) QLoRA on 3B, (5) optional new-domain stretch goal.

Tasks used: Tool Use and Science Q&A (the splits in `data/`). Medical and knowledge acquisition are out of scope.

## 2. Method summary (from the paper)

- One model plays two roles. The teacher sees the query plus an expert demonstration in context. The student sees only the query.
- The student generates its own responses (on-policy). Training minimises a per-token KL divergence between student and teacher on those samples. The paper derives this as an implicit inverse-RL objective, so no explicit reward function is needed.
- The teacher is an EMA of the student's weights. A frozen base-model teacher was stable but weaker, and using the live student as the teacher was unstable.
- Forward KL worked better in practice than the reverse KL the theory suggests. The paper uses an analytic per-token KL estimator with one rollout per prompt.
- Defaults kept in this project: EMA teacher (`ref_model_mixup_alpha`), forward KL (`alpha = 0`), one rollout per prompt (`num_generations = 1`).

**Stated limitations of the paper**
- Depends on the base model's ICL ability: small models (3B) give a weak teacher signal.
- Struggles with large behaviour shifts (for example teaching a non-reasoning model to produce chain-of-thought).
- The student can copy teacher-specific phrasing ("Based on the text…"). Masking the first few tokens reduces this, but the authors call it a heuristic.
- Some forgetting still occurs.
- Cost: about 2.5x training FLOPs and about 4x wall-clock time vs SFT.

## 3. Timeline of work

| Phase | Dates | Stage | Summary |
|---|---|---|---|
| 1 | 25-09-2026 | Planning | Scope and problem definition fixed. Repo set up. Reference implementation and data identified. Qwen2.5 (0.5B → 3B) chosen. |
| 2 | 02-10-2026 to 16-10-2026 | Literature review | Base paper read in full and mapped onto this project. |
| 3 | 17-10-2026 to 29-10-2026 | Environment setup + 0.5B run | SDFT on Qwen2.5-0.5B-Instruct, epoch sweep, domain and forgetting evals. |
| 4 | Training and evals 2026-11 to 2026-12 (see section 5) | 3B run | SDFT on Qwen2.5-3B-Instruct, forgetting evals, SFT baseline, three-way comparison. |

## 4. 0.5B results (Qwen2.5-0.5B-Instruct, SDFT, LR 5e-5)

### Domain accuracy by epochs

| Dataset | Epochs | Accuracy | Note |
|---|---:|---:|---|
| Science | 2 | 23.27% | |
| Science | 5 | 53.45% | Best |
| Science | 7 | 36.69% | Overfitting |
| Tool Use | 2 | 39.18% | Best |
| Tool Use | 5 | 4.12% | Collapse |
| Tool Use | 7 | 8.25% | Collapse |

### Forgetting on general benchmarks (base vs best checkpoints)

| Benchmark | Base | Tool Use (2 ep) | Science (5 ep) | Tool Use Δ | Science Δ |
|---|---:|---:|---:|---:|---:|
| HellaSwag | 52.42% | 49.70% | 50.13% | −2.72 | −2.29 |
| HumanEval | 25.00% | 21.34% | 20.12% | −3.66 | −4.88 |
| IFEval (prompt) | 20.33% | 14.97% | 19.22% | −5.36 | −1.11 |
| MMLU | 45.73% | 43.47% | 40.75% | −2.26 | −4.98 |
| TruthfulQA MC2 | 41.80% | 43.19% | 42.66% | +1.39 | +0.86 |
| Winogrande | 56.27% | 56.04% | 55.96% | −0.24 | −0.32 |

(Δ in absolute percentage points.)

### Findings
- SDFT produces a usable training signal at 0.5B. Science reaches 53.45% at 5 epochs and Tool Use 39.18% at 2 epochs.
- Forgetting is moderate: at most about 5 absolute points on every benchmark. Winogrande is essentially unchanged (< 0.35 points).
- The drops are larger in relative terms. IFEval falls by about 26% relative for Tool Use, and HumanEval by about 15–20% relative for both.
- TruthfulQA MC2 improves slightly for both models (+1.39 / +0.86).
- The pattern differs by domain: the Tool Use model loses most on instruction following (IFEval), and the Science model on MMLU and HumanEval.
- Tool Use is very sensitive to training length: accuracy collapses from 39.18% to 4.12% between 2 and 5 epochs.
- Best 0.5B configurations: Science 5 epochs, Tool Use 2 epochs, both at LR 5e-5.

## 5. 3B results (Qwen2.5-3B-Instruct)

### 5.1 Training

SDFT, TRL-based. Settings from `run_all_3b.sh`: learning rate 5e-5, `--num_prompts_per_batch 2`. The original repo has no SFT mode, so an SFT baseline was added in `sft_main.py`.

| Task | Epochs | Steps | Wall time | Final loss | Final KL approx |
|---|---|---|---|---|---|
| tool-use | 2 | 4046 / 4046 | about 9.5 h | 0.032 | 0.025 |
| science | 5 | 6685 / 6685 | about 18.3 h | 0.023 | 0.027 |

Each SDFT checkpoint is about 18 GB because it includes optimizer state.

### 5.2 SFT baseline setup

- Script `sft_main.py` (TRL `SFTTrainer`, prompt/completion format, loss on demonstration tokens only). `main.py` and the SDFT code are unchanged.
- Targets: tool-use `golden_response` (joined with newlines), science `output_text`. These are the same demonstrations the SDFT teacher sees.
- Matched to SDFT: model, learning rate 5e-5, 2 epochs (tool-use) and 5 epochs (science), batch 1 with gradient accumulation 2, cosine schedule, warmup 0.1, seed 42, bf16.
- Differences: `max_length` 2048, gradient checkpointing on, checkpoints every 200 steps (SDFT: 50).
- Timings: tool-use SFT training about 1 h; science SFT training about 1 h 55 min.
- The SFT learning rate was copied from SDFT and not checked against the paper.

### 5.3 New-task accuracy

| Task | Base | SDFT | SFT |
|---|---|---|---|
| tool-use (97 examples) | 32.99% (32) | 58.76% (57) | 64.95% (63) |
| science (507 examples) | 34.32% (174) | 70.41% (357) | 64.89% (329) |

(Brackets are correct counts.)

### 5.4 Forgetting (lm-evaluation-harness 0.4.9.1)

Tasks: hellaswag (acc_norm), humaneval (pass@1), ifeval (prompt-level strict), mmlu (acc), truthfulqa_mc2 (acc), winogrande (acc).

| Benchmark | Base | SDFT-tool | SFT-tool | SDFT-sci | SFT-sci |
|---|---|---|---|---|---|
| hellaswag | 74.86% | 71.54% | 67.56% | 72.19% | 71.90% |
| humaneval | 47.56% | 52.44% | 31.10% | 45.73% | 52.44% |
| ifeval_prompt | 47.69% | 33.27% | 20.33% | 26.80% | 31.42% |
| mmlu | 65.58% | 62.01% | 60.37% | 63.09% | 62.93% |
| truthfulqa_mc2 | 58.79% | 55.91% | 50.60% | 55.32% | 54.36% |
| winogrande | 69.46% | 68.43% | 67.25% | 70.40% | 63.61% |

Change vs base (percentage points; negative = forgetting):

| Benchmark | SDFT-tool | SFT-tool | SDFT-sci | SFT-sci |
|---|---|---|---|---|
| hellaswag | −3.32 | −7.30 | −2.67 | −2.96 |
| humaneval | +4.88 | −16.46 | −1.83 | +4.88 |
| ifeval_prompt | −14.42 | −27.36 | −20.89 | −16.27 |
| mmlu | −3.57 | −5.21 | −2.49 | −2.65 |
| truthfulqa_mc2 | −2.89 | −8.19 | −3.47 | −4.43 |
| winogrande | −1.03 | −2.21 | +0.95 | −5.84 |

### 5.5 Reading of the 3B results
- Both methods raise new-task accuracy roughly 2x over the base model.
- **Tool-use:** SFT scored 6 points higher on the new task but forgot more on all six benchmarks, most clearly humaneval (−16.5 vs +4.9) and ifeval (−27.4 vs −14.4). This agrees with the paper's claim.
- **Science:** SDFT scored 5.5 points higher on the new task. Forgetting is mixed. SFT was better on humaneval and ifeval, about equal on hellaswag and mmlu, and worse on winogrande (−5.8 vs +1.0) and truthfulqa. Science alone does not show SDFT forgetting less.
- ifeval drops sharply for all four fine-tuned models (−14 to −27 points), including SDFT.

### 5.6 Caveats
- The tool-use eval has 97 examples (standard error about 5 points), so the 6-point SDFT-vs-SFT gap there is within noise. The science eval has 507 examples (about 2 points), so its 5.5-point gap is suggestive, not conclusive.
- One run per method, one seed, one learning rate. The SFT learning rate was not tuned.
- Several forgetting differences (for example winogrande, mmlu) are within the benchmark standard errors of 1 to 4 points.

### 5.7 Problems encountered and fixes
- **First pipeline run (logs 2026-11-10 to 11-11):** training and domain evals completed, but all three forgetting `lm_eval` runs crashed with `ModuleNotFoundError: No module named 'langdetect'` (needed by ifeval). `run_all_3b.sh` did not stop, because piping through `tee` hides the exit code from `set -e`, and `compare_forgetting.py` printed an empty table.
- **Fixes (December):** installed `langdetect` and `immutabledict` in `distil_env_3b`; re-ran the baseline, tool-use and science forgetting evals with `run_forget_rest.sh` (sequential, checks exit codes); moved a stale `--limit 5` test result to `eval_outputs/_limit5_test/`.
- **SFT pipeline interruptions:** a machine reboot on 2026-12-24 at about 15:05 (kernel update) interrupted the first SFT run after a long wait for the GPU. It was restarted on 2026-12-26. The shared GPU was occupied by another project's vLLM server from about 2026-12-21 16:44 to 2026-12-25 04:23, which slowed the SFT tool-use forgetting eval (8.8 h instead of about 3 h) and delayed science training.
- **Pipeline bug:** the "already done" check (shell glob) skipped hidden folders such as `.__outputs__...` and restarted one forgetting eval. It was stopped after about a minute and fixed with `find`. No results were affected.

### 5.8 Run times and environment
- Forgetting evals: baseline about 3 h; tool-use 10:53 to 13:35 and science 13:35 to 17:41 on 2026-12-20, about 6.8 h together.
- Second pipeline run (SFT): about 6 h 20 min (2026-12-26 20:58 to 2026-12-27 03:21). SFT science forgetting eval about 4 h 20 min. SFT checkpoints about 58 GB per folder including optimizer states.
- GPU: NVIDIA RTX PRO 5000 (48 GB), shared; other users' vLLM servers can occupy about 45 GB.
- Python 3.12, torch 2.9.0, transformers 4.57.1, trl 0.24.0, vllm 0.12.0, lm_eval 0.4.9.1.

### 5.9 Reproducing the forgetting evals

```bash
cd /hdd/brijraj/Binayak/selfdistill/replicate_try_3B
source distil_env_3b/bin/activate
export HF_ALLOW_CODE_EVAL=1 WANDB_DISABLED=true WANDB_MODE=offline HF_HUB_OFFLINE=1
./run_forget_rest.sh 2>&1 | tee logs/run_forget_rest.log
```

Do not rerun `run_all_3b.sh` as it is. It would retrain both models.

## 6. Comparison across scales (SDFT only)

Both scales use LR 5e-5, with Tool Use at 2 epochs and Science at 5 epochs.

### New-task accuracy

| Task | 0.5B SDFT | 3B base | 3B SDFT |
|---|---:|---:|---:|
| Tool Use | 39.18% | 32.99% | 58.76% |
| Science | 53.45% | 34.32% | 70.41% |

### Forgetting vs base (percentage points)

| Benchmark | 0.5B Tool | 3B Tool | 0.5B Sci | 3B Sci |
|---|---:|---:|---:|---:|
| HellaSwag | −2.72 | −3.32 | −2.29 | −2.67 |
| HumanEval | −3.66 | +4.88 | −4.88 | −1.83 |
| IFEval (prompt) | −5.36 | −14.42 | −1.11 | −20.89 |
| MMLU | −2.26 | −3.57 | −4.98 | −2.49 |
| TruthfulQA MC2 | +1.39 | −2.89 | +0.86 | −3.47 |
| Winogrande | −0.24 | −1.03 | −0.32 | +0.95 |

Observations:
- Higher new-task accuracy at 3B in both domains.
- IFEval forgetting is much larger at 3B (−14.4 and −20.9) than at 0.5B (−5.4 and −1.1), but the 3B base starts from a far higher IFEval score (47.69% vs 20.33%).
- Tool Use at 3B did not collapse at 2 epochs. The 0.5B Tool Use collapse was seen at 5 and 7 epochs, and the 3B run did not sweep epochs.

## 7. Overall conclusions so far

- **0.5B:** SDFT gives a usable signal (Science 53.45%, Tool Use 39.18%) with moderate forgetting (at most about 5 points). There is no 0.5B SFT baseline, so the SDFT-vs-SFT gap cannot be assessed at this scale.
- **3B:** SDFT and SFT both roughly double new-task accuracy. On Tool Use, SDFT forgets clearly less than SFT, consistent with the paper, though the new-task gap there is within noise. On Science, the forgetting comparison is mixed, so the SDFT forgetting advantage is not established.
- IFEval drops sharply (−14 to −27 points) for every 3B fine-tuned model, SDFT included.
- All results are single-run, single-seed, single-learning-rate.

## 8. Remaining work

- QLoRA on the 3B model (stage 4 of the plan): not started in the reports.
- Check the paper's SFT hyperparameters and run a small SFT learning-rate sweep.
- More seeds and a larger tool-use eval set (currently 97 examples).
- Understand the large IFEval drop across all four 3B fine-tuned models.
- Check whether the 0.5B Tool Use collapse is real overfitting or an output-format/eval-parsing failure.
- 7B run on the KIAC cluster: not working at the time of Phase 3.
- Optional stretch goal: a new domain.
