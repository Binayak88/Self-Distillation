# 3B SDFT Replication: Results Report

> Transcribed from screenshots of `REPORT_3B_results.md` (folder `replicate_try_3B`, 157 lines, in the `selfdistill` workspace on the research machine), found in `reports snap/`. Content is copied as shown in the snaps. Nothing was added except this note.

Written: 2026-12-21. Updated: 2026-12-28 (SFT baseline and base-model evals added, see section 7).
Local file only. Not committed to Git and not uploaded anywhere.

Project folder: `/hdd/brijraj/Binayak/selfdistill/replicate_try_3B`
Base model: `Qwen/Qwen2.5-3B-Instruct`
Method: On-Policy Self-Distillation Fine-Tuning (SDFT), TRL-based (paper: arxiv 2601.19897).
Note: the original repo has no SFT mode (`README.md` describes SDFT only). An SFT baseline was added in `sft_main.py` and has now been run (section 7).

## 1. Training (SDFT)

| Task | Epochs | Steps | Final checkpoint | Wall time | Status |
|---|---|---|---|---|---|
| tool-use | 2 | 4046 / 4046 | `outputs/qwen3b_tooluse/checkpoint-4046` | about 9.5 h | complete |
| science | 5 | 6685 / 6685 | `outputs/qwen3b_science/checkpoint-6685` | about 18.3 h | complete |

Settings (from `run_all_3b.sh`): learning rate 5e-5, `--num_prompts_per_batch 2`.
Final loss was 0.032 (tool-use) and 0.023 (science). Final KL approx was 0.025 and 0.027.
Each checkpoint is about 18 GB because it includes optimizer state.

## 2. Domain evaluation (new-task accuracy), SDFT models only

| Task | Correct / total | Accuracy | Source |
|---|---|---|---|
| tool-use | 57 / 97 | 58.76% | `outputs/qwen3b_tooluse/eval_results/eval_results.json` |
| science | 357 / 507 | 70.41% | `outputs/qwen3b_science/eval_results/eval_results.json` |

Missing: the same evals on the base model, and on any SFT model. Without them these two numbers have no reference point.

## 3. Forgetting evaluation (lm-evaluation-harness 0.4.9.1)

Tasks: hellaswag (acc_norm), humaneval (pass@1), ifeval (prompt-level strict), mmlu (acc), truthfulqa_mc2 (acc), winogrande (acc).

| Benchmark | Baseline | Tool-use | Science | Tool delta | Sci delta |
|---|---|---|---|---|---|
| hellaswag | 74.86% | 71.54% | 72.19% | -3.32 | -2.67 |
| humaneval | 47.56% | 52.44% | 45.73% | +4.88 | -1.83 |
| ifeval_prompt | 47.69% | 33.27% | 26.80% | -14.42 | -20.89 |
| mmlu | 65.58% | 62.01% | 63.09% | -3.57 | -2.49 |
| truthfulqa_mc2 | 58.79% | 55.91% | 55.32% | -2.89 | -3.47 |
| winogrande | 69.46% | 68.43% | 70.40% | -1.03 | +0.95 |

Deltas are in percentage points. Negative means forgetting.

Result files:
- baseline: `eval_outputs/forgetting_baseline/Qwen__Qwen2.5-3B-Instruct/results_2026-12-17T00-05-28.505186.json`
- tool-use: `eval_outputs/forgetting_tooluse/.__outputs__qwen3b_tooluse__checkpoint-4046/results_2026-12-20T13-35-38.103723.json`
- science: `eval_outputs/forgetting_science/.__outputs__qwen3b_science__checkpoint-6685/results_2026-12-20T17-41-09.270282.json`

Comparison table log: `logs/comparison_rerun.log`.

### Observations
- ifeval shows the largest drop (-14.4 and -20.9 points). The other benchmarks move by about 1 to 4 points.
- Standard errors are roughly 1 to 4 points depending on the benchmark. Small differences (winogrande, humaneval for science) are within noise.
- This table cannot test the paper's claim that SDFT forgets less than SFT, because no SFT numbers exist yet.

## 4. What went wrong in the first run, and the fixes

First pipeline run (logs dated 2026-11-10 to 11-11):
- Training and domain evals completed.
- All three forgetting `lm_eval` runs crashed at startup with `ModuleNotFoundError: No module named 'langdetect'` (needed by the ifeval task). `eval_outputs/` stayed empty.
- `run_all_3b.sh` did not stop on the failures, because piping through `tee` hides the exit code from `set -e`. `compare_forgetting.py` then printed an empty table.

Fixes applied (December):
- Installed `langdetect` and `immutabledict` in `distil_env_3b`. `nltk` and `punkt_tab` were already present.
- Re-ran the baseline, tool-use and science forgetting evals with `run_forget_rest.sh` (sequential, checks exit codes, skips the comparison if an eval fails).
- Moved a stale `--limit 5` test result to `eval_outputs/_limit5_test/`, so `compare_forgetting.py` (which takes the first results file it finds) reads the full-run files.

Run times (forgetting evals): baseline about 3 h; tool-use 10:53 to 13:35 and science 13:35 to 17:41 on 2026-12-20, about 6.8 h together.

## 5. How to reproduce the forgetting evals

```bash
cd /hdd/brijraj/Binayak/selfdistill/replicate_try_3B
source distil_env_3b/bin/activate
export HF_ALLOW_CODE_EVAL=1 WANDB_DISABLED=true WANDB_MODE=offline HF_HUB_OFFLINE=1
./run_forget_rest.sh 2>&1 | tee logs/run_forget_rest.log
```

Logs are in `logs/`: `run_forget_rest.log`, `forget_tooluse_rerun.log`, `forget_science_rerun.log`, `comparison_rerun.log`, `forget_baseline_rerun.log`.
Do not rerun `run_all_3b.sh` as it is. It would retrain both models.

## 6. Open items

Done since the first version of this report: the SFT baseline, the base-model domain evals, and the combined comparison (`compare_all.py`). See section 7.

Remaining ideas, none started:
1. Check the paper's SFT hyperparameters. The SFT learning rate (5e-5) was copied from SDFT, not taken from the paper. A small learning-rate sweep for SFT would test whether the SFT numbers are fair.
2. More seeds, and a larger tool-use eval set (the current one has only 97 examples).
3. Understand the large ifeval drop (-14 to -27 points) that appears for all four fine-tuned models.

## 7. SFT baseline and three-way comparison (added 2026-12-28)

### Setup
- Script: `sft_main.py` (TRL `SFTTrainer`, prompt/completion format, loss on the demonstration tokens only). `main.py` and the SDFT code are unchanged.
- Targets: tool-use `golden_response` (joined with newlines), science `output_text`. These are the same demonstrations the SDFT teacher sees.
- Matched to SDFT: model `Qwen2.5-3B-Instruct`, learning rate 5e-5, 2 epochs (tool-use) and 5 epochs (science), batch 1 with gradient accumulation 2, cosine schedule, warmup 0.1, seed 42, bf16. The learning rate was copied from SDFT and not checked against the paper.
- Differences: `max_length` 2048, gradient checkpointing on, checkpoints every 200 steps (SDFT: 50).
- Pipeline: `run_sft_all.sh` (train, domain eval, forgetting eval, base-model domain evals, comparison). Comparison script: `compare_all.py` (newest results file per folder, handles hidden folders).
- Checkpoints: `outputs/qwen3b_sft_tooluse/final` and `outputs/qwen3b_sft_science/final` (about 58 GB per folder including optimizer states).
- Timings: tool-use SFT training about 1 h; science SFT training about 1 h 55 min. Science forgetting eval about 4 h 20 min. Whole second pipeline run about 6 h 20 min (2026-12-26 20:58 to 2026-12-27 03:21).

### New-task accuracy

| Task | Base | SDFT | SFT |
|---|---|---|---|
| tool-use (97 examples) | 32.99% (32) | 58.76% (57) | 64.95% (63) |
| science (507 examples) | 34.32% (174) | 70.41% (357) | 64.89% (329) |

(Numbers in brackets are correct counts.)

### Forgetting benchmarks (absolute score)

| Benchmark | Base | SDFT-tool | SFT-tool | SDFT-sci | SFT-sci |
|---|---|---|---|---|---|
| hellaswag | 74.86% | 71.54% | 67.56% | 72.19% | 71.90% |
| humaneval | 47.56% | 52.44% | 31.10% | 45.73% | 52.44% |
| ifeval_prompt | 47.69% | 33.27% | 20.33% | 26.80% | 31.42% |
| mmlu | 65.58% | 62.01% | 60.37% | 63.09% | 62.93% |
| truthfulqa_mc2 | 58.79% | 55.91% | 50.60% | 55.32% | 54.36% |
| winogrande | 69.46% | 68.43% | 67.25% | 70.40% | 63.61% |

### Change vs base (percentage points; negative = forgetting)

| Benchmark | SDFT-tool | SFT-tool | SDFT-sci | SFT-sci |
|---|---|---|---|---|
| hellaswag | -3.32 | -7.30 | -2.67 | -2.96 |
| humaneval | +4.88 | -16.46 | -1.83 | +4.88 |
| ifeval_prompt | -14.42 | -27.36 | -20.89 | -16.27 |
| mmlu | -3.57 | -5.21 | -2.49 | -2.65 |
| truthfulqa_mc2 | -2.89 | -8.19 | -3.47 | -4.43 |
| winogrande | -1.03 | -2.21 | +0.95 | -5.84 |

Full table: `logs/comparison_all.log`. Result files: `outputs/qwen3b_sft_*/eval_results/`, `eval_outputs/base_*/`, `eval_outputs/forgetting_sft_*/`.

### Reading of the results
- Both methods raise accuracy on the new task roughly 2x over the base model.
- Tool-use: SFT scored 6 points higher on the new task but forgot more on all six benchmarks, most clearly humaneval (-16.5 vs +4.9) and ifeval (-27.4 vs -14.4). This agrees with the paper's claim.
- Science: SDFT scored 5.5 points higher on the new task. Forgetting is mixed. SFT was better on humaneval and ifeval, about equal on hellaswag and mmlu, and worse on winogrande (-5.8 vs +1.0) and truthfulqa. Science alone does not show SDFT forgetting less.
- ifeval drops sharply for all four fine-tuned models (-14 to -27 points), including SDFT.

### Caveats
- The tool-use eval has 97 examples (standard error about 5 points), so the 6-point gap between SDFT and SFT there is within noise. The science eval has 507 examples (about 2 points), so its 5.5-point gap is suggestive, not conclusive.
- One run per method, one seed, one learning rate. The SFT learning rate was not tuned and not checked against the paper.
- Several forgetting differences (for example winogrande, mmlu) are within the benchmark standard errors of 1 to 4 points.
- The first SDFT-vs-base forgetting numbers (section 3) are unchanged and still valid.

### Operational notes
- The first run of the SFT pipeline was interrupted by a machine reboot on 2026-12-24 at about 15:05 (kernel update), after a long wait for the GPU. The pipeline was restarted on 2026-12-26.
- The shared GPU was occupied by another project's vLLM server from about 2026-12-21 16:44 to 2026-12-25 04:23. That slowed the SFT tool-use forgetting eval (8.8 h instead of about 3 h) and delayed the science training.
- A bug in the pipeline's "already done" check (shell glob skipped hidden folders such as `.__outputs__...`) caused one forgetting eval to restart. It was stopped after about a minute and fixed with `find`. No results were affected.

## 8. Environment notes

- GPU: NVIDIA RTX PRO 5000 (48 GB), shared. Other users run vLLM servers that can occupy about 45 GB. Check `nvidia-smi` before starting a job.
- Python 3.12, torch 2.9.0, transformers 4.57.1, trl 0.24.0, vllm 0.12.0, lm_eval 0.4.9.1.
- Nothing from this work was uploaded or pushed to Git or any website.
