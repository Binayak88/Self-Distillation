# Step 0: notes from reading the repo

Files read: `main.py`, `distil_trainer.py`, `distil_config.py`, `eval_tooluse.py`, `eval_science.py`, `compare_forgetting.py`, `data/*`.

## How SDFT works in this repo
- **Loss** (`DistilTrainer._compute_loss`): the student and the EMA teacher both score the *same* student rollout. Per token the loss is a full-vocabulary KL, summed over the vocabulary. With `alpha = 0` it is `F.kl_div(student_logp, teacher_logp, log_target=True)`, which is `KL(teacher || student)`. The repo calls this "forward KL". `alpha = 1` gives `KL(student || teacher)`. Values in between give a generalised JSD. Logits are divided by the sampling temperature (1.0).
- **Masking:** `num_loss_tokens_to_skip = 3` (set in `main.py`) removes the first 3 completion tokens from the loss. The loss is the mean over unmasked tokens per sequence, then the mean over sequences.
- **Importance sampling:** with `vllm_importance_sampling_correction=True`, each token's KL is multiplied by the *sequence mean* of `min(exp(logp_trainer - logp_vllm), 2.0)`.
- **Teacher prompt:** `main.py` builds it with a template. It is the original user prompt, then "This is an example for a response to the question:", then the demonstration, then "Now answer with a response of your own, including the thinking process." Tool-use demonstration: `golden_response` joined with newlines. Science demonstration: `output_text`. Science keeps its system message.
- **EMA teacher:** the teacher is a second copy of the model. After every optimizer step (`ref_model_sync_steps = 1`): `teacher = alpha * student + (1 - alpha) * teacher`, with `alpha = ref_model_mixup_alpha` (0.01 in `main.py`). The update is done in bf16, parameter by parameter.
- **Generation:** vLLM in colocate mode with sleep mode. Before each generation the engine is woken up and the student weights are pushed with `llm_model.load_weights([(name, param)])` through `llm.llm_engine.model_executor.driver_worker.model_runner.model`. Afterwards `llm.sleep(level=1)`. Prompts are truncated to 1024 tokens and completions to 1024 tokens, one rollout per prompt, `logprobs=0` for the importance ratio.
- **Weights are pure bf16** (model loaded as bf16 and trained with plain AdamW), lr 5e-5 in the experiments.

## Data fields
- Tool-use train (4046): `prompt, name, description, nl_documentation, instruction, golden_answer (list of {Action, Action_Input}), golden_response (list of str)`. Eval (97): the same without `golden_response`.
- Science train (2674): `messages` (system + user), `output_text`. **There is no `answer` field in train.** Eval (507): `prompt` (messages), `answer` (letter).

## How evaluation extracts answers
- **Tool-use** (`eval_tooluse.evaluate_correctness`): `re.findall('Action:\s*(\w+)')` compared with `Counter` against the gold actions (order-insensitive), and a dict merge of all JSON objects after `Action Input:` compared with the merged gold inputs (key order is irrelevant for dict equality). It is not a single regex matcher.
- **Science** (`eval_science.extract_xml_answer`): the text inside the last `<answer>...</answer>`, otherwise the last capital letter A-D anywhere in the response (even inside a word). Exact string match with the gold letter.

## Conflicts with the spec and my decisions
1. **No validation split exists** (only `train_data` and `eval_data`). Decision: hold out 200 prompts per task from `train_data` as validation (seeded, saved to the run folder, excluded from RL training). `eval_data` stays the test split, so numbers remain comparable with E1. Caveat: the E1 SDFT checkpoint was trained on those 200 prompts, so validation is optimistic for `--init_from` SDFT runs. It is still usable for ranking checkpoints of the same run.
2. **Science train has no gold letter.** Decision: derive it from `output_text` with the evaluator's `extract_xml_answer` (all 2674 demonstrations parse, 100%).
3. **`eval_*.py` import `vllm` at module level**, so they cannot be imported on a machine without vLLM. Decision: `rl_rewards.py` imports them and, only if `vllm` is missing, registers a stub module first. No existing file is modified.
4. **`main.py` cannot be imported** (it pulls in `trl`), so the teacher-prompt template is copied into `rl_data.py` verbatim.
5. **`run_forget_rest.sh` is not in this checkout**, so the exact lm_eval arguments are unknown. Decision: use the tasks and metrics from `compare_forgetting.py` and the 3B report (lm_eval 0.4.9.1, `hf` backend, bf16) with the batch size and few-shot settings as flags. **Must be diffed against the script on the research machine.**
6. **Pure bf16 AdamW cannot train at lr 2e-6.** A bf16 weight has about 3 significant digits, so updates of relative size ~1e-4 are rounded away. Decision: custom AdamW with stochastic rounding of the bf16 write-back (`rl_optim.py`). This changes how the optimizer stores weights, not the method.
7. **Four model roles on 48 GB.** See `README.md` for the estimate. vLLM sleep mode frees its weights and cache during the training phase.
8. **Grad accumulation:** N = 2 task prompts x G = 4 gives 8 task rollouts per generation step. `--accum_steps 2` (default) gives 16 task rollouts per optimizer update, plus 4 retention rollouts.
