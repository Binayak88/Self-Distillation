#!/usr/bin/env bash
# 20-update smoke test of every experiment with Qwen2.5-0.5B-Instruct on both tasks (needs a GPU + vLLM).
# Retention experiments need data/retention_prompts.jsonl (see prepare_retention_prompts.py).
#   ./grpo_experiments/smoke_test.sh [--tasks "tool-use science"]
source "$(dirname "${BASH_SOURCE[0]}")/_run_lib.sh"
parse_common "$@"
MODEL="Qwen/Qwen2.5-0.5B-Instruct"
if [ ! -s data/retention_prompts.jsonl ]; then
  echo "data/retention_prompts.jsonl missing: run prepare_retention_prompts.py first" >&2; exit 2
fi
for task in $TASKS; do
  for exp in grpo grpo_ret sdft_ret e2 e3 e4; do
    out="outputs/smoke_${exp}_${task}"
    rm -rf "$out"
    run_logged "logs/smoke_${exp}_${task}.log" python grpo_experiments/rl_main.py --experiment "$exp" --task "$task" \
      --output_dir "$out" --model_name "$MODEL" --init_from "$MODEL" --max_updates 20 --save_every 10 --val_size 20 $EXTRA
    # the run must have produced a finite log and a final checkpoint
    python - "$out" <<'PY'
import json, math, os, sys
out = sys.argv[1]
recs = [json.loads(l) for l in open(os.path.join(out, "train_log.jsonl"))]
assert len(recs) == 20, len(recs)
assert all(math.isfinite(r["loss_grpo"] + r["loss_sdft"] + r["loss_ret"] + r["grad_norm"]) for r in recs)
assert os.path.exists(os.path.join(out, "FINISHED"))
print("smoke ok:", out, "mean reward", sum(r["reward_mean"] for r in recs) / len(recs))
PY
  done
done
