#!/usr/bin/env bash
# Shared helpers for run_e2.sh / run_e3.sh / run_e4.sh. Source it; do not execute it.
# Lessons from the earlier pipeline: a pipe into tee hid failures (so: pipefail + explicit PIPESTATUS check) and a
# shell glob skipped hidden folders (so: finished runs are detected with `find`).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export HF_ALLOW_CODE_EVAL=1 WANDB_DISABLED=true WANDB_MODE=offline HF_HUB_OFFLINE=1
mkdir -p logs outputs

TASKS="tool-use science"
EXTRA=""        # extra arguments passed through to rl_main.py
NO_EVAL=0

is_finished() {  # $1 = run dir
  [ -n "$(find "$1" -maxdepth 1 -name FINISHED -print -quit 2>/dev/null)" ]
}

run_logged() {  # $1 = logfile, rest = command; aborts the whole script if the command fails
  local log="$1"; shift
  "$@" 2>&1 | tee -a "$log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "FAILED (exit $rc): $*" >&2; exit "$rc"; fi
}

run_one() {  # $1 = experiment, $2 = task, $3 = tag, rest = extra rl_main.py args
  local exp="$1" task="$2" tag="$3"; shift 3
  local out="outputs/rl_${exp}_${task}_${tag}"
  local log="logs/rl_${exp}_${task}_${tag}.log"
  if is_finished "$out"; then echo "skip (finished): $out"; return 0; fi
  local resume=""
  if [ -d "$out/latest" ]; then resume="--resume"; fi
  # shellcheck disable=SC2086
  run_logged "$log" python grpo_experiments/rl_main.py --experiment "$exp" --task "$task" --output_dir "$out" $resume "$@" $EXTRA
  if [ "$NO_EVAL" -eq 0 ]; then
    run_logged "$log" python grpo_experiments/eval_domain.py --task "$task" --run_dir "$out" --select_best_on_val --final
  fi
}

parse_common() {  # consumes --tasks / --extra / --no_eval, leaves the rest in REST
  REST=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --tasks) TASKS="$2"; shift 2;;
      --extra) EXTRA="$2"; shift 2;;
      --no_eval) NO_EVAL=1; shift;;
      *) REST+=("$1"); shift;;
    esac
  done
}

need_list() {  # $1 = flag name, $2 = value; sweeps are never launched implicitly
  if [ -z "$2" ]; then echo "missing $1 (give an explicit list, e.g. $1 \"0.25 0.5\")" >&2; exit 2; fi
}
