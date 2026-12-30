#!/usr/bin/env bash
# E3: E2 + retention KL to the frozen base model. Loops over both tasks, the lambda list and the beta_ret list.
#   ./grpo_experiments/run_e3.sh --lams "0.5" --betas "0.02 0.05" [--tasks ...] [--extra ...] [--no_eval]
source "$(dirname "${BASH_SOURCE[0]}")/_run_lib.sh"
LAMS=""; BETAS=""
parse_common "$@"
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do
  case "$1" in --lams) LAMS="$2"; shift 2;; --betas) BETAS="$2"; shift 2;; *) echo "unknown argument: $1" >&2; exit 2;; esac
done
need_list --lams "$LAMS"; need_list --betas "$BETAS"
for task in $TASKS; do
  for lam in $LAMS; do
    for beta in $BETAS; do
      run_one e3 "$task" "lam${lam}_beta${beta}" --lam "$lam" --beta_ret "$beta"
    done
  done
done
