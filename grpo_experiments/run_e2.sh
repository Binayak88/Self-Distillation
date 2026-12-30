#!/usr/bin/env bash
# E2: GRPO + constant SDFT term (w_sdft = lambda). Loops over both tasks and the given lambda list.
#   ./grpo_experiments/run_e2.sh --lams "0.25 0.5" [--tasks "tool-use science"] [--extra "--lr 2e-6"] [--no_eval]
source "$(dirname "${BASH_SOURCE[0]}")/_run_lib.sh"
LAMS=""
parse_common "$@"
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do
  case "$1" in --lams) LAMS="$2"; shift 2;; *) echo "unknown argument: $1" >&2; exit 2;; esac
done
need_list --lams "$LAMS"
for task in $TASKS; do
  for lam in $LAMS; do
    run_one e2 "$task" "lam${lam}" --lam "$lam"
  done
done
