#!/usr/bin/env bash
# E4: adaptive routing (SDFT weight depends on the group success rate) + retention.
# --lams is the list of lambda_max values (lambda_min stays at the default 0.1 unless given via --extra).
#   ./grpo_experiments/run_e4.sh --lams "1.0" --betas "0.05" [--routings "zero_adv soft"] [--tasks ...] [--extra ...]
source "$(dirname "${BASH_SOURCE[0]}")/_run_lib.sh"
LAMS=""; BETAS=""; ROUTINGS="zero_adv"
parse_common "$@"
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do
  case "$1" in
    --lams) LAMS="$2"; shift 2;;
    --betas) BETAS="$2"; shift 2;;
    --routings) ROUTINGS="$2"; shift 2;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
need_list --lams "$LAMS"; need_list --betas "$BETAS"
for task in $TASKS; do
  for routing in $ROUTINGS; do
    for lam in $LAMS; do
      for beta in $BETAS; do
        run_one e4 "$task" "${routing}_lmax${lam}_beta${beta}" --routing "$routing" --lam_max "$lam" --beta_ret "$beta"
      done
    done
  done
done
