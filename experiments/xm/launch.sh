#!/bin/sh
# launch.sh BRANCH UNIT_SUFFIX xm.py-args...
# Runs xm.py from a checkout of BRANCH (br/<branch>, built by branch.sh) as transient unit glitchmap-xm-<suffix>.
# A variant passes XM_ROOT (its data tree), XM_PROXY (its proxy) and XM_STRONG (its diagnostic model) in the
# environment; they are forwarded to the unit. Without them the original run's paths are used.
set -eu
B=$1; S=$2; shift 2
XM=/root/glitchmap-xm
D=$XM/br/$(echo "$B" | tr '/' '_')
V=/root/projects/rider-4d/.external/fieldsuite-venv-v2/bin/python
[ -f "${XM_ROOT:-$XM}/STOP" ] && { echo "STOP present"; exit 1; }
[ -d $D/overlay ] || { echo "no checkout $D; run branch.sh $B"; exit 1; }
VAR=""
for k in XM_ROOT XM_PROXY XM_STRONG; do
  eval "v=\${$k:-}"
  [ -n "$v" ] && VAR="$VAR --setenv=$k=$v"
done
LOGS="${XM_ROOT:-$XM}/logs"
mkdir -p "$LOGS"
# shellcheck disable=SC2086
systemd-run --unit "glitchmap-xm-$S" --setenv=HOME=/root --setenv=PYTHONPATH=$D/overlay --setenv=PYTHONUNBUFFERED=1 \
  --setenv=PYTHONUTF8=1 $VAR --working-directory=$XM -p MemoryMax=6G \
  -p StandardOutput=append:$LOGS/$S.log -p StandardError=append:$LOGS/$S.log \
  $V $D/experiments/xm/xm.py "$@"
