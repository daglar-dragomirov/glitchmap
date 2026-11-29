#!/bin/sh
# launch.sh BRANCH UNIT_SUFFIX xm.py-args...
# Runs xm.py from a checkout of BRANCH (br/<branch>, built by branch.sh) as transient unit glitchmap-xm-<suffix>.
set -eu
B=$1; S=$2; shift 2
XM=/root/glitchmap-xm
D=$XM/br/$(echo "$B" | tr '/' '_')
V=/root/projects/rider-4d/.external/fieldsuite-venv-v2/bin/python
[ -f $XM/STOP ] && { echo "STOP present"; exit 1; }
[ -d $D/overlay ] || { echo "no checkout $D; run branch.sh $B"; exit 1; }
systemd-run --unit "glitchmap-xm-$S" --setenv=HOME=/root --setenv=PYTHONPATH=$D/overlay --setenv=PYTHONUNBUFFERED=1 \
  --setenv=PYTHONUTF8=1 --working-directory=$XM -p MemoryMax=6G \
  -p StandardOutput=append:$XM/logs/$S.log -p StandardError=append:$XM/logs/$S.log \
  $V $D/experiments/xm/xm.py "$@"
