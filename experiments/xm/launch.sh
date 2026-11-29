#!/bin/sh
# launch.sh UNIT_SUFFIX xm.py-args...   -> a transient systemd unit glitchmap-xm-<suffix>, log in logs/<suffix>.log
set -eu
S=$1; shift
XM=/root/glitchmap-xm
V=/root/projects/rider-4d/.external/fieldsuite-venv-v2/bin/python
[ -f $XM/STOP ] && { echo "STOP present"; exit 1; }
systemd-run --unit "glitchmap-xm-$S" --setenv=HOME=/root --setenv=PYTHONPATH=$XM/overlay --setenv=PYTHONUNBUFFERED=1 \
  --setenv=PYTHONUTF8=1 --working-directory=$XM -p MemoryMax=6G \
  -p StandardOutput=append:$XM/logs/$S.log -p StandardError=append:$XM/logs/$S.log \
  $V $XM/glitchmap/experiments/xm/xm.py "$@"
