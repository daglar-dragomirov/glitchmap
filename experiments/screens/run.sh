#!/bin/sh
# The fixed orx run command of the GLITCHMAP project: sh experiments/screens/run.sh
# Builds this checkout's overlay (gepa main with the enricher hook and the GEPA team's failure_taxonomy, both pinned
# in /root/glitchmap-xm, plus glitchmap from THIS checkout) and runs the screen named in experiments/screens/node.json.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
INFRA=/root/glitchmap-xm
V=/root/projects/rider-4d/.external/fieldsuite-venv-v2/bin/python
# MIPROv2 needs optuna, which only RIDER's MIPRO venv has (same dspy 3.4.1)
if grep -q '"mode": *"mipro"' "$HERE/node.json"; then
  V=/root/projects/rider-4d/.external/fieldsuite-venv-v2-mipro-v1/bin/python
fi
OV="$REPO/.overlay"
rm -rf "$OV" && mkdir -p "$OV"
cp -r "$INFRA/overlay/gepa" "$OV/"
cp -r "$INFRA/ext/gnfm/src/failure_taxonomy" "$OV/"
cp -r "$REPO/src/glitchmap" "$OV/"
cd "$REPO"
HOME=/root PYTHONPATH="$OV" PYTHONUNBUFFERED=1 PYTHONUTF8=1 exec "$V" "$HERE/ps.py"
