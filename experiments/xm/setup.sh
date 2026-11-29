#!/bin/sh
# One-time setup of /root/glitchmap-xm (writes nothing outside it; RIDER files are only read).
set -eu
XM=/root/glitchmap-xm
mkdir -p $XM/ext $XM/overlay $XM/logs
cd $XM
[ -d glitchmap ] || gh repo clone daglar-dragomirov/glitchmap glitchmap -- -q
git -C glitchmap pull -q
# gepa main with the official reflective_dataset_enricher hook (commit 3d081d54, 2026-08-26; not on PyPI)
[ -d ext/gepa ] || git clone -q https://github.com/gepa-ai/gepa.git ext/gepa
git -C ext/gepa checkout -q 3d081d54
# the GEPA team's companion code (judge + enricher), pinned
[ -d ext/gnfm ] || git clone -q https://github.com/AndreiBerkeley/gepa-named-failure-modes.git ext/gnfm
git -C ext/gnfm checkout -q cece368
rm -rf overlay/*
uv pip install -q --python /root/projects/rider-4d/.external/fieldsuite-venv-v2/bin/python --target overlay --no-deps ./ext/gepa
cp -r ext/gnfm/src/failure_taxonomy overlay/
cp -r glitchmap/src/glitchmap overlay/
# official AdaMAST, its own venv
[ -d adamast-venv ] || uv venv -q --python 3.13 adamast-venv
uv pip install -q --python adamast-venv/bin/python adamast
adamast-venv/bin/python -c "import importlib.metadata as m; print('adamast', m.version('adamast'))"
PYTHONPATH=overlay /root/projects/rider-4d/.external/fieldsuite-venv-v2/bin/python -c "
import gepa, dspy, inspect, failure_taxonomy, glitchmap
from gepa import optimize
print('gepa', gepa.__file__, 'enricher' in str(inspect.signature(optimize)))
print('dspy', dspy.__version__, 'glitchmap', glitchmap.__version__)"
