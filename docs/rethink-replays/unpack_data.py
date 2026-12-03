"""Unpack the three archives in data/ (needed once; the replays read the unpacked JSON files).

  data/ps-screens-20261202.tar.gz        PS0-PS5: node.json, mutations.json, scores.json, result.json, summary.json;
                                         RIDER-4D S0 scripts and outputs (s0/)                       -> data/ps/
  data/whole-runs-20261130-1202.tar.gz   GLM stand and Luna stand: result.json, proposals.jsonl, gepa/run_log.json and
                                         a JSON view of gepa/gepa_state.bin (no program texts)       -> data/glm/, data/luna/
  data/replica-ifbench-20261202.tar.gz   exact replication of the GEPA team's pipeline: run logs, summaries, test
                                         evaluations, judge cache, JSON views of the states, taxonomy -> data/replica/

All were read from the research server on 2026-12-03 (read-only); nothing here is produced by a model call.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
for name, sub in (("ps-screens-20261202.tar.gz", "ps"), ("whole-runs-20261130-1202.tar.gz", ""), ("replica-ifbench-20261202.tar.gz", "")):
    with tarfile.open(DATA / name, "r:gz") as tar:
        for m in tar.getmembers():
            if not m.isfile() or m.name.startswith(("/", "..")) or ".." in m.name:
                continue
            p = DATA / sub / m.name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(tar.extractfile(m).read())
    print("unpacked", name)
