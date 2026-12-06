"""E3 add-on ($0): the winner's curse in three steps, per task and pooled (row-weighted over the 8 tasks).

  saved     GEPA's own in-sample numbers: the saved PARETO mean of each run's best candidate (mean of the two runs)
            minus the saved seed rows (S1 result.json, drift_seed.saved_mean), i.e. what the optimizer reported
  fresh-in  S1's fresh re-reads of the same programs on the same PARETO rows (S1 net gain)
  out       E3's fresh reads on DEV rows no run selected on (E3 net gain)

    uv run --project . python docs/round-r-data/e3_shrinkage.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ["aime", "bfcl", "bird", "gpqa", "lcb", "livebench", "natplan", "toolhop"]

rows = {"saved": 0.0, "fresh": 0.0, "out": 0.0}
n_in = n_out = 0
print(f"{'task':10s} {'saved best':>11s} {'saved seed':>11s} {'saved gain':>11s} {'fresh in':>9s} {'out (DEV)':>10s}")
for t in TASKS:
    s1 = json.loads((HERE / "s1" / t / "result.json").read_text())
    e3 = json.loads((HERE / "e3" / t / "result.json").read_text())
    sb = sum(s1["saved_best_mean"]) / len(s1["saved_best_mean"])
    ss = s1["drift_seed"]["saved_mean"]
    fi, fo = s1["anatomy"]["net_gain"], e3["anatomy"]["net_gain"]
    print(f"{t:10s} {sb:11.3f} {ss:11.3f} {sb - ss:+11.3f} {fi:+9.3f} {fo:+10.3f}")
    rows["saved"] += (sb - ss) * s1["rows"]
    rows["fresh"] += fi * s1["rows"]
    rows["out"] += fo * e3["rows"]
    n_in += s1["rows"]
    n_out += e3["rows"]
print(f"pooled: saved in-sample gain {rows['saved'] / n_in:+.3f}; fresh in-sample {rows['fresh'] / n_in:+.3f}; "
      f"out of sample {rows['out'] / n_out:+.3f}")
