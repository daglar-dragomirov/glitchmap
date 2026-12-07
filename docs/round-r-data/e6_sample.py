"""E6 sample (docs/GLITCHMAP-VENUE-FABLE-20261206.md, E6): (trace, code) pairs for a human check of
"when a code fires on a passing run, is the behaviour it names really in the trace?".

Source: R1's arm A2 (Luna-built AdaMAST taxonomy + Luna judge, score-blind) on the five tasks (docs/round-r-data/r1).
  primary   60 pass-fire pairs: a passing trace and a code the judge gave it in read 1; 12 per task, at most 3 per code
            per task, seeded
  controls  20 fail-fire pairs: a failing trace and a code it got in read 1; 4 per task
The 80 items are shuffled together; labellers do not see whether the run passed. The key (outcome, read 2, arm) is
written apart from the labelling folder.

Runs on the server (the tool tasks' traces and taxonomies live in R1's run directory):
    python3 docs/round-r-data/e6_sample.py <R1 run dir> <out dir> <key path>
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
QA = ("hotpot", "hover", "ifbench")
TOOLS = ("toolhop", "bfcl")
N3 = (
    "/root/.local/share/openresearch/local-runs/156a5909-4fb0-4108-afda-8c3fa65504e0/repo/runs/fatetools/"
    "{ds}/adamast-traces.jsonl"
)
PER_TASK, CONTROLS, MAX_PER_CODE = 12, 4, 3


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main(r1_run: Path, out: Path, key_path: Path) -> None:
    rng = random.Random("glitchmap-e6")
    items = []
    for ds in QA + TOOLS:
        if ds in QA:
            traces = load_jsonl(REPO / f"results/xm-20261130/tax/{ds}/adamast-traces.jsonl")
            tax = json.loads((REPO / f"results/xm-luna-20261202/tax/{ds}/adamast/taxonomy.json").read_text("utf-8"))
        else:
            traces = load_jsonl(Path(N3.format(ds=ds)))
            tax = json.loads((r1_run / f"repo/runs/judgestr/{ds}/adamast-strong/taxonomy.json").read_text("utf-8"))
        by_id = {str(t["problem_id"]): t for t in traces}
        codes = {c["id"]: c for c in tax["codes"]}
        judg = load_jsonl(REPO / f"docs/round-r-data/r1/{ds}/judgments.jsonl")
        pool = {True: [], False: []}
        for j in judg:
            r1, r2 = j["a2"]
            if r1 is None:
                continue
            for code in sorted(set(r1)):
                pool[j["passed"]].append((j["trace_id"], code, r2 is not None and code in r2))
        for passed, n, kind in ((True, PER_TASK, "primary"), (False, CONTROLS, "control")):
            cand = pool[passed][:]
            rng.shuffle(cand)
            per_code: dict[str, int] = {}
            used: set[str] = set()
            for tid, code, both in cand:
                if len([i for i in items if i["task"] == ds and i["kind"] == kind]) >= n:
                    break
                if per_code.get(code, 0) >= MAX_PER_CODE or tid in used or code not in codes:
                    continue
                per_code[code] = per_code.get(code, 0) + 1
                used.add(tid)
                items.append({"task": ds, "kind": kind, "trace_id": tid, "code": code, "passed": passed,
                              "fired_in_read2": both, "trace": by_id[tid]["raw_trajectory"],
                              "task_text": by_id[tid].get("task", ""), "code_def": codes[code]})  # fmt: skip
    rng.shuffle(items)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    key, rows = [], []
    for k, it in enumerate(items, 1):
        iid = f"E6-{k:03d}"
        (out / "traces" / f"{iid}.txt").write_text(it["trace"], encoding="utf-8")
        c = it["code_def"]
        rows.append({"item": iid, "task": it["task"], "code": it["code"], "code_name": c.get("name", ""),
                     "code_description": c.get("description", ""), "when_to_use": c.get("when_to_use", ""),
                     "trace_file": f"traces/{iid}.txt", "trace_chars": len(it["trace"])})  # fmt: skip
        key.append({"item": iid, **{k2: it[k2] for k2 in ("task", "kind", "trace_id", "code", "passed",
                                                         "fired_in_read2")}})  # fmt: skip
    (out / "items.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(rows)} items: {sum(i['kind'] == 'primary' for i in items)} primary, "
          f"{sum(i['kind'] == 'control' for i in items)} controls -> {out}; key -> {key_path}")  # fmt: skip


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
