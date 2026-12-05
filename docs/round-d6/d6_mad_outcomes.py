"""D6, step 1: recover task outcomes for MAD traces with a deterministic checker (docs/SCREENS.md D6).

Inputs (downloaded, not committed): MAD_full_dataset.json (mcemri/MAST-Data), cais/mmlu all/{test,validation,dev}
parquet, qintongli/GSM-Plus {test,testmini} parquet. Output: mad_outcomes.jsonl beside this file, one row per
recovered trace: cfg, trace_id, passed, codes (MAST modes annotated 1), how; plus a count of exclusions by reason.

    uv run --no-project --with pandas --with pyarrow python docs/round-d6/d6_mad_outcomes.py MAD.json EXT_DIR
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BOXED = re.compile(r"\\+boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower().replace("\\n", " ").replace("\\'", "'"))


def last_boxed(s: str) -> str | None:
    m = BOXED.findall(s)
    return m[-1].strip() if m else None


def to_num(s: str | None) -> float | None:
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}|\\[a-z]+|\$", " ", s)
    m = NUM.findall(s)
    if len(m) != 1:
        return None
    try:
        return float(m[0].replace(",", ""))
    except ValueError:
        return None


def codes_of(x: dict) -> list[str]:
    return sorted(k for k, v in x["mast_annotation"].items() if v == 1)


def main(mad: Path, ext: Path) -> None:
    d = json.loads(mad.read_text(encoding="utf-8"))
    mm = pd.concat([pd.read_parquet(ext / f"mmlu_{s}.parquet") for s in ("test", "val", "dev")])
    mmlu = {}
    for q, ch, a in zip(mm["question"], mm["choices"], mm["answer"], strict=True):
        mmlu.setdefault(norm(q), []).append(([norm(c) for c in ch], "ABCD"[a]))
    gp = pd.concat([pd.read_parquet(ext / f"gsmplus_{s}.parquet") for s in ("test", "testmini")])
    gsm = {}
    for q, a in zip(gp["question"], gp["answer"], strict=True):
        gsm.setdefault(norm(q), set()).add(str(a))
    rows, excl = [], collections.Counter()
    for x in d:
        if x["mas_name"] != "AG2" or x["benchmark_name"] not in ("MMLU", "GSM"):
            continue
        cfg = f"AG2/{x['benchmark_name']}/{x['llm_name']}"
        s = x["trace"]["trajectory"]
        s = s if isinstance(s, str) else json.dumps(s)
        box = last_boxed(s)
        if x["benchmark_name"] == "MMLU":
            m = re.search(r"\['(.*?) Options: (\(A\).*?)'\]", s) or re.search(r'\["(.*?) Options: (\(A\).*?)"\]', s)
            if not m:
                excl[cfg + ": no question"] += 1
                continue
            opts = [norm(o) for o in re.split(r"\([A-D]\)", m.group(2))[1:]]
            cands = [k for c, k in mmlu.get(norm(m.group(1)), []) if c == opts] or [
                k for _, k in mmlu.get(norm(m.group(1)), [])]  # fmt: skip
            if len(set(cands)) != 1:
                excl[cfg + (": no key" if not cands else ": ambiguous key")] += 1
                continue
            got = re.sub(r"[^A-D]", "", (box or "").upper())[:1] or None
            if got is None:
                excl[cfg + ": no boxed answer"] += 1
                continue
            rows.append({"cfg": cfg, "trace_id": x["trace_id"], "passed": got == cands[0], "codes": codes_of(x),
                         "how": "mmlu key"})  # fmt: skip
            continue
        own = re.search(r"^\s*correct:\s*(True|False)", s, re.M)
        if own:
            rows.append({"cfg": cfg, "trace_id": x["trace_id"], "passed": own.group(1) == "True", "codes": codes_of(x),
                         "how": "own correct field"})  # fmt: skip
            continue
        m = re.search(r"'Problem:', ['\"](.*?)['\"]\]", s, re.S)
        if not m:
            excl[cfg + ": no question"] += 1
            continue
        keys = gsm.get(norm(m.group(1)))
        if not keys:
            excl[cfg + ": no key"] += 1
            continue
        nums = {to_num(k) for k in keys}
        if None in nums or len(nums) != 1:
            excl[cfg + ": non-numeric or ambiguous key (critical-thinking items)"] += 1
            continue
        got = to_num(box)
        if got is None:
            excl[cfg + ": no parsable boxed number"] += 1
            continue
        rows.append({"cfg": cfg, "trace_id": x["trace_id"], "passed": abs(got - nums.pop()) < 1e-6,
                     "codes": codes_of(x), "how": "gsm-plus key"})  # fmt: skip
    out = HERE / "mad_outcomes.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    c = collections.Counter((r["cfg"], r["passed"]) for r in rows)
    for cfg in sorted({r["cfg"] for r in rows}):
        print(f"{cfg:24s} pass {c[(cfg, True)]:4d}  fail {c[(cfg, False)]:4d}")
    for k, v in sorted(excl.items()):
        print(f"  excluded  {k}: {v}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
