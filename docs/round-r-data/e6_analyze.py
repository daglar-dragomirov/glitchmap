"""E6 analysis (docs/e6-human-check/README.md, "Analysis"): when a failure code fires on a passing run, is the coded
behaviour really in the trace? Reads one or more filled workbooks and the key; $0.

Planned reading (README, committed with the kit before any label): present >= 70 % on primary rows -> DESCRIBES
BEHAVIOUR (the codes name real behaviour that is not failure); present <= 30 % -> HALLUCINATES (the judge invents it);
otherwise BOTH, read by code. Primary share = present / all primary rows ("unclear" counts as not present);
the share with "unclear" rows dropped is reported beside it. Controls (failing runs) are the comparison.

    uv run --no-project --with openpyxl python docs/round-r-data/e6_analyze.py docs/e6-human-check/labels-*.xlsx
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
N_BOOT = 4000


def load(path: Path) -> dict[str, str]:
    import openpyxl

    ws = openpyxl.load_workbook(path, data_only=True)["Items"]
    head = [c.value for c in ws[1]]
    out = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        row = dict(zip(head, r, strict=False))
        if row.get("item"):
            out[row["item"]] = str(row.get("LABEL") or "").strip().lower()
    return out


def share(labels: list[str], seed: str) -> tuple[float, float, float]:
    xs = [int(x == "present") for x in labels]
    rng = random.Random(seed)
    bs = sorted(sum(xs[rng.randrange(len(xs))] for _ in xs) / len(xs) for _ in range(N_BOOT))
    return sum(xs) / len(xs), bs[int(0.025 * N_BOOT)], bs[int(0.975 * N_BOOT)]


def kappa(a: list[str], b: list[str]) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def fmt(t: tuple[float, float, float]) -> str:
    return f"{100 * t[0]:.1f} % [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"


def main(paths: list[Path]) -> None:
    key = {k["item"]: k for k in json.loads((ROOT / "docs/round-r-data/e6_key.json").read_text(encoding="utf-8"))}
    books = {p.stem.removeprefix("labels-"): load(p) for p in paths}
    for name, lab in books.items():
        missing = [i for i in key if lab.get(i) not in ("present", "absent", "unclear")]
        print(f"== labeller {name}: {len(lab)} rows, {len(missing)} without a valid label")
        for kind in ("primary", "control"):
            ls = [lab[i] for i, k in key.items() if k["kind"] == kind and i in lab]
            dropped = [x for x in ls if x != "unclear"]
            print(f"  {kind:8s} n={len(ls):2d} present {fmt(share(ls, name + kind))}"
                  f"  | unclear dropped (n={len(dropped)}): {fmt(share(dropped, name + kind + 'd'))}"
                  f"  | counts {{p:{ls.count('present')}, a:{ls.count('absent')}, u:{ls.count('unclear')}}}")
        prim = [lab[i] for i, k in key.items() if k["kind"] == "primary"]
        p = share(prim, name + "primary")[0]
        verdict = "DESCRIBES BEHAVIOUR" if p >= 0.70 else "HALLUCINATES" if p <= 0.30 else "BOTH"
        print(f"  verdict (planned reading, primary present share {100 * p:.1f} %): {verdict}")
        for field, title in (("task", "by task"), ("fam", "by code family"), ("stable", "by read-2 agreement")):
            groups: dict[str, list[str]] = defaultdict(list)
            for i, k in key.items():
                if k["kind"] != "primary":
                    continue
                g = {"task": k["task"], "fam": k["code"].split(".")[0],
                     "stable": "fired in read 2" if k["fired_in_read2"] else "not in read 2"}[field]  # fmt: skip
                groups[g].append(lab[i])
            print(f"  primary {title}: " + "; ".join(
                f"{g} {sum(x == 'present' for x in v)}/{len(v)}" for g, v in sorted(groups.items())))  # fmt: skip
    if len(books) >= 2:
        names = list(books)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                ids = [i for i in key if i in books[names[a]] and i in books[names[b]]]
                la, lb = [books[names[a]][i] for i in ids], [books[names[b]][i] for i in ids]
                print(f"== Cohen's kappa {names[a]} vs {names[b]} (n={len(ids)}): {kappa(la, lb):.3f};"
                      f" raw agreement {sum(x == y for x, y in zip(la, lb, strict=True)) / len(ids):.3f}")


if __name__ == "__main__":
    main([Path(x) for x in sys.argv[1:]])
