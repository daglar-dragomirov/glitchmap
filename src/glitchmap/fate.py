"""fate - what will happen to a failure, measured from the item's history rather than named from its trace.

A failure taxonomy names what went wrong in one trace. An optimizer's user also needs to know whether a failure is
likely to move at all, and by what lever. The item's history across runs and candidates (a `TaskMap`) answers much of
this. Evidence (docs/SCREENS.md, round N; docs/GLITCHMAP-NEXT-FABLE-20261205.md):

  N1  HotpotQA / HoVer / IFBench: epsilon^2 of "the optimizer's best program solves this failure" on the history tier
      0.72 / 0.33 / 0.32, on AdaMAST's first code 0.02 / 0.05 / 0.02.
  N3  ToolHop / BFCL multi-turn: AUC of the history rate 0.84 [0.73, 0.93], of AdaMAST's codes 0.49 (46 items; without
      the dead tier 0.66 [0.45, 0.84]).
  What the rate measures is item DIFFICULTY: it predicts a plain re-read of the unoptimized program about as well as
  the optimized program (AUC 0.85-0.88). What is specific to the optimizer is the level: it solves +18 to +58 pp more
  of the non-dead failures than a re-read does, and +1 to +4 pp of the dead ones.
  A re-read of the same program reverses 17-30 % of single-read failure labels (N2, and the six-run panels).

Two layers:

  tier      'dead' (solved <= 5 % of observations), 'hard' (<= 50 %), 'easy' (above), 'unknown' (too few
            observations). The rate itself is the forecast (`forecast`): rank-valid, not a calibrated probability,
            and not portable across tasks. Without earlier runs, `cold_start_tiers` builds tiers from a few re-reads.
  FATE      the lever a failure routes to:
              dead_unconfirmed   dead in ONE configuration only: confirm under a second model or serving set-up
                                 before treating it as a defect or a structural gap (ToolHop: 5 of 12 dead rows
                                 passed after a change of provider)
              defect             dead, and confirmed by an audit label or dead in a second configuration too
              structural         dead here, alive in a second configuration: change structure, tools or retrieval
              flaky              the same program flips between reads more than `flaky_min` of the time
              program_dependent  stable within a program, differs between programs: the prompt optimizer's ground
              regression         (from `regressions`) passed stably by the parent, failed stably by the child

`drift` compares fresh re-reads of a program with its saved outcomes before any cross-provider comparison.

Pure Python + the standard library.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

from .taskmap import ItemId, TaskMap

TIERS = ("dead", "hard", "easy", "unknown")
FATES = ("defect", "structural", "dead_unconfirmed", "flaky", "program_dependent", "regression", "unknown")

LEVERS = {
    "defect": "fix or drop the item; report the ceiling without it",
    "structural": "change the program's structure, tools or retrieval - a prompt edit will not reach it",
    "dead_unconfirmed": "re-read under a second model or serving set-up before calling it a defect or a gap",
    "flaky": "read more than once before accepting a candidate or counting a fix (a seed majority vote gains < 1 pp)",
    "program_dependent": "prompt / instruction optimization - other programs solve it",
    "regression": "add to a guard set; revert the change that broke it",
    "unknown": "observe more: the item has too little history",
}


def tier(task_map: TaskMap, role: str, item: ItemId, *, dead: float = 0.05, hard: float = 0.5, min_obs: int = 6) -> str:
    """'dead' | 'hard' | 'easy' | 'unknown' from the item's solve rate over every earlier observation."""
    s = task_map.stats.get(role, {}).get(item)
    if s is None or s.n < min_obs:
        return "unknown"
    return "dead" if s.rate <= dead else ("hard" if s.rate <= hard else "easy")


def forecast(task_map: TaskMap, role: str, item: ItemId, *, min_obs: int = 6) -> float | None:
    """A score for "an optimizer's best program will solve this failing item": the item's solve rate over earlier
    observations. Rank-valid (AUC 0.80-0.98 in N1 / N3); not a calibrated probability. None without history."""
    s = task_map.stats.get(role, {}).get(item)
    return None if s is None or s.n < min_obs else s.rate


@dataclass(frozen=True)
class Fate:
    item: ItemId
    fate: str
    tier: str
    rate: float | None
    flip_rate: float | None
    lever: str


def fate_of(
    task_map: TaskMap,
    role: str,
    item: ItemId,
    *,
    defects: Collection[ItemId] = (),
    second: TaskMap | None = None,
    flips: Mapping[ItemId, float] | None = None,
    flaky_min: float = 0.2,
    dead: float = 0.05,
    hard: float = 0.5,
    min_obs: int = 6,
) -> Fate:
    """The FATE class of one failing item.

    defects   items an audit labelled as defects of the item itself (gold format, ill-posed, contradictory)
    second    a TaskMap of a second configuration (a stronger model, or another serving set-up): dead there too =>
              defect candidate, alive there => structural (a gap of this model / program / set-up). Without it, and
              without an audit label, a dead item is only 'dead_unconfirmed'.
    flips     item -> share of re-reads of the same program whose outcome differed (`flip_rates`)
    """
    t = tier(task_map, role, item, dead=dead, hard=hard, min_obs=min_obs)
    rate = forecast(task_map, role, item, min_obs=min_obs)
    fr = None if flips is None else flips.get(item)
    if t == "unknown":
        f = "unknown"
    elif t == "dead":
        t2 = None if second is None else tier(second, role, item, dead=dead, hard=hard, min_obs=min_obs)
        if item in defects or t2 == "dead":
            f = "defect"
        elif t2 in ("hard", "easy"):
            f = "structural"
        else:
            f = "dead_unconfirmed"
    elif fr is not None and fr >= flaky_min:
        f = "flaky"
    else:
        f = "program_dependent"
    return Fate(item, f, t, rate, fr, LEVERS[f])


def flip_rates(reads: Mapping[ItemId, Sequence[float]], *, pass_score: float = 1.0) -> dict[ItemId, float]:
    """Item -> share of pairs of reads of the SAME program that disagree on pass / fail (needs >= 2 reads)."""
    out = {}
    for item, rs in reads.items():
        ok = [r >= pass_score for r in rs if r is not None]
        if len(ok) < 2:
            continue
        k = sum(ok)
        n = len(ok)
        out[item] = 2 * k * (n - k) / (n * (n - 1))  # disagreeing pairs / all pairs
    return out


def regressions(
    parent: Mapping[ItemId, Sequence[float]], child: Mapping[ItemId, Sequence[float]], *, pass_score: float = 1.0
) -> list[ItemId]:
    """Items every read of the parent passes and every read of the child fails (>= 2 reads each): broken, not noise."""
    out = []
    for item, pr in parent.items():
        cr = child.get(item)
        if not cr or len(pr) < 2 or len(cr) < 2:
            continue
        if all(r >= pass_score for r in pr) and all(r < pass_score for r in cr):
            out.append(item)
    return out


def fate_card(
    task_map: TaskMap,
    role: str,
    failures: Iterable[ItemId],
    *,
    weights: Mapping[ItemId, float] | None = None,
    regressed: Collection[ItemId] = (),
    **kw,
) -> dict:
    """Per FATE class: count, share of the loss (`weights`, default 1 per failure), mean forecast, the lever, and the
    items. Items in `regressed` are classed 'regression' first. Keyword arguments go to `fate_of`."""
    rows: dict[str, list[Fate]] = {}
    for item in failures:
        if item in regressed:
            f = Fate(item, "regression", tier(task_map, role, item), forecast(task_map, role, item), None,
                     LEVERS["regression"])  # fmt: skip
        else:
            f = fate_of(task_map, role, item, **kw)
        rows.setdefault(f.fate, []).append(f)
    w = weights or {}
    total = sum(w.get(f.item, 1.0) for v in rows.values() for f in v) or 1.0
    card = {}
    for cls in FATES:
        v = rows.get(cls)
        if not v:
            continue
        rates = [f.rate for f in v if f.rate is not None]
        card[cls] = {
            "n": len(v),
            "loss_share": round(sum(w.get(f.item, 1.0) for f in v) / total, 4),
            "mean_forecast": round(sum(rates) / len(rates), 4) if rates else None,
            "tiers": dict(Counter(f.tier for f in v)),
            "lever": LEVERS[cls],
            "items": [f.item for f in v],
        }
    return card


def cold_start_tiers(
    reads: Mapping[ItemId, Sequence[float]], *, pass_score: float = 1.0, min_reads: int = 3, hard: float = 0.5
) -> dict[ItemId, tuple[str, float]]:
    """Item -> (tier, rate) from k re-reads of ONE program, for a task with no earlier runs. 'dead' = no read passes.
    Five seed re-reads gave AUC 0.74-0.77 for the later fate (the full history 0.85-0.98)."""
    out = {}
    for item, rs in reads.items():
        ok = [r >= pass_score for r in rs if r is not None]
        if len(ok) < min_reads:
            out[item] = ("unknown", float("nan"))
            continue
        rate = sum(ok) / len(ok)
        out[item] = ("dead" if rate == 0 else ("hard" if rate <= hard else "easy"), rate)
    return out


def drift(
    saved: Mapping[ItemId, Sequence[float]],
    fresh: Mapping[ItemId, Sequence[float]],
    *,
    pass_score: float = 1.0,
    z_max: float = 3.0,
) -> dict:
    """Has the serving set-up moved? Mean pass rate of fresh re-reads of a program minus its saved pass rate, on the
    items both have, with a standard error from the fresh re-read spread; `flagged` if |z| > z_max. Also counts saved-
    dead items (no saved read passes) that pass in most fresh reads. Run it before any cross-provider comparison."""
    items = [i for i in saved if i in fresh and saved[i] and fresh[i]]
    if not items:
        return {"items": 0, "flagged": False}
    sv = [sum(r >= pass_score for r in saved[i]) / len(saved[i]) for i in items]
    fr = [sum(r >= pass_score for r in fresh[i]) / len(fresh[i]) for i in items]
    n = len(items)
    diff = sum(fr) / n - sum(sv) / n
    # item-level paired differences: their spread is the standard error of the mean difference
    d = [a - b for a, b in zip(fr, sv, strict=True)]
    md = sum(d) / n
    se = (sum((x - md) ** 2 for x in d) / (n - 1) / n) ** 0.5 if n > 1 else float("nan")
    z = diff / se if se and se == se and se > 0 else float("inf") if diff else 0.0
    revived = [i for i, a, b in zip(items, fr, sv, strict=True) if b == 0 and a > 0.5]
    return {"items": n, "saved_mean": sum(sv) / n, "fresh_mean": sum(fr) / n, "diff": diff, "se": se, "z": z,
            "flagged": abs(z) > z_max, "revived_dead": revived}  # fmt: skip
