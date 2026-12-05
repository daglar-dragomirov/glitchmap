"""fate - what will happen to a failure, measured from the item's history rather than named from its trace.

A failure taxonomy names what went wrong in one trace. The question an optimizer's user actually has is different:
*will this failure be fixed, and by what lever?* The answer is in the item's history across runs and candidates
(a `TaskMap`), not in the trace. Evidence (docs/SCREENS.md, round N; docs/GLITCHMAP-VERDICT-FABLE-20261205.md):

  N1  HotpotQA / HoVer / IFBench: epsilon^2 of "the optimizer's best program solves this failure" on the history tier
      0.72 / 0.33 / 0.32, on AdaMAST's first code 0.02 / 0.05 / 0.02.
  N3  ToolHop / BFCL multi-turn (agent trajectories): AUC of the history rate 0.84 [0.73, 0.93], of AdaMAST's codes
      0.49.
  N2  a plain re-read of the same program flips 13-18 % of failed hard items and 2-3 % of dead ones: the noise
      floor a repair has to clear (GEPA's proposal clears it by +13-16 pp on hard items).

Two layers:

  tier      'dead' (solved <= 5 % of observations), 'hard' (<= 50 %), 'easy' (above), 'unknown' (too few
            observations). The tier and the rate itself are the forecast: `forecast` returns the rate as a score
            (rank-valid, AUC above); it is not a calibrated probability.
  FATE      the lever a failure routes to:
              defect             dead, and confirmed by an audit label or dead for a second (stronger) model too
              structural         dead, item valid: change structure, tools or retrieval, not the prompt
              flaky              the same program flips between reads more than `flaky_min` of the time
              program_dependent  stable within a program, differs between programs: the prompt optimizer's ground
              regression         (from `regressions`) passed stably by the parent, failed stably by the child

Pure Python + the standard library.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

from .taskmap import ItemId, TaskMap

TIERS = ("dead", "hard", "easy", "unknown")
FATES = ("defect", "structural", "flaky", "program_dependent", "regression", "unknown")

LEVERS = {
    "defect": "fix or drop the item; report the ceiling without it",
    "structural": "change the program's structure, tools or retrieval - a prompt edit will not reach it",
    "flaky": "sample more: voting, retries, more reads before accepting a candidate",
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
    second    a TaskMap of a second (stronger) task model: dead there too => defect candidate, dead only here =>
              structural (a capability gap of this model / program)
    flips     item -> share of re-reads of the same program whose outcome differed (`flip_rates`)
    """
    t = tier(task_map, role, item, dead=dead, hard=hard, min_obs=min_obs)
    rate = forecast(task_map, role, item, min_obs=min_obs)
    fr = None if flips is None else flips.get(item)
    if t == "unknown":
        f = "unknown"
    elif t == "dead":
        dead_there = second is not None and tier(second, role, item, dead=dead, hard=hard, min_obs=min_obs) == "dead"
        f = "defect" if item in defects or dead_there else "structural"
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
