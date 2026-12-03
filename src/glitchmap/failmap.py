"""The failure map: what an optimization loop already knows about where its program fails, for ANY method.

GLITCHMAP 2 is optimizer-agnostic. Every automatic method for improving an LLM program or agent system (GEPA, MIPROv2,
TextGrad, ProTeGi, OPRO, AFlow, ADAS, RIDER-4D, a human with a notebook) runs the same loop:

    look at failures  ->  propose a candidate  ->  evaluate candidates on items  ->  accept / select

This module serves the two decisions of that loop that are spent blind to how the program fails, through plain
Python callables, so that no optimizer has to be changed beyond calling them:

* ``confirm_failures`` - is a failure the proposer is about to learn from *stable*? A proposal written from a
  failure that does not reproduce is a re-roll; its "improvement" on the same items is mostly the flaky item passing
  the second time. One extra rollout per failed item tells the two apart.
* ``FailureMap`` - a candidates x items score matrix fed by any evaluator. It classifies items (dead / contested /
  unanimous / unread), orders them by how much they can tell candidates apart, plans which items a new candidate is
  read on (contested rows plus a random audit), and estimates its full score from the rows read (unread rows imputed
  from a reference candidate, usually its parent).

Adapters for particular optimizers live in ``glitchmap.integrations``; nothing here imports one.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

Item = Hashable
Cand = Hashable

# ----------------------------------------------------------------------------------------------------------------
# Stable failures


@dataclass(frozen=True)
class Confirmation:
    """Outcome of re-running the failed items of one evaluation."""

    failed: tuple[Item, ...]  # items that failed in the first run
    stable: tuple[Item, ...]  # failed again on the re-run
    flaky: tuple[Item, ...]  # passed on the re-run
    rerun_scores: Mapping[Item, float] = field(default_factory=dict)

    @property
    def confirmed(self) -> bool:
        """At least one failure reproduced: the evidence a proposer would learn from is real."""
        return bool(self.stable)

    @property
    def rollouts(self) -> int:
        return len(self.failed)


def confirm_failures(
    scores: Mapping[Item, float],
    rerun: Callable[[Sequence[Item]], Mapping[Item, float]],
    *,
    pass_score: float = 1.0,
) -> Confirmation:
    """Re-run the items of ``scores`` below ``pass_score`` once and split them into stable and flaky failures.

    ``rerun(items)`` evaluates the SAME program on those items again (fresh samples) and returns their scores. Works
    with any optimizer: GEPA's minibatch, a TextGrad batch, a MIPROv2 minibatch trial, an agent's failed episodes.
    A failure counts as stable when the re-run is still below ``pass_score`` (for graded metrics: still not a pass).
    """
    failed = tuple(i for i, s in scores.items() if s < pass_score)
    if not failed:
        return Confirmation((), (), (), {})
    again = dict(rerun(list(failed)))
    stable = tuple(i for i in failed if again.get(i, 0.0) < pass_score)
    flaky = tuple(i for i in failed if i not in stable)
    return Confirmation(failed, stable, flaky, again)


# ----------------------------------------------------------------------------------------------------------------
# The candidates x items map


DEAD, CONTESTED, UNANIMOUS, UNREAD = "dead", "contested", "unanimous", "unread"


class FailureMap:
    """Scores of every candidate on every item it was read on, from any evaluation loop.

    ``record(cand, item, score)`` is all an optimizer has to call (or ``record_many``). Repeated reads of the same
    (candidate, item) are kept, which is what makes stability measurable.
    """

    def __init__(self, items: Iterable[Item], *, pass_score: float = 1.0):
        self.items: list[Item] = list(items)
        self.pass_score = pass_score
        self._s: dict[Cand, dict[Item, list[float]]] = {}
        self._est: dict[Cand, dict[Item, float]] = {}

    # -- feeding
    def record(self, cand: Cand, item: Item, score: float) -> None:
        self._s.setdefault(cand, {}).setdefault(item, []).append(float(score))

    def record_many(self, cand: Cand, scores: Mapping[Item, float]) -> None:
        for i, s in scores.items():
            self.record(cand, i, s)

    # -- reading
    @property
    def candidates(self) -> list[Cand]:
        return list(self._s)

    def score(self, cand: Cand, item: Item) -> float | None:
        v = self._s.get(cand, {}).get(item)
        return sum(v) / len(v) if v else None

    def read(self, cand: Cand) -> dict[Item, float]:
        return {i: sum(v) / len(v) for i, v in self._s.get(cand, {}).items()}

    def pool_column(self, item: Item, exclude: Cand | None = None) -> list[float]:
        return [self.score(c, item) for c in self._s if c != exclude and item in self._s[c]]

    def item_class(self, item: Item, exclude: Cand | None = None) -> str:
        col = self.pool_column(item, exclude)
        if not col:
            return UNREAD
        if all(x < self.pass_score for x in col) and max(col) - min(col) < 1e-9:
            return DEAD
        if all(x >= self.pass_score for x in col):
            return UNANIMOUS
        if max(col) - min(col) < 1e-9:  # graded metrics: identical partial scores
            return DEAD if col[0] < self.pass_score else UNANIMOUS
        return CONTESTED

    def classes(self, exclude: Cand | None = None) -> dict[Item, str]:
        return {i: self.item_class(i, exclude) for i in self.items}

    def informativeness(self, item: Item, exclude: Cand | None = None) -> float:
        """Pool variance of the item's scores; unread items rank first (+inf)."""
        col = self.pool_column(item, exclude)
        if len(col) < 2:
            return math.inf
        m = sum(col) / len(col)
        return sum((x - m) ** 2 for x in col) / len(col)

    def order(self, exclude: Cand | None = None, seed: int = 0) -> list[Item]:
        """Items from most to least able to tell candidates apart (ties broken at random, reproducibly)."""
        rng = random.Random(seed)
        tie = {i: rng.random() for i in self.items}
        return sorted(self.items, key=lambda i: (-self.informativeness(i, exclude), tie[i]))

    # -- planning and estimating a new candidate
    def plan_rows(self, *, top: float = 0.4, audit: float = 0.1, seed: int = 0, exclude: Cand | None = None) -> dict:
        """Which items to read a new candidate on: the ``top`` share by informativeness plus a random ``audit`` share
        of the rest. Returns {"rows": [...], "strata": {item: "top"|"audit"}}."""
        n = len(self.items)
        ordered = self.order(exclude, seed)
        k = min(n, round(top * n))
        head, rest = ordered[:k], ordered[k:]
        rng = random.Random(f"audit|{seed}")
        a = min(len(rest), round(audit * n))
        aud = rng.sample(rest, a) if a else []
        strata = {i: "top" for i in head} | {i: "audit" for i in aud}
        return {"rows": head + aud, "strata": strata}

    def full_vector(self, cand: Cand) -> dict[Item, float]:
        """Read values, completed by the candidate's last estimate where unread."""
        return self._est.get(cand, {}) | self.read(cand)

    def estimate(self, cand: Cand, reference: Cand, plan: dict | None = None, *, audit_shift: bool = False) -> dict:
        """Full-set estimate of ``cand``: read rows as they are; unread rows imputed from ``reference``'s full vector
        (its read values, else its own estimate, so imputation chains along a lineage). With ``audit_shift`` the audit
        stratum's mean change against the reference is added to the imputed rows (stratified estimate). The completed
        vector is kept, so a child of ``cand`` can be imputed from it.

        Returns {"estimate", "read", "imputed", "audit_shift", "audit_flips", "audit_n"}.
        """
        if not hasattr(self, "_est"):
            self._est = {}
        mine, ref = self.read(cand), self.full_vector(reference)
        strata = (plan or {}).get("strata", {})
        audit_items = [i for i, s in strata.items() if s == "audit" and i in mine and i in ref]
        shift = (sum(mine[i] - ref[i] for i in audit_items) / len(audit_items)) if audit_items else 0.0
        flips = sum(1 for i in audit_items if (mine[i] >= self.pass_score) != (ref[i] >= self.pass_score))
        vec = dict(mine)
        for i in self.items:
            if i not in vec and i in ref:
                vec[i] = min(1.0, max(0.0, ref[i] + (shift if audit_shift else 0.0)))
        self._est[cand] = vec
        return {
            "estimate": sum(vec.values()) / len(vec) if vec else float("nan"),
            "read": len(mine),
            "imputed": len(vec) - len(mine),
            "audit_shift": shift,
            "audit_flips": flips,
            "audit_n": len(audit_items),
        }
