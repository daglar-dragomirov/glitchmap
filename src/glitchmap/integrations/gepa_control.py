"""GEPA adapter for the universal failure map (glitchmap.failmap): which validation rows a new candidate is read on.

Thin by design: the map, the plan and the estimate are ``FailureMap``'s; this file only translates GEPA's state and
hooks. The same three calls (``record``, ``plan_rows``, ``estimate``) serve any optimizer that compares candidates
on a dev set.

Usage (gepa.optimize / dspy.GEPA ``gepa_kwargs``)::

    policy = MapEvaluationPolicy(top=0.4, audit=0.1)
    gepa_kwargs = {"val_evaluation_policy": policy, "callbacks": [policy]}

The policy is also a callback: ``on_candidate_selected`` tells it the parent of the child about to be validated
(GEPA's ``get_eval_batch`` is called without it). The first ``warm`` candidates and the seed are read in full.
"""

from __future__ import annotations

import random
from typing import Any

from ..failmap import FailureMap


class MapEvaluationPolicy:
    """GEPA ``EvaluationPolicy`` (structural: get_eval_batch / get_valset_score / get_best_program)."""

    def __init__(self, *, top: float = 0.4, audit: float = 0.1, warm: int = 3, seed: int = 0, pass_score: float = 1.0):
        self.top, self.audit, self.warm, self.seed, self.pass_score = top, audit, warm, seed, pass_score
        self.parent: int | None = None
        self.plans: list[dict] = []  # one per sparse read: {"n_before", "parent", "rows", "audit"}
        self._cache_key: tuple | None = None
        self._map: FailureMap | None = None
        self._est: dict[int, float] = {}

    # -- GEPA callback
    def on_candidate_selected(self, event: Any) -> None:
        self.parent = int(event["candidate_idx"])

    def __getattr__(self, name: str):  # every other callback event is a no-op
        if name.startswith("on_"):
            return lambda *a, **k: None
        raise AttributeError(name)

    # -- the map, rebuilt from GEPA's state when it changed
    def _build(self, state) -> FailureMap:
        subs = state.prog_candidate_val_subscores
        key = (len(subs), sum(len(s) for s in subs))
        if key == self._cache_key and self._map is not None:
            return self._map
        ids = sorted({i for s in subs for i in s} | set(getattr(self, "_all_ids", [])))
        fm = FailureMap(ids, pass_score=self.pass_score)
        est: dict[int, float] = {}
        for i, s in enumerate(subs):
            fm.record_many(i, s)
            parents = [p for p in (state.parent_program_for_candidate[i] or []) if p is not None]
            if len(s) >= len(ids) or not parents:
                est[i] = sum(s.values()) / len(s) if s else float("-inf")
            else:
                est[i] = fm.estimate(i, parents[0])["estimate"]
        self._cache_key, self._map, self._est = key, fm, est
        return fm

    # -- EvaluationPolicy
    def get_eval_batch(self, loader, state, target_program_idx=None) -> list:
        ids = list(loader.all_ids())
        self._all_ids = ids
        n = len(state.prog_candidate_val_subscores)
        if n < self.warm or self.parent is None:
            return ids
        fm = self._build(state)
        rng = random.Random(f"{self.seed}|{n}")
        plan = fm.plan_rows(top=self.top, audit=self.audit * (1 - self.top), seed=rng.randrange(1 << 30))
        self.plans.append(
            {
                "n_before": n,
                "parent": self.parent,
                "rows": len(plan["rows"]),
                "audit": sum(1 for v in plan["strata"].values() if v == "audit"),
            }
        )
        return plan["rows"]

    def get_valset_score(self, program_idx: int, state) -> float:
        self._build(state)
        return self._est[program_idx]

    def get_best_program(self, state) -> int:
        self._build(state)
        return max(self._est, key=lambda i: (self._est[i], len(state.prog_candidate_val_subscores[i])))

    # -- reading the result
    def estimates(self, state) -> dict[int, float]:
        self._build(state)
        return dict(self._est)
