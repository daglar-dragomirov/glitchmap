"""GEPA adapters for the failure map: which validation rows a new candidate is read on, and what it scores.

Thin by design: the map, the plan and the estimate are ``glitchmap.failmap`` (one run) or ``glitchmap.taskmap``
(carried across runs); this file only translates GEPA's state and hooks.

Usage (gepa.optimize / dspy.GEPA ``gepa_kwargs``)::

    policy = MapEvaluationPolicy(top=0.3, audit=0.23)           # map built inside the run
    policy = CarriedMapPolicy(task_map, run_id="hotpot-s0")      # map carried from earlier runs on the task
    gepa_kwargs = {"val_evaluation_policy": policy, "callbacks": [policy]}

The policy must also be registered as a callback: ``on_candidate_selected`` tells it the parent of the child about to
be validated (GEPA's ``get_eval_batch`` is called without it).

GEPA keeps one score dict per candidate (``state.prog_candidate_val_subscores``) and derives from it both the
aggregate score that ``GEPAResult.best_idx`` (and so ``dspy.GEPA``'s returned program) uses and the per-row Pareto
fronts that choose parents. With sparse reads both see only the rows read: the returned program was then chosen on
raw subset means, and the candidates read in full owned the fronts (G3: they were parents in 50-54 % of iterations
against 9-17 % in plain GEPA). Hence two switches:

* ``complete_state`` (default True): after a sparse read the candidate's entry in ``prog_candidate_val_subscores`` is
  replaced by its completed vector (read rows as read, unread rows imputed). ``best_idx`` and the aggregate scores are
  then the estimates. The rows actually read are kept in ``policy.read_rows``.
* ``impute_fronts`` (default False in ``MapEvaluationPolicy``, True in ``CarriedMapPolicy``): the candidate also
  enters the per-row Pareto fronts on its imputed rows, so parent selection sees every candidate on every row.

GEPA asks for a new candidate's score (``get_valset_score``) right after adding it to the state, before any callback,
so that is where the rows read are registered. Both switches assume ``use_merge=False`` (the merge proposer would
treat imputed rows as read).
"""

from __future__ import annotations

import random
from typing import Any

from ..failmap import FailureMap


class _PolicyBase:
    """Shared GEPA plumbing: callbacks, read-row bookkeeping, state completion."""

    complete_state: bool = True
    impute_fronts: bool = False

    def __init__(self) -> None:
        self.parent: int | None = None
        self.read_rows: dict[int, dict] = {}  # candidate idx -> {row: score} actually read
        self.plans: list[dict] = []
        self._vec: dict[int, dict] = {}  # candidate idx -> completed vector
        self._est: dict[int, float] = {}
        self._all_ids: list = []
        self._pending: Any = None  # what get_eval_batch planned for the candidate being read

    # -- GEPA callbacks
    def on_candidate_selected(self, event: Any) -> None:
        self.parent = int(event["candidate_idx"])

    def __getattr__(self, name: str):  # every other callback event is a no-op
        if name.startswith("on_"):
            return lambda *a, **k: None
        raise AttributeError(name)

    # -- bookkeeping
    def _register(self, idx: int, state) -> None:
        """First sight of a candidate: keep the rows it was read on and what the plan was."""
        if idx in self.read_rows:
            return
        scores = dict(state.prog_candidate_val_subscores[idx])
        self.read_rows[idx] = scores
        sparse = bool(self._all_ids) and len(scores) < len(self._all_ids)
        self._on_register(idx, scores, self._pending if sparse else None)
        self._pending = None

    def _on_register(self, idx: int, scores: dict, pending: Any) -> None:
        pass

    def _reads(self, state) -> list[dict]:
        subs = state.prog_candidate_val_subscores
        return [self.read_rows[i] if i in self.read_rows else subs[i] for i in range(len(subs))]

    def _complete(self, state, idx: int) -> None:
        """Write the completed vector of a sparsely read candidate into GEPA's state (see the module docstring)."""
        read, vec = self.read_rows.get(idx), self._vec.get(idx)
        if read is None or vec is None or len(read) >= len(vec):
            return
        if self.complete_state:
            state.prog_candidate_val_subscores[idx] = dict(vec)
        if self.impute_fronts:
            upd = getattr(state, "_update_pareto_front_for_val_id", None)
            if upd is not None:
                for row, score in vec.items():
                    if row not in read:
                        upd(row, score, idx, None, None, getattr(state, "i", 0) + 1)

    # -- EvaluationPolicy (scores)
    def get_valset_score(self, program_idx: int, state) -> float:
        for i in range(len(state.prog_candidate_val_subscores)):
            self._register(i, state)
        self._refresh(state)
        self._complete(state, program_idx)
        return self._est[program_idx]

    def get_best_program(self, state) -> int:
        for i in range(len(state.prog_candidate_val_subscores)):
            self._register(i, state)
        self._refresh(state)
        reads = self._reads(state)
        return max(self._est, key=lambda i: (self._est[i], len(reads[i])))

    def estimates(self, state) -> dict[int, float]:
        for i in range(len(state.prog_candidate_val_subscores)):
            self._register(i, state)
        self._refresh(state)
        return dict(self._est)

    def _refresh(self, state) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError


class MapEvaluationPolicy(_PolicyBase):
    """GEPA ``EvaluationPolicy`` with the in-run ``FailureMap``. The first ``warm`` candidates are read in full.

    ``audit_shift`` is passed to ``FailureMap.estimate`` (``"js"`` recommended; False reproduces G3)."""

    def __init__(
        self,
        *,
        top: float = 0.4,
        audit: float = 0.1,
        warm: int = 3,
        seed: int = 0,
        pass_score: float = 1.0,
        audit_shift: bool | str = False,
        complete_state: bool = True,
        impute_fronts: bool = False,
    ):
        super().__init__()
        self.top, self.audit, self.warm, self.seed, self.pass_score = top, audit, warm, seed, pass_score
        self.audit_shift, self.complete_state, self.impute_fronts = audit_shift, complete_state, impute_fronts
        self._cache_key: tuple | None = None
        self._map: FailureMap | None = None
        self._plan_of: dict[int, dict] = {}

    def _on_register(self, idx: int, scores: dict, pending: Any) -> None:
        if pending is not None:
            self._plan_of[idx] = pending

    def _refresh(self, state) -> FailureMap:
        reads = self._reads(state)
        key = (len(reads), sum(len(s) for s in reads))
        if key == self._cache_key and self._map is not None:
            return self._map
        ids = sorted({i for s in reads for i in s} | set(self._all_ids))
        fm = FailureMap(ids, pass_score=self.pass_score)
        est: dict[int, float] = {}
        for i, s in enumerate(reads):
            fm.record_many(i, s)
            parents = [p for p in (state.parent_program_for_candidate[i] or []) if p is not None]
            if len(s) >= len(ids) or not parents:
                est[i] = sum(s.values()) / len(s) if s else float("-inf")
                self._vec[i] = dict(s)
            else:
                est[i] = fm.estimate(i, parents[0], self._plan_of.get(i), audit_shift=self.audit_shift)["estimate"]
                self._vec[i] = fm.full_vector(i)
        self._cache_key, self._map, self._est = key, fm, est
        return fm

    def get_eval_batch(self, loader, state, target_program_idx=None) -> list:
        ids = list(loader.all_ids())
        self._all_ids = ids
        n = len(state.prog_candidate_val_subscores)
        for i in range(n):
            self._register(i, state)
        if n < self.warm or self.parent is None:
            self._pending = None
            return ids
        fm = self._refresh(state)
        rng = random.Random(f"{self.seed}|{n}")
        plan = fm.plan_rows(top=self.top, audit=self.audit * (1 - self.top), seed=rng.randrange(1 << 30))
        self._pending = plan
        self.plans.append(
            {
                "n_before": n,
                "parent": self.parent,
                "rows": len(plan["rows"]),
                "audit": sum(1 for v in plan["strata"].values() if v == "audit"),
            }
        )
        return plan["rows"]


class CarriedMapPolicy(_PolicyBase):
    """GEPA ``EvaluationPolicy`` with a ``TaskMap`` carried from earlier runs on the same task (GLITCHMAP 2.1).

    The plan comes from the carried item classes from the first proposal on (no warm-up beyond the seed): every
    contested or unknown row is read, plus a random ``audit`` share of the dead and settled rows. The score is the
    paired estimate against the parent's completed vector with a James-Stein shrunk audit shift. Rows read in this run
    are added to the map (role ``role``, run ``run_id``) unless ``update_map`` is False, so the map can be saved and
    carried to the next run.
    """

    def __init__(
        self,
        task_map,
        *,
        run_id: str,
        role: str = "val",
        audit: float = 0.15,
        min_audit: int = 8,
        shrink: str = "js",
        seed: int = 0,
        complete_state: bool = True,
        impute_fronts: bool = True,
        update_map: bool = True,
    ):
        super().__init__()
        self.map, self.run_id, self.role = task_map, run_id, role
        self.audit, self.min_audit, self.shrink, self.seed = audit, min_audit, shrink, seed
        self.complete_state, self.impute_fronts, self.update_map = complete_state, impute_fronts, update_map
        self._audit_of: dict[int, list] = {}
        self.estimates_log: dict[int, dict] = {}

    def get_eval_batch(self, loader, state, target_program_idx=None) -> list:
        ids = list(loader.all_ids())
        self._all_ids = ids
        n = len(state.prog_candidate_val_subscores)
        for i in range(n):
            self._register(i, state)
        if n == 0 or self.parent is None:
            self._pending = None
            return ids
        rng = random.Random(f"{self.seed}|{n}")
        rows, aud = self.map.plan(self.role, ids, audit=self.audit, rng=rng, min_audit=self.min_audit)
        self._pending = aud
        self.plans.append({"n_before": n, "parent": self.parent, "rows": len(rows), "audit": len(aud)})
        return rows

    def _on_register(self, idx: int, scores: dict, pending: Any) -> None:
        if pending is not None:
            self._audit_of[idx] = list(pending)
        if self.update_map:
            self.map.observe_many(self.role, scores, run=self.run_id)

    def _estimate(self, i: int, state) -> None:
        read = self._reads(state)[i]
        ids = self._all_ids or sorted(read)
        parents = [p for p in (state.parent_program_for_candidate[i] or []) if p is not None]
        if len(read) >= len(ids) or not parents:
            self._vec[i], self._est[i] = dict(read), (sum(read.values()) / len(read) if read else float("-inf"))
            return
        if parents[0] not in self._vec:
            self._estimate(parents[0], state)
        e = self.map.paired_estimate(ids, read, self._vec[parents[0]], self._audit_of.get(i, []), shrink=self.shrink)
        self._vec[i], self._est[i] = e.vector, e.mean
        self.estimates_log[i] = {"read": e.n_read, "shift": e.shift, "lambda": e.lam, "se": e.se}

    def _refresh(self, state) -> None:
        for i in range(len(state.prog_candidate_val_subscores)):
            if i not in self._est:
                self._estimate(i, state)
