"""MIPROv2 adapter for the failure map: planned minibatch rows and map estimates as the search objective.

MIPROv2 (dspy 3.x) scores every trial on a random minibatch of the validation set and, every few trials, fully
evaluates the parameter combination with the best mean minibatch score. Both go through one function,
``dspy.teleprompt.mipro_optimizer_v2.eval_candidate_program``. ``MapMinibatchEvaluator`` replaces it:

* full evaluations run unchanged; their per-row scores enter the map, and the best fully evaluated program becomes the
  reference;
* ``mode="map"``: a minibatch reads the rows the map plans for this program (the most informative unread rows plus
  a random audit share) and returns the map estimate (read rows + unread rows imputed from the reference) as the
  score Optuna sees and MIPROv2 averages;
* ``mode="plain"``: the stock random minibatch and its raw mean, reproduced exactly (same rng calls), only logged.

What G4u-r showed, read honestly (docs/GLITCHMAP-FABLE-ANALYSIS-20261204.md, section 1.1): the map objective is
close to the full score mainly because most of it is the reference's own score. A constant predictor ("the current
reference score, no rows read") errs by 3.0-3.9 pp on the same full evaluations, against 2.9 for the map and 8.2 for
the stock minibatch. So this adapter removes the stock objective's winner's curse by shrinkage to the incumbent; it
does not show that the map's row choice helps. The objective also jumps when the reference changes.

Nothing here is specific to MIPROv2 beyond the function it replaces: the map, the plan and the estimate are the
optimizer-agnostic services of ``glitchmap.failmap``.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from ..failmap import FailureMap


def _row_score(s: Any) -> float:
    if isinstance(s, (int, float, bool)):
        return float(s)
    v = getattr(s, "score", None)
    return float(v) if v is not None else 0.0


def program_key(program: Any) -> str:
    """Content key of a program: every predictor's instructions and demos."""
    parts = []
    for name, p in program.named_predictors():
        demos = [d.toDict() if hasattr(d, "toDict") else dict(d) for d in getattr(p, "demos", [])]
        parts.append([name, p.signature.instructions, demos])
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


class MapMinibatchEvaluator:
    def __init__(self, valset: list, *, mode: str = "map", audit_rows: int = 5, seed: int = 0, pass_score: float = 1.0):
        if mode not in ("map", "plain"):
            raise ValueError(mode)
        self.mode = mode
        self.valset = list(valset)
        self.pos = {id(ex): i for i, ex in enumerate(self.valset)}
        self.map = FailureMap(range(len(self.valset)), pass_score=pass_score)
        self.audit_rows = audit_rows
        self.seed = seed
        self.ref: str | None = None
        self.ref_score = float("-inf")
        self.log: list[dict] = []
        self.calls = 0

    # -------------------------------------------------------------------------------------------- helpers

    def _index(self, ex: Any) -> int:
        i = self.pos.get(id(ex))
        if i is None:  # MIPROv2 may hand a copy of the valset (auto mode resamples it): match by content
            key = json.dumps(dict(ex), sort_keys=True, default=str)
            for j, v in enumerate(self.valset):
                if json.dumps(dict(v), sort_keys=True, default=str) == key:
                    self.pos[id(ex)] = j
                    return j
            raise KeyError("example not in the valset given to MapMinibatchEvaluator")
        return i

    def _run(self, evaluate, program, rows: list[int], kind: str):
        exs = [self.valset[i] for i in rows]
        res = evaluate(program, devset=exs, callback_metadata={"metric_key": f"eval_{kind}"})
        scores = {}
        for ex, _pred, s in getattr(res, "results", []) or []:
            scores[self._index(ex)] = _row_score(s)
        self.calls += len(rows)
        return res, scores

    def _plan(self, key: str, n: int) -> list[int]:
        read = set(self.map.read(key))
        order = [i for i in self.map.order(exclude=key, seed=self.seed) if i not in read]
        n = min(n, len(order))
        a = min(self.audit_rows, n)
        head = order[: n - a]
        rest = order[n - a :]
        rng = random.Random(f"{self.seed}|{key}|{len(read)}")
        return head + (rng.sample(rest, a) if a and len(rest) >= a else rest[:a])

    # -------------------------------------------------------------------------------------------- the hook

    def __call__(self, batch_size, trainset, candidate_program, evaluate, rng=None):
        """As the stock function: an evaluation that raises (e.g. Evaluate's max_errors) scores 0.0 and is logged."""
        try:
            return self._call(batch_size, trainset, candidate_program, evaluate, rng)
        except Exception as e:
            from types import SimpleNamespace

            full = batch_size >= len(trainset)
            self.log.append({"key": program_key(candidate_program), "kind": "full" if full else "mb", "rows": 0,
                             "score": 0.0, "error": f"{type(e).__name__}: {str(e)[:200]}"})  # fmt: skip
            return SimpleNamespace(score=0.0, results=[])

    def _call(self, batch_size, trainset, candidate_program, evaluate, rng=None):
        from dspy.teleprompt.utils import create_minibatch

        key = program_key(candidate_program)
        full = batch_size >= len(trainset)
        if full:
            res, scores = self._run(evaluate, candidate_program, [self._index(ex) for ex in trainset], "full")
            self.map.record_many(key, scores)
            score = float(res.score)
            if score > self.ref_score:
                self.ref, self.ref_score = key, score
            self.log.append({"key": key, "kind": "full", "rows": len(scores), "score": score})
            return res
        if self.mode == "plain" or self.ref is None:
            batch = create_minibatch(trainset, batch_size, rng)  # the stock draw, same rng calls
            res, scores = self._run(evaluate, candidate_program, [self._index(ex) for ex in batch], "minibatch")
            self.map.record_many(key, scores)
            self.log.append({"key": key, "kind": "mb", "rows": len(scores), "score": float(res.score),
                             "raw": float(res.score)})  # fmt: skip
            return res
        rows = self._plan(key, batch_size)
        if rows:
            res, scores = self._run(evaluate, candidate_program, rows, "minibatch")
            self.map.record_many(key, scores)
            raw = float(res.score)
        else:  # every row already read: the estimate is the full mean, no new calls
            res, raw = None, float("nan")
        est = self.map.estimate(key, self.ref)
        score = 100.0 * est["estimate"]
        self.log.append({"key": key, "kind": "mb", "rows": len(rows), "score": score, "raw": raw,
                         "read": est["read"], "imputed": est["imputed"]})  # fmt: skip
        if res is None:  # MIPROv2 reads only .score
            from types import SimpleNamespace

            return SimpleNamespace(score=score, results=[])
        res.score = score
        return res

    # -------------------------------------------------------------------------------------------- audit

    def objective_errors(self) -> list[dict]:
        """For every full evaluation after the first: the mean of the objective values MIPROv2 saw for that program
        on minibatches before it (what it selected on) against its full score, in percentage points."""
        out, seen = [], {}
        for e in self.log:
            if e["kind"] == "mb":
                seen.setdefault(e["key"], []).append(e["score"])
            elif e["kind"] == "full" and seen.get(e["key"]) and not e.get("error"):
                obj = sum(seen[e["key"]]) / len(seen[e["key"]])
                out.append({"key": e["key"], "objective": obj, "full": e["score"], "error": obj - e["score"],
                            "n_mb": len(seen[e["key"]])})  # fmt: skip
        return out


def patch_mipro(evaluator: MapMinibatchEvaluator):
    """Install ``evaluator`` in place of MIPROv2's eval_candidate_program; returns a restore function."""
    import dspy.teleprompt.mipro_optimizer_v2 as m

    original = m.eval_candidate_program
    m.eval_candidate_program = evaluator

    def restore() -> None:
        m.eval_candidate_program = original

    return restore
