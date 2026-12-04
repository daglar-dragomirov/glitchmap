"""taskmap - a persistent item-level map of one task, shared by every optimization run on it (opt-in; GLITCHMAP 2.1).

What changes against `glitchmap.failmap.FailureMap` (reasons and replays: docs/GLITCHMAP-FABLE-ANALYSIS-20261204.md)

1. The map outlives the run. Item classes come from all earlier observations on the task (any run, any optimizer),
   so the first proposal of a new run is already planned and no warm-up of three full reads is needed.
2. Estimation is the paired difference to a base vector (the parent) with a positive-part James-Stein shrunk audit
   shift, instead of "unread rows equal the parent". Unbiased when shift is forced to 1.0, never worse than the parent
   imputation when the audit says nothing.
3. Scores are clipped to the metric's own range (`lo`, `hi`), not to [0, 1]; items missing from the base are read,
   never dropped from the denominator.
4. Three consumers, one object:
     evaluator  `plan` + `paired_estimate`            (which validation rows to read, what the candidate scores)
     proposer   `fixability` + `FixabilityBatchSampler` (which training failures are worth a reflection call)
     reporter   `ceiling` + `crossfit_leader`          (what no candidate solves; the leader's score without the
                                                        winner's curse)

Pure Python + the standard library; GEPA classes are imported lazily.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

ItemId = Hashable


@dataclass
class ItemStat:
    n: int = 0  # observations
    solved: int = 0  # observations with score >= pass_score
    total: float = 0.0  # sum of scores
    runs: set = field(default_factory=set)

    @property
    def rate(self) -> float:
        return self.solved / self.n if self.n else float("nan")


@dataclass
class Estimate:
    mean: float  # estimated mean score over all items
    vector: dict  # item -> value (read value, or imputed)
    n_read: int
    shift: float  # raw mean audit residual (child - base on audited rows)
    lam: float  # shrinkage applied to the shift, in [0, 1]
    se: float  # standard error of `mean` from the audit residuals (0 when nothing was imputed).
    #                             NOT calibrated yet: it ignores the error already carried by an estimated base
    #                             vector and the rerun noise of unread rows; on real matrices the 95 % interval
    #                             covers the full read in 55-72 % of candidates (replay E13). Do not gate on it.

    def interval(self, z: float = 1.96) -> tuple[float, float]:
        return self.mean - z * self.se, self.mean + z * self.se


class TaskMap:
    """Observations of (role, item) -> score, accumulated across candidates and runs of one (task, task model)."""

    def __init__(self, pass_score: float = 1.0, lo: float = 0.0, hi: float = 1.0):
        if not lo < hi:
            raise ValueError("lo must be below hi")
        self.pass_score, self.lo, self.hi = pass_score, lo, hi
        self.stats: dict[str, dict[ItemId, ItemStat]] = {}

    # ---------------------------------------------------------------- recording
    def observe(self, role: str, item: ItemId, score: float, run: str = "") -> None:
        if score is None or (isinstance(score, float) and math.isnan(score)):
            return  # a failed call is not an observation
        s = self.stats.setdefault(role, {}).setdefault(item, ItemStat())
        s.n += 1
        s.solved += int(score >= self.pass_score)
        s.total += float(score)
        s.runs.add(run)

    def observe_many(self, role: str, scores: Mapping[ItemId, float], run: str = "") -> None:
        for item, score in scores.items():
            self.observe(role, item, score, run)

    # ---------------------------------------------------------------- classes
    def rate(self, role: str, item: ItemId, exclude_run: str | None = None) -> float:
        s = self.stats.get(role, {}).get(item)
        if s is None or s.n == 0 or (exclude_run is not None and s.runs == {exclude_run}):
            return float("nan")
        return s.rate

    def item_class(
        self, role: str, item: ItemId, *, dead: float = 0.05, settled: float = 0.95, min_obs: int = 6
    ) -> str:
        """'dead' | 'settled' | 'contested' | 'unknown' (fewer than `min_obs` observations)."""
        s = self.stats.get(role, {}).get(item)
        if s is None or s.n < min_obs:
            return "unknown"
        if s.rate <= dead:
            return "dead"
        if s.rate >= settled:
            return "settled"
        return "contested"

    def ceiling(self, role: str, items: Iterable[ItemId], min_obs: int = 30) -> tuple[float, list[ItemId]]:
        """Upper bound on any candidate's pass rate implied by items nobody has ever solved, and those items.

        Only items with at least `min_obs` observations and zero solves count: they are candidates for inspection
        (label or scoring defects), not proof."""
        items = list(items)
        never = [
            i for i in items if (s := self.stats.get(role, {}).get(i)) is not None and s.n >= min_obs and s.solved == 0
        ]
        return (1.0 - len(never) / len(items) if items else float("nan")), never

    # ---------------------------------------------------------------- evaluator
    def plan(
        self,
        role: str,
        items: Sequence[ItemId],
        *,
        audit: float = 0.15,
        rng: random.Random | None = None,
        min_audit: int = 8,
    ) -> tuple[list[ItemId], list[ItemId]]:
        """(rows to read, the audited subset of them).

        Read every contested or unknown row; audit a random share of the dead and settled rows. With an empty map every
        row is unknown, so the plan is a full read - the safe default."""
        rng = rng or random.Random(0)
        must = [i for i in items if self.item_class(role, i) in ("contested", "unknown")]
        rest = [i for i in items if self.item_class(role, i) in ("dead", "settled")]
        k = min(len(rest), max(min_audit, round(audit * len(rest)))) if rest else 0
        aud = rng.sample(rest, k) if k else []
        return must + aud, aud

    def paired_estimate(
        self,
        items: Sequence[ItemId],
        read: Mapping[ItemId, float],
        base: Mapping[ItemId, float],
        audit_ids: Iterable[ItemId],
        *,
        shrink: str = "js",
    ) -> Estimate:
        """Score of a candidate from the rows read and a base vector (its parent, itself read or estimated).

        Unread rows take base + lam * r, where r is the mean of (candidate - base) on the audited rows - a random
        sample of the rows the plan did not select - and lam is the positive-part James-Stein factor
        max(0, 1 - var(r) / r^2) (`shrink='js'`), 1 (`'full'`, the unbiased difference estimator) or 0 (`'none'`,
        what FailureMap.estimate does). Rows missing from the base cannot be imputed and raise."""
        aud = [i for i in audit_ids if i in read and i in base]
        res = [read[i] - base[i] for i in aud]
        r = sum(res) / len(res) if res else 0.0
        var_r = (sum((x - r) ** 2 for x in res) / (len(res) - 1) / len(res)) if len(res) > 1 else float("inf")
        if shrink == "full":
            lam = 1.0
        elif shrink == "none" or not res or r == 0.0:
            lam = 0.0
        else:
            lam = max(0.0, 1.0 - var_r / (r * r))
        vec, n_unread = {}, 0
        for i in items:
            if i in read:
                vec[i] = float(read[i])
            elif i in base:
                vec[i] = min(self.hi, max(self.lo, base[i] + lam * r))
                n_unread += 1
            else:
                raise KeyError(f"item {i!r} is neither read nor in the base vector: read it")
        n = len(items)
        se = (n_unread / n) * math.sqrt(var_r) if n_unread and math.isfinite(var_r) else 0.0
        return Estimate(sum(vec.values()) / n, vec, len(read), r, lam, se)

    # ---------------------------------------------------------------- proposer
    def fixability(self, role: str, failed_items: Iterable[ItemId]) -> dict[str, int]:
        """Counts of a parent's minibatch failures by class. A minibatch whose failures are all 'dead' is not worth a
        reflection call (replay E9: 8.7 % of such proposals are kept against 36 % otherwise)."""
        out = {"dead": 0, "settled": 0, "contested": 0, "unknown": 0}
        for i in failed_items:
            out[self.item_class(role, i)] += 1
        return out

    # ---------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        data = {
            "pass_score": self.pass_score,
            "lo": self.lo,
            "hi": self.hi,
            "stats": {
                role: [[k, s.n, s.solved, s.total, sorted(s.runs)] for k, s in d.items()]
                for role, d in self.stats.items()
            },
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> TaskMap:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        m = cls(data["pass_score"], data["lo"], data["hi"])
        for role, rows in data["stats"].items():
            m.stats[role] = {
                (tuple(k) if isinstance(k, list) else k): ItemStat(n, solved, total, set(runs))
                for k, n, solved, total, runs in rows
            }
        return m


# -------------------------------------------------------------------- reporter
def crossfit_leader(
    matrix: Sequence[Sequence[float]], *, folds: int = 5, reps: int = 20, seed: int = 0
) -> tuple[float, float]:
    """(honest score of the argmax candidate, its apparent score).

    The leader is chosen on folds-1 parts of the items and scored on the held-out part; averaged over `reps` random
    partitions. Items are independent draws, so the held-out part is free of the selection's winner's curse. Costs no
    model call. With one candidate both numbers coincide."""
    K, n = len(matrix), len(matrix[0])
    if any(len(row) != n for row in matrix):
        raise ValueError("ragged matrix: cross-fitting needs every candidate read on every item")
    folds = min(folds, n)
    rng = random.Random(seed)
    tot = [sum(row) for row in matrix]
    acc = 0.0
    for _ in range(reps):
        perm = list(range(n))
        rng.shuffle(perm)
        for f in range(folds):
            out = perm[f::folds]
            out_sum = [sum(row[i] for i in out) for row in matrix]
            lead = max(range(K), key=lambda c: (tot[c] - out_sum[c]) / (n - len(out)))  # ties -> earliest candidate
            acc += out_sum[lead]
    return acc / (reps * n), max(tot) / n


# -------------------------------------------------------------------- GEPA glue (lazy imports)
def is_hard(task_map: TaskMap, role: str, item: ItemId, *, hard: float = 0.5, min_obs: int = 6) -> bool:
    """A row the map calls contested and solved at most `hard` of the time: the rows whose failures GEPA repairs
    most often per reflection slot (P1: 36 % / 27 % against 6.6 % / 3.2 % on dead rows)."""
    s = task_map.stats.get(role, {}).get(item)
    return task_map.item_class(role, item, min_obs=min_obs) == "contested" and s is not None and s.rate <= hard


def fix_minibatch(
    task_map: TaskMap,
    ids: list,
    all_ids: list,
    rng: random.Random,
    *,
    role: str = "train",
    max_dead: int = 0,
    min_hard: int = 0,
) -> list:
    """The minibatch rule of `make_fixability_sampler`, without gepa: dead rows beyond `max_dead` are replaced by
    random non-dead rows, then, while fewer than `min_hard` rows are hard, the last non-hard row is replaced by a random
    hard one. The batch size never changes; with an empty map the batch is returned as is."""
    ids = list(ids)
    dead = [i for i in ids if task_map.item_class(role, i) == "dead"]
    if len(dead) > max_dead:
        keep = [i for i in ids if i not in dead[max_dead:]]
        pool = [i for i in all_ids if i not in keep and task_map.item_class(role, i) != "dead"]
        rng.shuffle(pool)
        ids = (keep + pool[: len(ids) - len(keep)]) if pool else ids
    if min_hard:
        hard_pool = [i for i in all_ids if i not in ids and is_hard(task_map, role, i)]
        rng.shuffle(hard_pool)
        while sum(is_hard(task_map, role, i) for i in ids) < min_hard and hard_pool:
            j = max(k for k, i in enumerate(ids) if not is_hard(task_map, role, i))
            ids[j] = hard_pool.pop()
    return ids


def make_fixability_sampler(
    task_map: TaskMap,
    minibatch_size: int,
    *,
    role: str = "train",
    seed: int = 0,
    max_dead: int = 0,
    min_hard: int = 0,
):
    """A gepa BatchSampler that never fills a reflection minibatch with rows the map calls dead, and optionally puts
    at least `min_hard` hard rows (`is_hard`) into every minibatch.

    Rows are drawn from the stock epoch-shuffled order and then passed through `fix_minibatch`. With an empty map it is
    exactly the stock sampler."""
    from gepa.strategies.batch_sampler import EpochShuffledBatchSampler

    class FixabilityBatchSampler(EpochShuffledBatchSampler):
        def next_minibatch_ids(self, loader, state):
            ids = list(super().next_minibatch_ids(loader, state))
            return fix_minibatch(task_map, ids, list(loader.all_ids()), self.rng, role=role, max_dead=max_dead,
                                 min_hard=min_hard)  # fmt: skip

    return FixabilityBatchSampler(minibatch_size, rng=random.Random(seed))
