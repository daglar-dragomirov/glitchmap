"""Mutation targeting by expected gain, with a learned 'do not diagnose' arm.

AdaMAST / the GEPA enricher hand every finding to reflection; the RIDER design says "target the most frequent
failure". Frequency alone ignores (a) how much score the mode costs and (b) whether mutations aimed at it have
ever worked. Here each arm is scored

    EG(m)    = prevalence(m among failed) * loss(m) * theta_m        theta_m    ~ Beta(1 + fixes, 1 + misses)
    EG(none) = rho * loss(all failed)          * theta_none          theta_none ~ Beta(1 + wins, 1 + losses)

and the arm with the largest Thompson sample is chosen. theta is updated from causal verdicts (causal.py), so a
taxonomy whose feedback does not help (RIDER's S5/S5b: -0.030 and -0.063 against plain GEPA) loses to the plain
arm automatically instead of being applied forever.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from .feedback import plan_feedback
from .taxonomy import Taxonomy
from .types import ContrastPair, Diagnosis, ModeStatus, MutationPlan, Trace


@dataclass
class Planner:
    policy: str = "expected_gain"  # expected_gain | frequency | thompson_off (posterior mean)
    rho: float = 0.5  # how much of the failure mass plain reflection addresses, relative to a targeted fix
    use_statuses: tuple[str, ...] = (ModeStatus.CERTIFIED.value,)
    allow_none: bool = True
    seed: int = 0
    none_wins: float = 0.0
    none_losses: float = 0.0
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def _theta(self, a: float, b: float) -> float:
        if self.policy == "thompson_off":
            return (1 + a) / (2 + a + b)
        return self._rng.betavariate(1 + a, 1 + b)

    def plan(
        self,
        taxonomy: Taxonomy,
        traces: list[Trace],
        diagnoses: list[Diagnosis],
        pairs: dict[str, ContrastPair] | None = None,
        components: list[str] | None = None,
        pass_threshold: float = 1.0,
    ) -> MutationPlan:
        pairs = pairs or {}
        tmap = {t.trace_id: t for t in traces}
        failed = [t for t in traces if t.failed(pass_threshold)]
        if not failed:
            return MutationPlan(mode_id=None, component=None, expected_gain=0.0, rationale="no failures",
                                feedback="")
        fail_rate = len(failed) / len(traces)
        loss_all = sum(1 - (t.score or 0.0) for t in failed) / len(failed)
        fired: dict[str, list[Trace]] = defaultdict(list)
        comp_votes: dict[str, dict[str | None, int]] = defaultdict(lambda: defaultdict(int))
        for d in diagnoses:
            t = tmap.get(d.trace_id)
            if t is None or not t.failed(pass_threshold):
                continue
            for f in d.findings:
                m = taxonomy.get(f.mode_id)
                if m is None or (m.origin != "signal" and m.status.value not in self.use_statuses):
                    continue
                if components and f.component is not None and f.component not in components:
                    continue
                if t not in fired[f.mode_id]:
                    fired[f.mode_id].append(t)
                comp_votes[f.mode_id][f.component] += 1
        scores: dict[str | None, float] = {}
        for mid, ts in fired.items():
            m = taxonomy.get(mid)
            prev = len(ts) / len(failed)
            loss = sum(1 - (t.score or 0.0) for t in ts) / len(ts)
            if self.policy == "frequency":
                scores[mid] = prev
            else:
                scores[mid] = fail_rate * prev * loss * self._theta(m.stats.fix_successes, m.stats.fix_failures)
        if self.allow_none and self.policy != "frequency":
            scores[None] = fail_rate * self.rho * loss_all * self._theta(self.none_wins, self.none_losses)
        if not scores:
            return MutationPlan(mode_id=None, component=None, expected_gain=0.0,
                                rationale="no certified mode fired on the failed runs; plain reflection",
                                feedback="")
        best = max(scores, key=lambda k: scores[k])
        if best is None:
            plan = MutationPlan(mode_id=None, component=None, expected_gain=scores[None],
                                rationale="plain-reflection arm has the highest expected gain", feedback="")
        else:
            votes = comp_votes[best]
            comp = max(votes, key=lambda c: votes[c]) if votes else None
            ts = fired[best]
            m = taxonomy.get(best)
            plan = MutationPlan(
                mode_id=best,
                component=comp,
                expected_gain=scores[best],
                rationale=f"{m.name}: fired in {len(ts)}/{len(failed)} failed runs; "
                          f"fix posterior {m.stats.fix_successes:.0f} fixed / {m.stats.fix_failures:.0f} not",
                feedback=plan_feedback(m, ts, len(failed), diagnoses, pairs),
                target_items=sorted({t.input_key for t in ts}),
            )
        self.history.append({"plan": plan.mode_id, "scores": {str(k): round(v, 5) for k, v in scores.items()}})
        return plan
