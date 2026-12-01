"""Glitchmap: the facade an optimizer talks to.

gm = Glitchmap(llm, task="hotpotqa")
gm.fit(seed_traces, cert_traces)              # induce from contrast pairs, certify, refine (bounded rounds)
diags = gm.diagnose(batch)                    # cheap triage + contrast-aware judge
plan = gm.plan(batch, diags, components)      # which mode to target next, or plain reflection
... optimizer mutates with plan.feedback, evaluates the child ...
gm.record_outcome(plan, parent_scores, child_scores)   # causal check, updates the fix posterior
gm.observe(batch, diags)                      # online: uncovered failures -> new candidate modes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .causal import CausalConfig, causal_check, success
from .certify import CertConfig, Certifier, CertReport
from .contrast import build_pairs
from .induce import Inducer
from .judge import Judge, Triage
from .llm import LLM
from .planner import Planner
from .roles import canonical_role
from .taxonomy import Taxonomy
from .types import CausalVerdict, ContrastPair, Diagnosis, ModeStatus, MutationPlan, Trace, Uncovered


@dataclass
class Config:
    pass_threshold: float = 1.0
    max_modes: int = 12
    n_proposals: int = 3
    pairs_per_proposal: int = 12
    cert_rounds: int = 2  # certify -> refine -> certify ...
    online_min_uncovered: int = 5  # uncovered findings needed before proposing new modes
    online_window: int = 60  # a mode silent on this many consecutive failed runs is retired
    triage: str = "failures"
    judge_only_certified: bool = False  # in an optimizer loop: no judge calls when no judged mode is certified
    contrast: bool = True
    max_workers: int = 8
    role_overrides: dict[str, str] = field(default_factory=dict)
    cert: CertConfig = field(default_factory=CertConfig)
    causal: CausalConfig = field(default_factory=CausalConfig)


class Glitchmap:
    def __init__(
        self,
        llm: LLM | None = None,
        *,
        task: str = "default",
        task_description: str = "",
        annotators: list[LLM] | None = None,
        taxonomy: Taxonomy | None = None,
        config: Config | None = None,
        planner: Planner | None = None,
    ) -> None:
        if llm is None:
            from .models import default_llm

            llm = default_llm()
        self.llm = llm
        self.task = task
        self.task_description = task_description
        self.cfg = config or Config()
        # Annotator diversity: distinct models if given, else the same model with distinct reading styles.
        self.annotators = annotators or [llm, llm, llm]
        self.taxonomy = taxonomy or Taxonomy.seed(task)
        self.planner = planner or Planner()
        self.inducer = Inducer(
            [llm],
            llm,
            n_proposals=self.cfg.n_proposals,
            pairs_per_proposal=self.cfg.pairs_per_proposal,
            max_modes=self.cfg.max_modes,
            max_workers=self.cfg.max_workers,
        )
        self.certifier = Certifier(self.annotators, self.cfg.cert, max_workers=self.cfg.max_workers)
        self.reports: list[CertReport] = []
        self.verdicts: list[CausalVerdict] = []
        self._uncovered: list[Uncovered] = []
        self._silent: dict[str, int] = {}

    # -- helpers --------------------------------------------------------------------------------------

    def prepare(self, traces: list[Trace]) -> list[Trace]:
        """Fill canonical roles so modes transfer across forms."""
        for t in traces:
            for s in t.steps:
                if not s.role:
                    s.role = canonical_role(s.component, self.cfg.role_overrides)
        return traces

    def pairs(self, traces: list[Trace]) -> dict[str, ContrastPair]:
        return {p.failed.trace_id: p for p in build_pairs(traces, self.cfg.pass_threshold)}

    # -- build ----------------------------------------------------------------------------------------

    def fit(self, traces: list[Trace], cert_traces: list[Trace] | None = None) -> Taxonomy:
        """Induce modes from `traces`, certify them on `cert_traces` (held out; falls back to `traces`)."""
        self.prepare(traces)
        pairs = list(self.pairs(traces).values())
        if pairs:
            modes = self.inducer.induce(pairs, self.task, self.task_description)
            self.taxonomy.bump()
            for m in modes:
                m.forms = sorted({p.failed.form for p in pairs})
                self.taxonomy.add(m, origin="induced")
        cert = self.prepare(cert_traces) if cert_traces else traces
        self.certify(cert)
        return self.taxonomy

    def certify(self, traces: list[Trace]) -> CertReport:
        report: CertReport | None = None
        for r in range(max(1, self.cfg.cert_rounds)):
            ann = self.certifier.annotate(self.taxonomy, traces)
            report = self.certifier.measure(self.taxonomy, traces, ann)
            self.reports.append(report)
            if r + 1 >= self.cfg.cert_rounds:
                break
            changed = self.certifier.refine(self.taxonomy, traces, ann, self.llm)
            if not changed:
                break
        assert report is not None
        return report

    # -- use ------------------------------------------------------------------------------------------

    def diagnose(
        self, traces: list[Trace], *, triage: Triage | None = None, contrast: bool | None = None
    ) -> list[Diagnosis]:
        self.prepare(traces)
        use_contrast = self.cfg.contrast if contrast is None else contrast
        pairs = self.pairs(traces) if use_contrast else {}
        tri = triage or Triage(policy=self.cfg.triage, pass_threshold=self.cfg.pass_threshold)
        if tri.signal_ids is None:
            tri.signal_ids = {m.id for m in self.taxonomy.active() if m.origin == "signal" and m.status == "certified"}
        if self.cfg.judge_only_certified and not any(m.status == "certified" for m in self.taxonomy.judged()):
            tri.policy, tri.audit_passed = "failures", 0.0
            tri.max_judged = 0  # nothing certified to look for: signals only, no judge calls
        judge = Judge(self.llm, self.taxonomy, max_workers=self.cfg.max_workers)
        return judge.judge_many(traces, pairs, tri)

    def plan(
        self, traces: list[Trace], diagnoses: list[Diagnosis], components: list[str] | None = None
    ) -> MutationPlan:
        return self.planner.plan(
            self.taxonomy, traces, diagnoses, self.pairs(traces), components, self.cfg.pass_threshold
        )

    def record_outcome(
        self,
        plan: MutationPlan,
        parent: dict[str, float],
        child: dict[str, float],
        child_fired: set[str] | None = None,
    ) -> CausalVerdict:
        v = causal_check(plan.mode_id, parent, child, set(plan.target_items), child_fired, self.cfg.causal)
        ok = success(v)
        if plan.mode_id is None:
            if ok is not None:
                if ok:
                    self.planner.none_wins += 1
                else:
                    self.planner.none_losses += 1
        else:
            m = self.taxonomy.get(plan.mode_id)
            if m is not None and ok is not None:
                if ok:
                    m.stats.fix_successes += 1
                else:
                    m.stats.fix_failures += 1
                self.taxonomy.record(
                    "outcome", m.id, f"{v.verdict}: targeted {v.targeted_delta:+.3f}, other {v.other_delta:+.3f}"
                )
        self.verdicts.append(v)
        return v

    def observe(self, traces: list[Trace], diagnoses: list[Diagnosis]) -> list[str]:
        """Online update. Returns ids of modes added (as candidates) or retired."""
        tmap = {t.trace_id: t for t in traces}
        changed: list[str] = []
        judged_failed = [
            d
            for d in diagnoses
            if not d.skipped and tmap.get(d.trace_id) is not None and tmap[d.trace_id].failed(self.cfg.pass_threshold)
        ]
        for d in judged_failed:
            self._uncovered.extend(d.uncovered)
            fired = d.mode_ids()
            for m in self.taxonomy.judged():
                self._silent[m.id] = 0 if m.id in fired else self._silent.get(m.id, 0) + 1
        for m in self.taxonomy.judged():
            if self._silent.get(m.id, 0) >= self.cfg.online_window:
                self.taxonomy.retire(m.id, f"silent on {self._silent[m.id]} consecutive judged failures")
                changed.append(m.id)
        if len(self._uncovered) >= self.cfg.online_min_uncovered:
            start = 1 + max(
                (
                    int(m.id.split(".")[1])
                    for m in self.taxonomy.modes
                    if m.id.startswith("M.") and m.id.split(".")[1].isdigit()
                ),
                default=0,
            )
            try:
                new = self.inducer.from_uncovered(self._uncovered, self.task, start)
            except Exception:
                new = []
            if new:
                self.taxonomy.bump()
                for m in new:
                    m.status = ModeStatus.CANDIDATE
                    self.taxonomy.add(m, origin="online")
                    changed.append(m.id)
            self._uncovered = []
        return changed

    def needs_certification(self) -> bool:
        return any(m.status == ModeStatus.CANDIDATE for m in self.taxonomy.judged())

    def recertify(self, traces: list[Trace]) -> CertReport | None:
        """Online certification: when candidates are pending, certify the taxonomy on recent traces (a candidate that
        passes the same kappa / lift / support gates becomes certified and may drive mutations; a certified mode that no
        longer passes on the current program's runs drops back). None when nothing is pending or the traces cannot
        decide (no failed or no passed run)."""
        if not self.needs_certification():
            return None
        traces = self.prepare(traces)
        if not any(t.failed(self.cfg.pass_threshold) for t in traces) or not any(
            t.score is not None and not t.failed(self.cfg.pass_threshold) for t in traces
        ):
            return None
        was_certified = {m.id for m in self.taxonomy.judged() if m.status == ModeStatus.CERTIFIED}
        report = self.certify(traces)
        for m in self.taxonomy.judged():  # absence in a short window is not evidence against a certified mode
            if m.id in was_certified and m.status == ModeStatus.PROVISIONAL:
                m.status = ModeStatus.CERTIFIED
                self.taxonomy.record("certify", m.id, "kept certified: no contrary evidence in the online window")
                if m.id in report.provisional:
                    report.provisional.remove(m.id)
                report.certified.append(m.id)
        return report

    def cost(self) -> dict[str, Any]:
        seen, total = set(), {"calls": 0, "usd": 0.0, "by_model": {}}
        for llm in [self.llm, *self.annotators]:
            if id(llm.meter) in seen:
                continue
            seen.add(id(llm.meter))
            s = llm.meter.summary()
            total["calls"] += s["calls"]
            total["usd"] += s["usd"]
            total["by_model"][llm.name] = s
        total["usd"] = round(total["usd"], 6)
        return total
