"""Data model. Everything is a pydantic model so it round-trips through JSON unchanged."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Step(BaseModel):
    """One call inside a program run: a DSPy predictor, a tool call, an agent turn."""

    component: str  # name of the component in the program (predictor name, tool name)
    role: str = ""  # canonical role (see roles.py); filled automatically when empty
    inputs: str = ""
    output: str = ""
    error: str = ""


class Trace(BaseModel):
    """One execution of one program form on one input."""

    trace_id: str
    input_key: str  # identifies the input; traces with the same key are contrastable
    task: str = "default"
    form: str = "pipeline"  # pipeline / agent / assembled / any label
    candidate: str = ""  # which candidate program produced it
    inputs: str = ""
    output: str = ""
    gold: str | None = None
    score: float | None = None  # metric in [0, 1]; None when unknown
    steps: list[Step] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    def failed(self, threshold: float = 1.0) -> bool:
        return self.score is not None and self.score < threshold

    def render(self, max_chars: int = 6000) -> str:
        """Plain-text view used in prompts. Keeps the head and tail when long."""
        parts = [f"[INPUT]\n{self.inputs}"]
        for i, s in enumerate(self.steps):
            head = f"[STEP {i} | component={s.component} | role={s.role or '?'}]"
            body = f"in: {s.inputs}\nout: {s.output}"
            if s.error:
                body += f"\nERROR: {s.error}"
            parts.append(f"{head}\n{body}")
        parts.append(f"[FINAL OUTPUT]\n{self.output}")
        text = "\n\n".join(parts)
        if len(text) <= max_chars:
            return text
        keep = max_chars // 2
        return text[:keep] + "\n...[truncated]...\n" + text[-keep:]


class Axis(StrEnum):
    SYSTEM = "system"  # any program: empty output, truncation, format
    ROLE = "role"  # tied to a canonical role (retrieve, draft, check, ...)
    DOMAIN = "domain"  # needs task knowledge


class ModeStatus(StrEnum):
    CANDIDATE = "candidate"  # proposed, not yet measured
    PROVISIONAL = "provisional"  # measured, not (yet) certified
    CERTIFIED = "certified"  # passed the certification test
    RETIRED = "retired"  # no longer observed or never discriminative


class ModeStats(BaseModel):
    """Measured properties of one failure mode. All intervals are 95 %."""

    n_failed: int = 0  # failed traces annotated
    n_passed: int = 0  # passed traces annotated
    fired_failed: int = 0
    fired_passed: int = 0
    prevalence: float = 0.0  # P(fires | failed)
    prevalence_ci: tuple[float, float] = (0.0, 1.0)
    lift: float = 0.0  # P(fires | failed) - P(fires | passed)
    lift_ci: tuple[float, float] = (-1.0, 1.0)
    kappa: float | None = None  # per-mode Fleiss kappa across annotators
    kappa_ci: tuple[float, float] | None = None
    by_form: dict[str, float] = Field(default_factory=dict)  # prevalence among failures per form
    fix_successes: float = 0.0  # Beta posterior on "a targeted mutation fixes it"
    fix_failures: float = 0.0


class FailureMode(BaseModel):
    id: str
    name: str
    definition: str
    check: str  # a yes/no question answerable from the trace alone
    axis: Axis = Axis.ROLE
    roles: list[str] = Field(default_factory=list)  # canonical roles it attaches to; [] = any
    forms: list[str] = Field(default_factory=list)  # forms it was observed in
    tasks: list[str] = Field(default_factory=list)
    not_when: str = ""
    examples: list[str] = Field(default_factory=list)  # verbatim evidence from traces
    repair_hint: str = ""
    status: ModeStatus = ModeStatus.CANDIDATE
    stats: ModeStats = Field(default_factory=ModeStats)
    origin: str = ""  # induced / seed / online / transferred
    version_added: int = 0


class Finding(BaseModel):
    """One occurrence of one failure mode in one trace."""

    mode_id: str
    component: str | None = None  # None = not attributable to one component
    evidence: str = ""  # verbatim quote, verified against the trace
    contrast: str = ""  # what the correct run did at the same point, when known
    confidence: float = 0.5
    source: str = "judge"  # judge / signal


class Uncovered(BaseModel):
    """A failure the judge saw that no mode in the taxonomy covers."""

    description: str
    evidence: str = ""
    component: str | None = None


class Diagnosis(BaseModel):
    trace_id: str
    taxonomy_version: int
    findings: list[Finding] = Field(default_factory=list)
    uncovered: list[Uncovered] = Field(default_factory=list)
    none_apply: bool = False
    skipped: str = ""  # why no LLM call was made (triage), empty when judged
    annotator: str = "judge"
    cost_usd: float = 0.0

    def mode_ids(self) -> set[str]:
        return {f.mode_id for f in self.findings}


class ContrastPair(BaseModel):
    """A failed run and a correct output on the same input."""

    input_key: str
    failed: Trace
    reference: str  # correct output (another run's, or the gold answer)
    reference_kind: str  # "run" or "gold"
    divergent_step: int | None = None  # first step where the failed run departs from the correct run
    failed_span: str = ""
    reference_span: str = ""


class MutationPlan(BaseModel):
    """What the next reflective mutation should fix, and why this one."""

    mode_id: str | None  # None = the plain-reflection arm (no diagnosis injected)
    component: str | None
    expected_gain: float
    rationale: str
    feedback: str  # text to append to the reflection prompt
    target_items: list[str] = Field(default_factory=list)  # input keys where the mode fired


class CausalVerdict(BaseModel):
    """Did a mutation aimed at one mode actually help where that mode fired?"""

    mode_id: str | None
    n_targeted: int
    n_other: int
    targeted_delta: float  # mean score change on items where the mode fired
    targeted_ci: tuple[float, float]
    other_delta: float
    other_ci: tuple[float, float]
    did: float  # difference in differences
    did_ci: tuple[float, float]
    mode_rate_before: float | None = None
    mode_rate_after: float | None = None
    verdict: str  # fixed / harm / no_effect / inconclusive
