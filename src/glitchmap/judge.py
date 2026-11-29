"""The judge: diagnose runs against the taxonomy, with verified evidence, optional contrast and a cheap triage."""

from __future__ import annotations

import difflib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from . import signals
from .llm import LLM
from .prompts import ANNOTATOR_STYLES, JUDGE_CONTRAST_NOTE, JUDGE_SYSTEM
from .taxonomy import Taxonomy
from .types import ContrastPair, Diagnosis, Finding, Trace, Uncovered


class _JFinding(BaseModel):
    mode_id: str
    component: str | None = None
    evidence: str = ""
    confidence: float = 0.5


class _JUncovered(BaseModel):
    description: str
    evidence: str = ""
    component: str | None = None


class JudgeOut(BaseModel):
    findings: list[_JFinding] = Field(default_factory=list)
    uncovered: list[_JUncovered] = Field(default_factory=list)
    none_apply: bool = False


def _norm(s: str) -> str:
    return " ".join((s or "").lower().replace("“", '"').replace("”", '"').replace("’", "'").split()).strip(" \"'«»")


def verify_evidence(quote: str, text: str, min_ratio: float = 0.85) -> bool:
    """A quote counts only if it occurs in the run (exactly after normalization, or as one near-exact block)."""
    q, t = _norm(quote), _norm(text)
    if len(q) < 3:
        return False
    if q in t:
        return True
    m = difflib.SequenceMatcher(a=q, b=t, autojunk=False).find_longest_match(0, len(q), 0, len(t))
    return m.size >= min_ratio * len(q)


@dataclass
class Triage:
    """Which runs get an LLM diagnosis.

    policy:
      "all"          every run (what AdaMAST's selection judge does)
      "failures"     only runs below the pass threshold, and only if signals do not already explain them
      "disagreement" label-free: only inputs where runs (forms / candidates / samples) disagree on the output
    audit_passed: fraction of passing runs judged anyway (needed to measure a mode's lift; keeps the judge honest)
    """

    policy: str = "failures"
    pass_threshold: float = 1.0
    audit_passed: float = 0.0
    max_judged: int | None = None
    seed: int = 0
    signal_ids: set[str] | None = None  # signals trusted to explain a failure (certified ones); None = all

    def select(self, traces: list[Trace]) -> dict[str, str]:
        """trace_id -> reason it is skipped ('' = judge it)."""
        import random

        rng = random.Random(self.seed)
        reasons: dict[str, str] = {}
        outputs: dict[str, set[str]] = {}
        for t in traces:
            outputs.setdefault(t.input_key, set()).add(_norm(t.output))
        for t in traces:
            if self.policy == "all":
                reasons[t.trace_id] = ""
            elif self.policy == "disagreement":
                reasons[t.trace_id] = "" if len(outputs[t.input_key]) > 1 else "agreement"
            else:
                if t.score is not None and t.score >= self.pass_threshold:
                    reasons[t.trace_id] = "" if rng.random() < self.audit_passed else "passed"
                elif any(self.signal_ids is None or f.mode_id in self.signal_ids for f in signals.detect(t)):
                    reasons[t.trace_id] = "signal"
                else:
                    reasons[t.trace_id] = ""
        if self.max_judged is not None:
            chosen = [k for k, v in reasons.items() if not v]
            rng.shuffle(chosen)
            for k in chosen[self.max_judged :]:
                reasons[k] = "budget"
        return reasons


@dataclass
class Judge:
    llm: LLM
    taxonomy: Taxonomy
    max_trace_chars: int = 6000
    max_workers: int = 8
    style: int | None = None  # annotator style index (certification uses several)
    temperature: float = 0.0
    stats: dict[str, int] = field(default_factory=lambda: {"rejected_evidence": 0, "unknown_mode": 0})

    def _user(self, trace: Trace, pair: ContrastPair | None) -> str:
        parts = [f"CATALOG (taxonomy v{self.taxonomy.version}):\n{self.taxonomy.catalog()}"]
        if self.style is not None:
            parts.append("READING STYLE: " + ANNOTATOR_STYLES[self.style % len(ANNOTATOR_STYLES)])
        parts.append("RUN:\n" + trace.render(self.max_trace_chars))
        if pair is not None:
            parts.append(JUDGE_CONTRAST_NOTE)
            parts.append(f"CORRECT OUTPUT ({pair.reference_kind}):\n{pair.reference[:1500]}")
            parts.append(f"DIFFERENCE: run «{pair.failed_span}» vs correct «{pair.reference_span}»")
        return "\n\n".join(parts)

    def prompt(self, trace: Trace, pair: ContrastPair | None = None) -> tuple[str, str]:
        """(system, user) for one diagnosis; the reply must validate as JudgeOut."""
        return JUDGE_SYSTEM, self._user(trace, pair)

    def postprocess(
        self, trace: Trace, out: JudgeOut, pair: ContrastPair | None = None, annotator: str = "judge", cost: float = 0.0
    ) -> Diagnosis:
        """Validate a JudgeOut against the taxonomy and the run: unknown modes and unverifiable quotes are dropped."""
        sig = signals.detect(trace)
        full = trace.render(10**9)
        valid = {m.id for m in self.taxonomy.judged()}
        components = {s.component for s in trace.steps}
        findings = list(sig)
        for f in out.findings:
            if f.mode_id not in valid:
                self.stats["unknown_mode"] += 1
                continue
            if not verify_evidence(f.evidence, full):
                self.stats["rejected_evidence"] += 1
                continue
            comp = f.component if f.component in components else None
            findings.append(
                Finding(
                    mode_id=f.mode_id,
                    component=comp,
                    evidence=f.evidence,
                    contrast=pair.reference_span if pair else "",
                    confidence=max(0.0, min(1.0, f.confidence)),
                )
            )
        unc = [
            Uncovered(
                description=u.description,
                evidence=u.evidence,
                component=u.component if u.component in components else None,
            )
            for u in out.uncovered
            if u.description.strip()
        ]
        seen, dedup = set(), []
        for f in findings:  # one finding per (mode, component)
            if (f.mode_id, f.component) not in seen:
                seen.add((f.mode_id, f.component))
                dedup.append(f)
        return Diagnosis(
            trace_id=trace.trace_id,
            taxonomy_version=self.taxonomy.version,
            findings=dedup,
            uncovered=unc,
            none_apply=not dedup and not unc,
            annotator=annotator,
            cost_usd=cost,
        )

    def judge_one(self, trace: Trace, pair: ContrastPair | None = None) -> Diagnosis:
        if not self.taxonomy.judged():
            sig = signals.detect(trace)
            return Diagnosis(
                trace_id=trace.trace_id,
                taxonomy_version=self.taxonomy.version,
                findings=sig,
                none_apply=not sig,
                skipped="empty catalog",
                annotator=self.llm.name,
            )
        before = self.llm.meter.usd
        system, user = self.prompt(trace, pair)
        out = self.llm.json(system, user, JudgeOut, tag="judge", temperature=self.temperature)
        return self.postprocess(trace, out, pair, annotator=self.llm.name, cost=self.llm.meter.usd - before)

    def judge_many(
        self, traces: list[Trace], pairs: dict[str, ContrastPair] | None = None, triage: Triage | None = None
    ) -> list[Diagnosis]:
        """Diagnose many runs in parallel. `pairs` maps trace_id -> contrast pair (contrast mode)."""
        pairs = pairs or {}
        skip = triage.select(traces) if triage else {t.trace_id: "" for t in traces}

        def one(t: Trace) -> Diagnosis:
            if skip.get(t.trace_id):
                sig = signals.detect(t)
                return Diagnosis(
                    trace_id=t.trace_id,
                    taxonomy_version=self.taxonomy.version,
                    findings=sig,
                    none_apply=not sig,
                    skipped=skip[t.trace_id],
                    annotator="triage",
                )
            try:
                return self.judge_one(t, pairs.get(t.trace_id))
            except Exception as e:  # fail soft: a lost diagnosis never costs the optimizer run
                return Diagnosis(
                    trace_id=t.trace_id,
                    taxonomy_version=self.taxonomy.version,
                    findings=signals.detect(t),
                    skipped=f"error: {type(e).__name__}",
                    annotator=self.llm.name,
                )

        with ThreadPoolExecutor(self.max_workers) as ex:
            return list(ex.map(one, traces))
