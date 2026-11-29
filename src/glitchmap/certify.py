"""Certification: a mode drives mutations only after it is shown reliable AND discriminative.

Per mode, on a certification set of failed and passing runs, annotated blind (no score, no contrast) by several
independent annotators:
  * reliability     per-mode Fleiss kappa with a bootstrap CI (AdaMAST: one macro kappa over "used" codes)
  * discrimination  lift = P(fires | failed) - P(fires | passed), Newcombe CI; a mode that fires as often on
                    correct runs is not a failure mode (AdaMAST never checks this)
  * prevalence      P(fires | failed), Wilson CI, overall and per form
Decisions use interval bounds. Coverage = share of failed runs with at least one certified mode, Wilson CI.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from pydantic import BaseModel

from . import signals
from .errors import ConfigError
from .judge import Judge
from .llm import LLM
from .prompts import REFINE_SYSTEM
from .stats import bootstrap_kappa_ci, fleiss_kappa_binary, newcombe_diff_ci, wilson_ci
from .taxonomy import Taxonomy
from .types import Diagnosis, ModeStatus, Trace


@dataclass
class CertConfig:
    kappa_floor: float = 0.40  # lower CI bound of per-mode kappa ("moderate" agreement)
    kappa_point_fallback: float = 0.60  # used when the CI is undefined (few subjects)
    min_support: int = 2  # failed runs where the majority says the mode fires
    retire_below: float = 0.05  # retire if the prevalence upper bound is below this ...
    retire_min_failed: int = 30  # ... once at least this many failed runs were annotated
    pass_threshold: float = 1.0
    n_boot: int = 1000


class _Refined(BaseModel):
    definition: str
    check: str
    not_when: str = ""


@dataclass
class CertReport:
    version: int
    n_failed: int
    n_passed: int
    coverage: float
    coverage_ci: tuple[float, float]
    per_mode: dict[str, dict] = field(default_factory=dict)
    certified: list[str] = field(default_factory=list)
    provisional: list[str] = field(default_factory=list)
    retired: list[str] = field(default_factory=list)
    macro_kappa_used: float | None = None  # AdaMAST's statistic, reported for comparison only

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class Certifier:
    def __init__(self, annotators: list[LLM], config: CertConfig | None = None, max_workers: int = 8) -> None:
        if len(annotators) < 2:
            raise ConfigError("certification needs at least two annotators")
        self.annotators = annotators
        self.cfg = config or CertConfig()
        self.max_workers = max_workers

    def annotate(self, taxonomy: Taxonomy, traces: list[Trace]) -> list[list[Diagnosis]]:
        """One blind diagnosis list per annotator. Annotators differ by model and/or reading style."""
        out = []
        for i, llm in enumerate(self.annotators):
            judge = Judge(llm, taxonomy, style=i, max_workers=self.max_workers, temperature=0.0 if i == 0 else 0.3)
            out.append(judge.judge_many(traces))
        return out

    def measure(self, taxonomy: Taxonomy, traces: list[Trace], annotations: list[list[Diagnosis]]) -> CertReport:
        cfg = self.cfg
        by_ann = [{d.trace_id: d.mode_ids() for d in ann} for ann in annotations]
        m = len(by_ann)
        failed = [t for t in traces if t.failed(cfg.pass_threshold)]
        passed = [t for t in traces if t.score is not None and not t.failed(cfg.pass_threshold)]
        report = CertReport(
            version=taxonomy.version, n_failed=len(failed), n_passed=len(passed), coverage=0.0, coverage_ci=(0.0, 1.0)
        )
        majority: dict[str, set[str]] = defaultdict(set)
        used_kappas = []
        for mode in taxonomy.judged():
            rows = [[1 if mode.id in a.get(t.trace_id, set()) else 0 for a in by_ann] for t in traces]
            maj = {t.trace_id for t, r in zip(traces, rows, strict=True) if sum(r) * 2 > m}
            for tid in maj:
                majority[tid].add(mode.id)
            kappa = fleiss_kappa_binary(rows)
            kci = bootstrap_kappa_ci(rows, n_boot=cfg.n_boot) if kappa is not None else None
            ff = sum(1 for t in failed if t.trace_id in maj)
            fp = sum(1 for t in passed if t.trace_id in maj)
            s = mode.stats
            s.n_failed, s.n_passed, s.fired_failed, s.fired_passed = len(failed), len(passed), ff, fp
            s.prevalence = ff / len(failed) if failed else 0.0
            s.prevalence_ci = wilson_ci(ff, len(failed))
            s.lift = s.prevalence - (fp / len(passed) if passed else 0.0)
            s.lift_ci = newcombe_diff_ci(ff, len(failed), fp, len(passed)) if passed else (-1.0, 1.0)
            s.kappa, s.kappa_ci = kappa, kci
            forms = sorted({t.form for t in failed})
            s.by_form = {
                f: sum(1 for t in failed if t.form == f and t.trace_id in maj)
                / max(1, sum(1 for t in failed if t.form == f))
                for f in forms
            }
            if any(sum(r) > 0 for r in rows) and kappa is not None:
                used_kappas.append(kappa)
            reliable = (kci is not None and kci[0] >= cfg.kappa_floor) or (
                kci is None and kappa is not None and kappa >= cfg.kappa_point_fallback
            )
            discriminative = (not passed) or s.lift_ci[0] > 0
            supported = ff >= cfg.min_support
            if reliable and discriminative and supported:
                status = ModeStatus.CERTIFIED
            elif (passed and s.lift_ci[1] < 0) or (
                len(failed) >= cfg.retire_min_failed and s.prevalence_ci[1] < cfg.retire_below
            ):
                status = ModeStatus.RETIRED
            else:
                status = ModeStatus.PROVISIONAL
            if status == ModeStatus.RETIRED:
                taxonomy.retire(
                    mode.id, f"certification v{taxonomy.version}: lift_ci={s.lift_ci}, prev_ci={s.prevalence_ci}"
                )
                report.retired.append(mode.id)
            else:
                if mode.status != status:
                    taxonomy.record("certify", mode.id, f"{mode.status} -> {status}")
                mode.status = status
                (report.certified if status == ModeStatus.CERTIFIED else report.provisional).append(mode.id)
            report.per_mode[mode.id] = {
                "name": mode.name,
                "status": str(mode.status),
                "kappa": kappa,
                "kappa_ci": kci,
                "prevalence": s.prevalence,
                "prevalence_ci": s.prevalence_ci,
                "lift": s.lift,
                "lift_ci": s.lift_ci,
                "fired_failed": ff,
                "fired_passed": fp,
                "by_form": s.by_form,
            }
        # Deterministic signals are certified by the same discrimination test (kappa is 1 by construction): a signal
        # that fires as often on passing runs (e.g. "truncated" on outputs that are long lists) is not a failure mode.
        sig_fired: dict[str, set[str]] = defaultdict(set)
        for t in traces:
            for f in signals.detect(t):
                sig_fired[f.mode_id].add(t.trace_id)
        for mode in [m for m in taxonomy.active() if m.origin == "signal"]:
            hit = sig_fired.get(mode.id, set())
            ff = sum(1 for t in failed if t.trace_id in hit)
            fp = sum(1 for t in passed if t.trace_id in hit)
            s = mode.stats
            s.n_failed, s.n_passed, s.fired_failed, s.fired_passed = len(failed), len(passed), ff, fp
            s.prevalence = ff / len(failed) if failed else 0.0
            s.prevalence_ci = wilson_ci(ff, len(failed))
            s.lift = s.prevalence - (fp / len(passed) if passed else 0.0)
            s.lift_ci = newcombe_diff_ci(ff, len(failed), fp, len(passed)) if passed else (-1.0, 1.0)
            ok = ff >= cfg.min_support and ((not passed) or s.lift_ci[0] > 0)
            status = ModeStatus.CERTIFIED if ok else ModeStatus.PROVISIONAL
            if mode.status != status:
                taxonomy.record("certify", mode.id, f"{mode.status} -> {status} (signal)")
            mode.status = status
            if ok:
                report.certified.append(mode.id)
            if ff or fp:
                report.per_mode[mode.id] = {
                    "name": mode.name,
                    "status": str(status),
                    "lift": s.lift,
                    "lift_ci": s.lift_ci,
                    "fired_failed": ff,
                    "fired_passed": fp,
                }
        cert = set(report.certified)
        covered = sum(
            1
            for t in failed
            if (majority[t.trace_id] & cert) or any(t.trace_id in sig_fired.get(m, set()) for m in cert)
        )
        report.coverage = covered / len(failed) if failed else 0.0
        report.coverage_ci = wilson_ci(covered, len(failed))
        report.macro_kappa_used = sum(used_kappas) / len(used_kappas) if used_kappas else None
        taxonomy.certification = {k: v for k, v in report.as_dict().items() if k != "per_mode"}
        taxonomy.certification["per_mode"] = report.per_mode
        return report

    def refine(
        self, taxonomy: Taxonomy, traces: list[Trace], annotations: list[list[Diagnosis]], llm: LLM, max_modes: int = 4
    ) -> list[str]:
        """Rewrite provisional modes that annotators split on. Returns the ids changed (status -> candidate)."""
        by_ann = [{d.trace_id: d for d in ann} for ann in annotations]
        changed = []
        targets = [m for m in taxonomy.judged() if m.status == ModeStatus.PROVISIONAL and m.stats.fired_failed > 0]
        targets.sort(key=lambda m: m.stats.kappa if m.stats.kappa is not None else -1)
        for mode in targets[:max_modes]:
            splits = []
            for t in traces:
                votes = [mode.id in a[t.trace_id].mode_ids() for a in by_ann if t.trace_id in a]
                if any(votes) and not all(votes):
                    ev = [
                        f.evidence
                        for a in by_ann
                        if t.trace_id in a
                        for f in a[t.trace_id].findings
                        if f.mode_id == mode.id
                    ]
                    splits.append(
                        f"- run {t.trace_id}: {sum(votes)}/{len(votes)} said yes; cited: {ev[:2]}\n"
                        f"  output: {t.output[:300]}"
                    )
            if not splits:
                continue
            user = (
                f"MODE {mode.id}: {mode.name}\ndefinition: {mode.definition}\ncheck: {mode.check}\n"
                f"not_when: {mode.not_when}\n\nDISAGREEMENTS:\n" + "\n".join(splits[:8])
            )
            try:
                r = llm.json(REFINE_SYSTEM, user, _Refined, tag="refine")
            except Exception:
                continue
            mode.definition, mode.check, mode.not_when = r.definition, r.check, r.not_when
            mode.status = ModeStatus.CANDIDATE
            changed.append(mode.id)
        if changed:
            taxonomy.bump()
            for mid in changed:
                taxonomy.record("refine", mid, "rewritten after annotator disagreement")
        return changed
