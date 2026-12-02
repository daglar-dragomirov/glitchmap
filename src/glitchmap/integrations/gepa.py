"""GEPA integration: a `reflective_dataset_enricher` plus an outcome callback.

The hook `reflective_dataset_enricher` was added to gepa's `optimize` on main (commit 3d081d54, 2026-08-26); it is
not in the released gepa 0.1.4. The GEPA team's companion repository
(github.com/AndreiBerkeley/gepa-named-failure-modes) uses the same protocol, so both enrichers are drop-in
replacements for each other. Differences from theirs: contrast-aware judging of failed runs only, certified modes
only, one targeted plan per mutation instead of every finding, and the child's minibatch scores fed back into the
planner (`GlitchmapEnricher.callback()`, a gepa callback).

`segment_dspy_batch` turns the trajectories of gepa's DSPy adapter into the per-component `module_calls` shape both
enrichers understand.
"""

from __future__ import annotations

import hashlib
import random
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

from ..engine import Glitchmap
from ..feedback import finding_text
from ..types import Step, Trace

FAILURE_MODES_KEY = "failure_modes"
EARLIER_KEY = "earlier_example"
PLAN_KEY = "priority_fix"


def _text(v: Any, limit: int = 4000) -> str:
    try:
        items = dict(v).items()
        return "\n".join(f"{k}: {x}" for k, x in items)[:limit]
    except Exception:
        return str(v)[:limit]


def input_id(example: Any) -> str:
    try:
        inputs = example.inputs()
        body = _text(inputs, 10**6)
    except Exception:
        body = _text(example, 10**6)
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:12]


def segment_dspy_batch(
    eval_batch: Any, names: Mapping[tuple, str], feedback: Callable[[Any, Any], str] | None = None
) -> SimpleNamespace:
    """gepa DspyAdapter trajectories -> [{'instance_id', 'module_calls', 'inputs', 'output', 'feedback'}].

    `names` maps (input field names, output field names) of a predictor signature to its component name in the
    candidate (e.g. 'summarize1.predict'); the DSPy trace records predictor objects, not names.
    """
    out = []
    for i, tr in enumerate(getattr(eval_batch, "trajectories", None) or []):
        ex = tr.get("example") if isinstance(tr, Mapping) else getattr(tr, "example", None)
        pred = tr.get("prediction") if isinstance(tr, Mapping) else getattr(tr, "prediction", None)
        trace = (tr.get("trace") if isinstance(tr, Mapping) else getattr(tr, "trace", None)) or []
        calls = []
        for item in trace:
            p, inputs, outputs = item[0], item[1], item[2]
            sig = getattr(p, "signature", None)
            key = (tuple(getattr(sig, "input_fields", {}) or {}), tuple(getattr(sig, "output_fields", {}) or {}))
            calls.append(
                {"component": names.get(key, type(p).__name__), "prompt": _text(inputs), "output": _text(outputs)}
            )
        rec = {
            "instance_id": input_id(ex) if ex is not None else f"index-{i}",
            "module_calls": calls,
            "inputs": _text(ex.inputs()) if ex is not None and hasattr(ex, "inputs") else "",
            "output": _text(pred, 20000),
        }
        if feedback is not None and ex is not None:
            try:
                rec["feedback"] = feedback(ex, pred)
            except Exception:
                pass
        out.append(rec)
    return SimpleNamespace(
        trajectories=out,
        scores=list(getattr(eval_batch, "scores", None) or []),
        outputs=getattr(eval_batch, "outputs", None),
    )


def trajectory_to_trace(traj: Any, index: int, score: float | None, form: str = "pipeline") -> Trace:
    """Accepts the companion repo's shape: {'instance_id', 'module_calls': [{'component','prompt','output'}], ...}."""
    get = (lambda k, d=None: traj.get(k, d)) if isinstance(traj, Mapping) else (lambda k, d=None: getattr(traj, k, d))
    iid = str(get("instance_id") or get("id") or get("example_id") or f"index-{index}")
    steps = [
        Step(
            component=str(c.get("component", "?")),
            inputs=str(c.get("prompt", c.get("inputs", "")))[:3000],
            output=str(c.get("output", ""))[:3000],
            error=str(c.get("error", "") or ""),
        )
        for c in (get("module_calls") or [])
    ]
    meta = {"feedback": str(get("feedback"))} if get("feedback") else {}
    return Trace(
        trace_id=f"{iid}#{index}",
        input_key=iid,
        form=str(get("form") or form),
        inputs=str(get("inputs") or get("question") or "")[:3000],
        output=str(get("output") or get("final_output") or (steps[-1].output if steps else ""))[:3000],
        gold=(str(get("gold")) if get("gold") is not None else None),
        score=score,
        steps=steps,
        meta=meta,
    )


class GlitchmapEnricher:
    def __init__(
        self,
        engine: Glitchmap,
        *,
        observe: bool = True,
        log: Callable[[str], None] = print,
        preprocess: Callable[[Any], Any] | None = None,
        certify_every: int = 0,
        certify_window: int = 60,
        evidence_bank: int = 0,
        bank_policy: str = "mode",
        inject: bool = True,
        seed: int = 0,
        include_provisional: bool = False,
    ) -> None:
        """`observe` turns uncovered findings into candidate modes and retires silent ones. `certify_every` > 0 makes
        that online loop complete: after that many new minibatch runs, pending candidates are certified on the last
        `certify_window` runs (unique ids per call, so the same input under two candidates counts twice).

        `evidence_bank` > 0 gives the reflection evidence beyond its minibatch: earlier failed examples are kept per
        component, and up to that many are appended to the component's reflective dataset. `bank_policy` "mode"
        appends only earlier examples where the planned mode fired (nothing when no mode is planned); "random" appends
        any earlier failures (the control for "more examples"). `inject` False keeps the failure-mode and plan texts
        out of the dataset (with "random", a plain-reflection arm that only sees more examples)."""
        if bank_policy not in ("mode", "random"):
            raise ValueError(f"bank_policy must be 'mode' or 'random', not {bank_policy!r}")
        self.engine = engine
        self.evidence_bank = evidence_bank
        self.bank_policy = bank_policy
        self.inject = inject
        self.include_provisional = include_provisional  # also name provisional modes (an ablation of the gate)
        self.bank: list[dict[str, Any]] = []
        self.bank_rng = random.Random(seed)
        self._cache: tuple[Any, list[Trace], list] | None = None
        self.observe = observe
        self.certify_every = certify_every
        self.recent: deque[Trace] = deque(maxlen=certify_window)
        self.since_cert = 0
        self.recerts: list[dict] = []
        self.log = log
        self.preprocess = preprocess
        self.last_plan = None
        self.last_diagnoses: list = []
        self.pending: tuple | None = None  # (plan, parent scores by input key, ordered keys)
        self.plans: list[dict] = []
        self.calls = 0

    def __call__(
        self,
        *,
        candidate: dict[str, str],
        eval_batch: Any,
        components_to_update: list[str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        self.calls += 1
        try:
            cached = self._diagnosed(eval_batch)
            if cached is None:
                return reflective_dataset
            traces, diags = cached
            plan = self.engine.plan(traces, diags, components_to_update)
            if self.observe:
                changed = self.engine.observe(traces, diags)
                if changed:
                    self.log(f"[glitchmap] online: {changed}")
                if self.certify_every > 0:
                    self.recent.extend(t.model_copy(update={"trace_id": f"{t.trace_id}@{self.calls}"}) for t in traces)
                    self.since_cert += len(traces)
                    if self.since_cert >= self.certify_every and self.engine.needs_certification():
                        rep = self.engine.recertify(list(self.recent))
                        if rep is not None:
                            self.since_cert = 0
                            self.recerts.append(
                                {
                                    "call": self.calls,
                                    "n": len(self.recent),
                                    "certified": rep.certified,
                                    "provisional": rep.provisional,
                                    "retired": rep.retired,
                                }
                            )
                            self.log(f"[glitchmap] recertified on {len(self.recent)} runs: certified={rep.certified}")
        except Exception as e:  # never cost the optimizer its run
            self.log(f"[glitchmap] diagnosis failed: {type(e).__name__}: {e}")
            return reflective_dataset
        self.last_plan, self.last_diagnoses = plan, diags
        keys = [t.input_key for t in traces]
        self.pending = (plan, {t.input_key: (t.score or 0.0) for t in traces}, keys)
        self.plans.append(
            {
                "mode": plan.mode_id,
                "component": plan.component,
                "eg": round(plan.expected_gain, 5),
                "judged": sum(1 for d in diags if not d.skipped),
            }
        )
        tax = self.engine.taxonomy
        out: dict[str, list[dict[str, Any]]] = {}
        allowed = ("certified", "provisional") if self.include_provisional else ("certified",)
        certified = {m.id for m in tax.modes if m.status in allowed}
        for comp, examples in reflective_dataset.items():
            examples = [dict(e) for e in examples]
            originals = [dict(e) for e in examples]
            aligned = len(examples) == len(diags)
            if aligned and self.inject:
                for ex, d in zip(examples, diags, strict=True):
                    fs = [f for f in d.findings if f.component in (comp, None) and f.mode_id in certified]
                    if fs:
                        ex[FAILURE_MODES_KEY] = [finding_text(f, tax.get(f.mode_id)) for f in fs]
            if self.inject and plan.mode_id is not None and plan.component in (comp, None) and examples:
                examples[0][PLAN_KEY] = plan.feedback
            if self.evidence_bank > 0:
                examples.extend(self._from_bank(comp, plan))
                if aligned:
                    for ex, d, t in zip(originals, diags, traces, strict=True):
                        if t.score is not None and t.score < self.engine.cfg.pass_threshold:
                            self.bank.append(
                                {"comp": comp, "example": ex, "modes": set(d.mode_ids()), "call": self.calls}
                            )
            out[comp] = examples
        if self.plans:
            self.plans[-1]["bank_added"] = sum(len(v) for v in out.values()) - sum(
                len(v) for v in reflective_dataset.values()
            )
        return out

    def _diagnosed(self, eval_batch: Any) -> tuple[list[Trace], list] | None:
        """Traces and diagnoses of a minibatch, computed once per batch object (choose_component and the enrichment
        of the same mutation share one judge pass)."""
        if self._cache is not None and self._cache[0] is eval_batch:
            return self._cache[1], self._cache[2]
        batch = self.preprocess(eval_batch) if self.preprocess else eval_batch
        trajs = list(getattr(batch, "trajectories", None) or [])
        scores = list(getattr(batch, "scores", None) or [None] * len(trajs))
        if not trajs:
            return None
        traces = [trajectory_to_trace(tr, i, s) for i, (tr, s) in enumerate(zip(trajs, scores, strict=False))]
        diags = self.engine.diagnose(traces)
        self._cache = (eval_batch, traces, diags)
        return traces, diags

    def choose_component(self, eval_batch: Any, components: list[str]) -> str | None:
        """The component a targeted mutation should rewrite: the planned mode's component among `components`, or None
        (no mode planned, or the mode is not tied to one of them) so the caller keeps its own choice."""
        try:
            got = self._diagnosed(eval_batch)
            if got is None:
                return None
            plan = self.engine.plan(got[0], got[1], components)
        except Exception as e:
            self.log(f"[glitchmap] choose_component failed: {type(e).__name__}: {e}")
            return None
        return plan.component if plan.mode_id is not None and plan.component in components else None

    def _from_bank(self, comp: str, plan: Any) -> list[dict[str, Any]]:
        """Earlier failed examples of this component (never from the current call), per `bank_policy`."""
        pool = [b for b in self.bank if b["comp"] == comp and b["call"] != self.calls]
        if self.bank_policy == "mode":
            if plan.mode_id is None or plan.component not in (comp, None):
                return []
            pool = [b for b in pool if plan.mode_id in b["modes"]]
        picked = self.bank_rng.sample(pool, min(self.evidence_bank, len(pool)))
        out = []
        for b in picked:
            ex = dict(b["example"])
            note = "An earlier failed run of this step, from another minibatch"
            if self.bank_policy == "mode" and self.inject:
                mode = self.engine.taxonomy.get(plan.mode_id)
                note += f", with the same failure mode ({plan.mode_id} {mode.name if mode else ''})"
            ex[EARLIER_KEY] = note + "."
            out.append(ex)
        return out

    def record_child(self, child_scores: Sequence[float]) -> None:
        """Feed the child's scores on the same minibatch (same order) back to the planner."""
        if self.pending is None:
            return
        plan, parent, keys = self.pending
        if len(child_scores) != len(keys):
            return
        self.pending = None
        child = {k: float(s or 0.0) for k, s in zip(keys, child_scores, strict=True)}
        try:
            v = self.engine.record_outcome(plan, parent, child)
            self.plans[-1]["verdict"] = v.verdict
            self.plans[-1]["delta"] = round(sum(child.values()) - sum(parent.values()), 4)
        except Exception as e:
            self.log(f"[glitchmap] outcome failed: {type(e).__name__}: {e}")

    def callback(self) -> Any:
        """A gepa callback: a minibatch evaluation with candidate_idx None (not yet in the pool) is the child's."""
        enricher = self

        class _Outcome:
            def on_evaluation_end(self, event: Mapping[str, Any]) -> None:
                if (
                    enricher.pending is not None
                    and event.get("candidate_idx") is None
                    and not event.get("is_seed_candidate")
                ):
                    enricher.record_child(list(event.get("scores") or []))

        return _Outcome()
