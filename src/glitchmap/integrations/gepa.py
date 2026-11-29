"""GEPA integration: a `reflective_dataset_enricher`.

Same call protocol as the enricher hook proposed by the GEPA team's companion repository
(github.com/AndreiBerkeley/gepa-named-failure-modes, a patch to gepa); it is not in released gepa. RIDER-4D's own
loop calls the same object directly. Differences from that enricher: contrast-aware judging, certified modes only,
one targeted plan per mutation instead of every finding, and a fail-soft path that returns the dataset unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..engine import Glitchmap
from ..feedback import finding_text
from ..types import Step, Trace

FAILURE_MODES_KEY = "failure_modes"
PLAN_KEY = "priority_fix"


def trajectory_to_trace(traj: Any, index: int, score: float | None, form: str = "pipeline") -> Trace:
    """Accepts the companion repo's shape: {'instance_id', 'module_calls': [{'component','prompt','output'}], ...}."""
    get = (lambda k, d=None: traj.get(k, d)) if isinstance(traj, Mapping) else (lambda k, d=None: getattr(traj, k, d))
    iid = str(get("instance_id") or get("id") or get("example_id") or f"index-{index}")
    steps = [
        Step(component=str(c.get("component", "?")), inputs=str(c.get("prompt", c.get("inputs", "")))[:3000],
             output=str(c.get("output", ""))[:3000], error=str(c.get("error", "") or ""))
        for c in (get("module_calls") or [])
    ]
    return Trace(trace_id=f"{iid}#{index}", input_key=iid, form=str(get("form") or form),
                 inputs=str(get("inputs") or get("question") or "")[:3000],
                 output=str(get("output") or get("final_output") or (steps[-1].output if steps else ""))[:3000],
                 gold=(str(get("gold")) if get("gold") is not None else None), score=score, steps=steps)


class GlitchmapEnricher:
    def __init__(self, engine: Glitchmap, *, observe: bool = True, log: Callable[[str], None] = print) -> None:
        self.engine = engine
        self.observe = observe
        self.log = log
        self.last_plan = None
        self.last_diagnoses: list = []

    def __call__(
        self,
        *,
        candidate: dict[str, str],
        eval_batch: Any,
        components_to_update: list[str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        trajs = list(getattr(eval_batch, "trajectories", None) or [])
        scores = list(getattr(eval_batch, "scores", None) or [None] * len(trajs))
        if not trajs:
            return reflective_dataset
        try:
            traces = [trajectory_to_trace(tr, i, s) for i, (tr, s) in enumerate(zip(trajs, scores, strict=False))]
            diags = self.engine.diagnose(traces)
            plan = self.engine.plan(traces, diags, components_to_update)
            if self.observe:
                self.engine.observe(traces, diags)
        except Exception as e:  # never cost the optimizer its run
            self.log(f"[glitchmap] diagnosis failed: {type(e).__name__}: {e}")
            return reflective_dataset
        self.last_plan, self.last_diagnoses = plan, diags
        tax = self.engine.taxonomy
        out: dict[str, list[dict[str, Any]]] = {}
        for comp, examples in reflective_dataset.items():
            examples = [dict(e) for e in examples]
            if len(examples) == len(diags):
                for ex, d in zip(examples, diags, strict=True):
                    fs = [f for f in d.findings if f.component in (comp, None)
                          and (tax.get(f.mode_id) is not None and tax.get(f.mode_id).status in ("certified",))]
                    if fs:
                        ex[FAILURE_MODES_KEY] = [finding_text(f, tax.get(f.mode_id)) for f in fs]
            if plan.mode_id is not None and plan.component in (comp, None) and examples:
                examples[0][PLAN_KEY] = plan.feedback
            out[comp] = examples
        return out
