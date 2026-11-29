"""DSPy integration.

* `trace_from_dspy` converts one DSPy execution (example, prediction, dspy trace) into a glitchmap Trace.
* `DiagnosticFeedback` wraps a metric into the feedback metric stock `dspy.GEPA` accepts
  (`metric(gold, pred, trace, pred_name, pred_trace) -> dspy.Prediction(score, feedback)`): the feedback gets the
  current targeted plan when the predictor being revised is the plan's component. No patch to dspy or gepa.

dspy is imported lazily so the core package does not depend on it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..engine import Glitchmap
from ..types import Step, Trace


def _fmt(d: Any, limit: int = 2000) -> str:
    try:
        items = dict(d).items()
    except Exception:
        return str(d)[:limit]
    return "\n".join(f"{k}: {v}" for k, v in items)[:limit]


def trace_from_dspy(
    example: Any,
    prediction: Any,
    dspy_trace: list | None,
    *,
    score: float | None,
    names: dict[int, str] | None = None,
    form: str = "pipeline",
    candidate: str = "",
    input_key: str | None = None,
    output_field: str | None = None,
) -> Trace:
    """`names` maps id(predictor) -> its name in the program (from program.named_predictors())."""
    names = names or {}
    steps = []
    for item in dspy_trace or []:
        pred, inputs, outputs = item[0], item[1], item[2]
        comp = names.get(id(pred)) or getattr(getattr(pred, "signature", None), "__name__", type(pred).__name__)
        steps.append(Step(component=comp, inputs=_fmt(inputs), output=_fmt(outputs)))
    inputs = _fmt(example.inputs()) if hasattr(example, "inputs") else _fmt(example)
    out = str(getattr(prediction, output_field, "")) if output_field else _fmt(prediction)
    key = input_key or str(abs(hash(inputs)))
    gold = None
    if hasattr(example, "labels"):
        try:
            gold = _fmt(example.labels())
        except Exception:
            gold = None
    return Trace(
        trace_id=f"{key}:{candidate}:{form}",
        input_key=key,
        form=form,
        candidate=candidate,
        inputs=inputs,
        output=out,
        gold=gold,
        score=score,
        steps=steps,
    )


class DiagnosticFeedback:
    """Feedback metric for dspy.GEPA. Call `set_plan(plan)` between iterations (RIDER loop or a callback)."""

    def __init__(self, metric: Callable[..., float], engine: Glitchmap) -> None:
        self.metric = metric
        self.engine = engine
        self.plan = None

    def set_plan(self, plan: Any) -> None:
        self.plan = plan

    def __call__(
        self, gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
    ) -> Any:
        import dspy  # lazy

        score = float(self.metric(gold, pred))
        text = f"score: {score:.3f}"
        p = self.plan
        if (
            p is not None
            and p.mode_id is not None
            and score < self.engine.cfg.pass_threshold
            and (pred_name is None or p.component in (None, pred_name))
        ):
            text += "\n" + p.feedback
        return dspy.Prediction(score=score, feedback=text)
