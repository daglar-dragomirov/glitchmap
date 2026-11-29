"""GLITCHMAP inside dspy.GEPA, the two supported ways. Needs: uv add "glitchmap[dspy]"; OPENROUTER_API_KEY.

1. gepa with the `reflective_dataset_enricher` hook (gepa main, commit 3d081d54 or later; not yet in a gepa release):
   the enricher diagnoses each reflective minibatch and attaches one targeted plan; its callback feeds the child's
   minibatch scores back to the planner.
2. stock dspy.GEPA (any gepa): `DiagnosticFeedback` wraps your metric and appends the current plan to the feedback.

This file is a template: plug in your program, metric and data where marked.
"""

from __future__ import annotations

from types import SimpleNamespace

import dspy

from glitchmap import Config, Glitchmap, Taxonomy, default_llm
from glitchmap.integrations.dspy import DiagnosticFeedback
from glitchmap.integrations.gepa import GlitchmapEnricher, segment_dspy_batch


def predictor_names(program: dspy.Module) -> dict:
    """(input fields, output fields) -> predictor name, as segment_dspy_batch needs."""
    return {
        (tuple(p.signature.input_fields), tuple(p.signature.output_fields)): name
        for name, p in program.named_predictors()
    }


def with_enricher(program, metric, feedback_metric, trainset, valset, taxonomy_path: str):
    """Way 1: gepa's reflective_dataset_enricher hook."""
    gm = Glitchmap(default_llm(), taxonomy=Taxonomy.load(taxonomy_path), config=Config(judge_only_certified=True))
    names = predictor_names(program)

    def feedback(example, prediction) -> str:  # contrast reference when there is no correct output
        return str(feedback_metric(example, prediction).feedback)

    enricher = GlitchmapEnricher(gm, preprocess=lambda b: segment_dspy_batch(b, names, feedback=feedback))
    optimizer = dspy.GEPA(
        metric=feedback_metric,
        max_metric_calls=2000,
        reflection_lm=dspy.LM("openrouter/z-ai/glm-5.3-flash"),
        gepa_kwargs={"reflective_dataset_enricher": enricher, "callbacks": [enricher.callback()]},
    )
    tuned = optimizer.compile(program, trainset=trainset, valset=valset)
    print("plans:", enricher.plans[-5:])
    return tuned


def with_feedback_metric(program, metric, trainset, valset, taxonomy_path: str, minibatch_traces):
    """Way 2: stock dspy.GEPA; you decide when to refresh the plan (e.g. once per N iterations)."""
    gm = Glitchmap(default_llm(), taxonomy=Taxonomy.load(taxonomy_path))
    fb = DiagnosticFeedback(metric, gm)
    diagnoses = gm.diagnose(minibatch_traces)
    fb.set_plan(gm.plan(minibatch_traces, diagnoses))
    optimizer = dspy.GEPA(metric=fb, max_metric_calls=2000, reflection_lm=dspy.LM("openrouter/z-ai/glm-5.3-flash"))
    return optimizer.compile(program, trainset=trainset, valset=valset)


if __name__ == "__main__":
    print(__doc__)
    print("Template only; see the functions above. Fit a taxonomy first: `glitchmap fit --traces ...`.")
    _ = SimpleNamespace  # keep the import for readers who adapt the template
