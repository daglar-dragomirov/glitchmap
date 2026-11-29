import pytest

from glitchmap import Config, Glitchmap, MutationPlan, ScriptedLLM
from glitchmap.integrations.dspy import DiagnosticFeedback, trace_from_dspy


class FakeSig:
    __name__ = "AnswerSig"


class FakePred:
    signature = FakeSig()


class Ex(dict):
    def inputs(self):
        return {"question": self["question"]}

    def labels(self):
        return {"answer": self["answer"]}


def test_trace_from_dspy_names_components():
    p1, p2 = FakePred(), FakePred()
    trace = [(p1, {"question": "q"}, {"query": "q1"}), (p2, {"context": "c"}, {"answer": "a"})]
    t = trace_from_dspy(
        Ex(question="q", answer="b"),
        {"answer": "a"},
        trace,
        score=0.0,
        names={id(p1): "generate_query", id(p2): "answer"},
        output_field=None,
    )
    assert [s.component for s in t.steps] == ["generate_query", "answer"]
    assert t.gold == "answer: b" and t.failed()


def test_feedback_metric_with_dspy():
    dspy = pytest.importorskip("dspy")
    gm = Glitchmap(ScriptedLLM(lambda *a: {}), config=Config())
    fb = DiagnosticFeedback(lambda g, p: 0.0, gm)
    fb.set_plan(MutationPlan(mode_id="M.1", component="answer", expected_gain=0.1, rationale="", feedback="FIX IT"))
    out = fb(dspy.Example(question="q"), dspy.Prediction(answer="a"), pred_name="answer")
    assert out.score == 0.0 and "FIX IT" in out.feedback
    out = fb(dspy.Example(question="q"), dspy.Prediction(answer="a"), pred_name="other")
    assert "FIX IT" not in out.feedback
