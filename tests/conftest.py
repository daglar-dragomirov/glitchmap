import pytest

from glitchmap import Step, Trace


def mk(
    i: int,
    form: str = "pipeline",
    score: float = 0.0,
    out: str = "",
    key: str | None = None,
    steps: list[Step] | None = None,
    gold: str | None = None,
) -> Trace:
    return Trace(
        trace_id=f"t{i}-{form}",
        input_key=key or f"q{i}",
        form=form,
        inputs=f"question {i}",
        output=out,
        score=score,
        gold=gold,
        steps=steps if steps is not None else [Step(component="draft", output=out)],
    )


@pytest.fixture
def make():
    return mk
