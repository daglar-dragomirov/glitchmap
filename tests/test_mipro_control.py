"""MapMinibatchEvaluator without dspy: a fake Evaluate and fake programs."""

from __future__ import annotations

import random
import sys
import types

import pytest

from glitchmap.integrations.mipro_control import MapMinibatchEvaluator


class Res:
    def __init__(self, score, results):
        self.score, self.results = score, results


class Prog:
    """Solves row i iff truth[i]; program_key reads named_predictors."""

    def __init__(self, name, truth):
        self.name, self.truth = name, truth

    def named_predictors(self):
        sig = types.SimpleNamespace(instructions=self.name)
        return [("p", types.SimpleNamespace(signature=sig, demos=[]))]


def make_eval(valset):
    pos = {id(ex): i for i, ex in enumerate(valset)}
    calls = []

    def evaluate(program, devset, callback_metadata=None):
        calls.append(len(devset))
        rs = [(ex, None, 1.0 if program.truth[pos[id(ex)]] else 0.0) for ex in devset]
        return Res(100.0 * sum(r[2] for r in rs) / len(rs), rs)

    return evaluate, calls


@pytest.fixture(autouse=True)
def fake_dspy(monkeypatch):
    utils = types.ModuleType("dspy.teleprompt.utils")

    def create_minibatch(trainset, batch_size, rng=None):
        return (rng or random).sample(trainset, batch_size)

    utils.create_minibatch = create_minibatch
    for name in ("dspy", "dspy.teleprompt"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "dspy.teleprompt.utils", utils)


def setup(mode):
    valset = [{"q": i} for i in range(100)]
    r = random.Random(1)
    base = [r.random() < 0.6 for _ in range(100)]
    near = [b if r.random() < 0.9 else not b for b in base]
    evaluate, calls = make_eval(valset)
    ev = MapMinibatchEvaluator(valset, mode=mode, audit_rows=5, seed=0)
    return valset, base, near, evaluate, calls, ev


def test_plain_reproduces_stock_draw():
    valset, base, near, evaluate, calls, ev = setup("plain")
    ev(100, valset, Prog("base", base), evaluate, random.Random(0))
    r1 = ev(35, valset, Prog("near", near), evaluate, random.Random(7))
    stock = random.Random(7).sample(valset, 35)
    assert [ex for ex, _, _ in r1.results] == stock
    assert r1.score == pytest.approx(100 * sum(near[valset.index(ex)] for ex in stock) / 35)
    assert calls == [100, 35]


def test_map_reads_planned_rows_and_estimates():
    valset, base, near, evaluate, calls, ev = setup("map")
    full = ev(100, valset, Prog("base", base), evaluate, random.Random(0))
    assert ev.ref is not None and full.score == pytest.approx(100 * sum(base) / 100)
    r = ev(35, valset, Prog("near", near), evaluate, random.Random(7))
    assert calls == [100, 35]
    e = ev.log[-1]
    assert e["read"] == 35 and e["imputed"] == 65
    # second trial of the same program reads 35 new rows, never a row twice
    ev(35, valset, Prog("near", near), evaluate, random.Random(8))
    assert ev.log[-1]["read"] == 70
    # the estimate is read rows + reference on the rest
    read = ev.map.read(ev.log[-1]["key"])
    expect = (sum(read.values()) + sum(base[i] for i in range(100) if i not in read)) / 100
    assert ev.log[-1]["score"] == pytest.approx(100 * expect)
    assert r.score == pytest.approx(ev.log[1]["score"])


def test_objective_errors_pairs_minibatches_with_full():
    valset, base, near, evaluate, _calls, ev = setup("map")
    ev(100, valset, Prog("base", base), evaluate)
    ev(35, valset, Prog("near", near), evaluate, random.Random(1))
    ev(35, valset, Prog("near", near), evaluate, random.Random(2))
    ev(100, valset, Prog("near", near), evaluate)
    errs = ev.objective_errors()
    assert len(errs) == 1 and errs[0]["n_mb"] == 2
    assert errs[0]["full"] == pytest.approx(100 * sum(near) / 100)
    assert abs(errs[0]["error"]) < 10


def test_map_exhausted_rows_costs_nothing():
    valset, base, near, evaluate, calls, ev = setup("map")
    ev(100, valset, Prog("base", base), evaluate)
    for k in range(3):
        ev(35, valset, Prog("near", near), evaluate, random.Random(k))
    n = len(calls)
    r = ev(35, valset, Prog("near", near), evaluate, random.Random(9))
    assert len(calls) == n and r.score == pytest.approx(100 * sum(near) / 100)


def test_bad_mode():
    with pytest.raises(ValueError):
        MapMinibatchEvaluator([], mode="x")


def test_failed_evaluation_scores_zero_like_stock():
    valset, base, near, evaluate, _calls, ev = setup("plain")

    def broken(program, devset, callback_metadata=None):
        raise RuntimeError("Execution cancelled due to errors or interruption.")

    ev(100, valset, Prog("base", base), evaluate)
    r = ev(35, valset, Prog("near", near), broken, random.Random(0))
    assert r.score == 0.0 and r.results == []
    assert ev.log[-1]["error"].startswith("RuntimeError")
    f = ev(100, valset, Prog("near", near), broken)
    assert f.score == 0.0 and ev.objective_errors() == []
