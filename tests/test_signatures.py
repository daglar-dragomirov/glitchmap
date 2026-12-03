import pytest

from glitchmap.llm import ScriptedLLM
from glitchmap.signatures import (
    Signature,
    UnsafeExpression,
    certify,
    compile_predicate,
    induce_predicates,
    jaccard,
    record_view,
    select_cover,
    split_half,
    union_coverage,
)


def rec(output, gold="", feedback="", steps=()):
    return record_view(
        {
            "inputs": "q",
            "output": output,
            "gold": gold,
            "meta": {"feedback": feedback},
            "steps": [{"component": c, "inputs": i, "output": o} for c, i, o in steps],
        }
    )


def test_record_view_handles_string_meta_and_none_gold():
    r = record_view({"inputs": "x", "output": "y", "gold": "None", "meta": '{"feedback": "fb"}', "steps": []})
    assert r["gold"] == "" and r["feedback"] == "fb" and r["steps"] == []


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os')",
        "r.__class__",
        "open('x')",
        "(lambda: 1)()",
        "r['output'] * 10**9",
        "len(r['output']) * len(r['input'])",
        "eval('1')",
        "r['output'].format()",
        "[x for x in ().__class__.__bases__]",
    ],
)
def test_unsafe_expressions_are_refused(expr):
    with pytest.raises(UnsafeExpression):
        compile_predicate(expr)


def test_safe_expression_runs_with_helpers():
    f = compile_predicate(
        "has(field_of(r['output'], 'answer'), r['gold']) and norm(field_of(r['output'], 'answer')) != norm(r['gold'])"
    )
    assert f(rec("answer: It was Paris, France", gold="Paris"))
    assert not f(rec("answer: Paris", gold="Paris"))
    g = compile_predicate("len(items(r['feedback'])) >= 1 and any('missed' in s.lower() for s in [r['feedback']])")
    assert g(rec("", feedback="You missed: {'a'}"))
    h = compile_predicate("any(len(o) < 12 for o in step_outputs(r, 'query')) and r.get('gold', '') == ''")
    assert h(rec("", steps=[("create_query_hop2", "x", "None")]))


def test_certify_counts_and_rejects_restatement():
    fails = [rec("answer: long Paris text", gold="Paris")] * 6 + [rec("answer: Rome", gold="Paris")] * 4
    passes = [rec("answer: Paris", gold="Paris")] * 10
    expr = "has(r['output'], r['gold']) and norm(field_of(r['output'],'answer')) != norm(r['gold'])"
    verbose = Signature("verbose", expr)
    c = certify(verbose, fails, passes)
    assert c["certified"] and c["coverage"] == 0.6 and c["false_fire"] == 0.0
    everything = Signature("all", "norm(field_of(r['output'],'answer')) != norm(r['gold'])")
    assert "restates failure" in certify(everything, fails, passes)["reasons"]
    wrong = Signature("wrong", "not has(r['output'], r['gold'])")
    cw = certify(wrong, fails, passes)
    chosen = select_cover([c, cw])
    assert chosen == ["verbose", "wrong"] and union_coverage([c, cw], chosen) == 1.0
    assert jaccard([True, False], [True, True]) == 0.5


def test_induce_keeps_only_executable_predicates():
    def respond(system, user, schema, temp):
        return {
            "signatures": [
                {"name": "verbose", "description": "d", "expr": "has(r['output'], r['gold'])"},
                {"name": "bad", "description": "d", "expr": "__import__('os')"},
                {"name": "raises", "description": "d", "expr": "r['steps'][5]['output'] == ''"},
                {"name": "verbose", "description": "dup", "expr": "has(r['output'],  r['gold'])"},
            ]
        }

    fails = [rec("answer: long Paris", gold="Paris")] * 5
    passes = [rec("answer: Paris", gold="Paris")] * 3
    sigs, rejected = induce_predicates(ScriptedLLM(respond), fails, passes, rounds=1)
    assert [s.name for s in sigs] == ["verbose"]
    assert {r["name"] for r in rejected} == {"bad", "raises"}


def test_split_half_is_deterministic():
    a = split_half([f"k{i}" for i in range(100)], seed=3)
    assert a == split_half([f"k{i}" for i in range(100)], seed=3) and 30 < sum(a) < 70


def test_split_half_stratified_balances_failures():
    keys = [f"k{i}" for i in range(45)]
    fail = [i < 13 for i in range(45)]
    a = split_half(keys, seed=0, strata=fail)
    assert abs(sum(x for x, f in zip(a, fail, strict=True) if f) - 6.5) <= 0.5
