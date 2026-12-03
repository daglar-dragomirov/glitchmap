from glitchmap.failmap import CONTESTED, DEAD, UNANIMOUS, UNREAD, FailureMap, confirm_failures


def test_confirm_failures_splits_stable_and_flaky():
    calls = []

    def rerun(items):
        calls.append(list(items))
        return {"a": 0.0, "b": 1.0}

    c = confirm_failures({"a": 0.0, "b": 0.0, "c": 1.0}, rerun)
    assert calls == [["a", "b"]]
    assert c.failed == ("a", "b") and c.stable == ("a",) and c.flaky == ("b",)
    assert c.confirmed and c.rollouts == 2


def test_confirm_failures_all_flaky_and_no_failures():
    assert not confirm_failures({"a": 0.0}, lambda items: {"a": 1.0}).confirmed
    c = confirm_failures({"a": 1.0}, lambda items: (_ for _ in ()).throw(AssertionError("no rerun")))
    assert c.failed == () and not c.confirmed and c.rollouts == 0


def test_map_classes_order_plan_and_estimate():
    items = list(range(10))
    m = FailureMap(items)
    m.record_many("p", {i: float(i % 2) for i in items})  # odd items pass
    m.record_many("q", {i: float(i < 5) for i in items})
    cls = m.classes()
    assert cls[0] == CONTESTED  # p fails, q passes
    assert cls[1] == UNANIMOUS
    assert cls[6] == DEAD
    assert FailureMap(items).classes()[0] == UNREAD
    order = m.order()
    assert set(order[:6]) == {i for i in items if cls[i] == CONTESTED} == {0, 2, 4, 5, 7, 9}
    plan = m.plan_rows(top=0.4, audit=0.2, seed=1)
    assert len(plan["rows"]) == 6 and len(set(plan["rows"])) == 6
    assert set(plan["rows"][:4]) <= {i for i in items if cls[i] == CONTESTED}
    # a child read only on the planned rows: identical to p there -> estimate equals p's mean
    m.record_many("c", {i: m.score("p", i) for i in plan["rows"]})
    est = m.estimate("c", "p", plan)
    assert abs(est["estimate"] - 0.5) < 1e-9 and est["read"] == 6 and est["imputed"] == 4
    assert est["audit_flips"] == 0
