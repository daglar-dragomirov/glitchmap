"""Tests for glitchmap.taskmap. No model calls."""

import math
import random

import pytest

from glitchmap.taskmap import TaskMap, crossfit_leader


def filled(n_items=40, n_cand=20, seed=0):
    rng = random.Random(seed)
    m = TaskMap()
    truth = {}
    for i in range(n_items):
        p = 0.0 if i < 5 else (1.0 if i < 20 else 0.5)  # 5 dead, 15 settled, 20 contested
        truth[i] = p
        for c in range(n_cand):
            m.observe("val", i, float(rng.random() < p), run=f"r{c % 3}")
    return m, truth


def test_classes_and_plan():
    m, _ = filled()
    assert [m.item_class("val", i) for i in (0, 10, 30)] == ["dead", "settled", "contested"]
    read, aud = m.plan("val", list(range(40)), audit=0.2, rng=random.Random(1))
    assert set(range(20, 40)) <= set(read)  # every contested row is read
    assert set(aud) <= set(range(20)) and len(aud) == 8  # audit only among dead and settled rows, min_audit applies
    assert len(read) == len(set(read))


def test_empty_map_plans_a_full_read():
    m = TaskMap()
    read, aud = m.plan("val", list(range(10)))
    assert sorted(read) == list(range(10)) and aud == []


def test_unknown_items_are_read_not_guessed():
    m, _ = filled()
    read, _ = m.plan("val", [*list(range(40)), "new"])
    assert "new" in read
    assert m.item_class("val", "new") == "unknown"


def test_failed_calls_are_not_observations():
    m = TaskMap()
    m.observe("val", 0, None)
    m.observe("val", 0, float("nan"))
    assert m.stats.get("val", {}).get(0) is None or m.stats["val"][0].n == 0


def test_paired_estimate_exact_when_all_read():
    m = TaskMap()
    items = list(range(6))
    read = {i: float(i % 2) for i in items}
    e = m.paired_estimate(items, read, {i: 0.0 for i in items}, [])
    assert e.mean == pytest.approx(0.5) and e.se == 0.0 and e.n_read == 6


def test_paired_estimate_shift_modes():
    m = TaskMap()
    items = list(range(100))
    base = {i: 0.0 for i in items}  # parent fails everywhere
    read = {i: 1.0 for i in range(20)}  # child solves all 20 audited rows
    none = m.paired_estimate(items, read, base, range(20), shrink="none")
    full = m.paired_estimate(items, read, base, range(20), shrink="full")
    js = m.paired_estimate(items, read, base, range(20), shrink="js")
    assert none.mean == pytest.approx(0.2)  # FailureMap behaviour: 80 unread rows stay at the parent's 0
    assert full.mean == pytest.approx(1.0)
    assert js.lam == pytest.approx(1.0) and js.mean == pytest.approx(1.0)  # a unanimous audit is not shrunk
    noisy = {i: float(i % 2) for i in range(20)}  # audit residual mean 0.5, large variance -> partial shrink
    e = m.paired_estimate(items, noisy, base, range(20), shrink="js")
    assert 0.0 < e.lam < 1.0 and none.mean < e.mean + 1e-9 and e.se > 0


def test_paired_estimate_respects_metric_range():
    m = TaskMap(lo=-2.5, hi=1.0)  # a metric with penalties (PUPA-like)
    items = list(range(10))
    base = {i: -2.0 for i in items}
    read = {0: -2.5, 1: -2.5}
    e = m.paired_estimate(items, read, base, [0, 1], shrink="full")
    assert min(e.vector.values()) >= -2.5 and e.mean < -2.0  # FailureMap.estimate would clip these to 0


def test_missing_base_row_raises_instead_of_shrinking_the_denominator():
    m = TaskMap()
    with pytest.raises(KeyError):
        m.paired_estimate([0, 1, 2], {0: 1.0}, {1: 1.0}, [])


def test_fixability_counts():
    m, _ = filled()
    f = m.fixability("val", [0, 1, 30, "new"])
    assert f == {"dead": 2, "settled": 0, "contested": 1, "unknown": 1}


def test_ceiling_lists_never_solved_items_only_with_enough_evidence():
    m, _ = filled(n_cand=40)
    c, never = m.ceiling("val", list(range(40)), min_obs=30)
    assert sorted(never) == [0, 1, 2, 3, 4] and c == pytest.approx(1 - 5 / 40)
    assert m.ceiling("val", list(range(40)), min_obs=1000)[1] == []


def test_save_load_roundtrip(tmp_path):
    m, _ = filled()
    m.save(tmp_path / "map.json")
    m2 = TaskMap.load(tmp_path / "map.json")
    assert all(m2.item_class("val", i) == m.item_class("val", i) for i in range(40))


def test_crossfit_leader_removes_the_winners_curse():
    rng = random.Random(0)
    S = [[float(rng.random() < 0.6) for _ in range(50)] for _ in range(30)]  # 30 identical candidates, true score 0.6
    honest, apparent = crossfit_leader(S, reps=30)
    assert apparent > 0.68  # the best of 30 looks 8+ points better than it is
    assert abs(honest - 0.6) < 0.05
    assert crossfit_leader([S[0]])[0] == pytest.approx(sum(S[0]) / 50)


def test_crossfit_rejects_ragged_input():
    with pytest.raises(ValueError):
        crossfit_leader([[1.0, 0.0], [1.0]])


def test_bad_range_rejected():
    with pytest.raises(ValueError):
        TaskMap(lo=1.0, hi=1.0)
    assert math.isnan(TaskMap().rate("val", 0))


def _train_map():
    """rows 0-4 dead, 5-9 hard (solved 1 in 4), 10-19 contested but easy (3 in 4), 20-29 settled."""
    m = TaskMap()
    for i in range(30):
        pattern = [0, 0, 0, 0] if i < 5 else [1, 0, 0, 0] if i < 10 else [1, 1, 1, 0] if i < 20 else [1, 1, 1, 1]
        for k in range(8):
            m.observe("train", i, float(pattern[k % 4]), run=f"r{k}")
    return m


def test_fix_minibatch_drops_dead_and_adds_hard():
    from glitchmap.taskmap import fix_minibatch, is_hard

    m, rng, all_ids = _train_map(), random.Random(0), list(range(30))
    assert [is_hard(m, "train", i) for i in (0, 5, 12, 25)] == [False, True, False, False]
    out = fix_minibatch(m, [0, 1, 25], all_ids, rng)
    assert len(out) == 3 and not any(m.item_class("train", i) == "dead" for i in out) and 25 in out
    for _ in range(50):
        batch = random.Random(_).sample(all_ids, 3)
        out = fix_minibatch(m, batch, all_ids, rng, min_hard=1)
        assert len(out) == 3 and len(set(out)) == 3
        assert sum(is_hard(m, "train", i) for i in out) >= 1
        assert not any(m.item_class("train", i) == "dead" for i in out)
    assert fix_minibatch(TaskMap(), [0, 1, 2], all_ids, rng, min_hard=1) == [0, 1, 2]  # empty map: unchanged
