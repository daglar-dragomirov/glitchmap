import random

from glitchmap.fate import LEVERS, cold_start_tiers, drift, fate_card, fate_of, flip_rates, forecast, regressions, tier
from glitchmap.power import certification_power, rule_check
from glitchmap.referee import Rollout, referee
from glitchmap.stats import auc, cohen_kappa_binary, epsilon_squared
from glitchmap.taskmap import TaskMap


def _map(rates: dict, n: int = 20) -> TaskMap:
    tm = TaskMap()
    for item, r in rates.items():
        k = round(r * n)
        for j in range(n):
            tm.observe("val", item, 1.0 if j < k else 0.0, run=f"r{j % 3}")
    return tm


def test_stats_helpers():
    assert epsilon_squared(["a"] * 5 + ["b"] * 5, [0] * 5 + [1] * 5) > 0.9
    assert abs(epsilon_squared(["a", "b"] * 10, [0, 0, 1, 1] * 5)) < 0.1
    assert auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert auc([0.5, 0.5], [1, 0]) == 0.5
    assert cohen_kappa_binary([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0


def test_tier_forecast_and_fate():
    tm = _map({"d": 0.0, "h": 0.3, "e": 0.9})
    assert [tier(tm, "val", i) for i in "dhe"] == ["dead", "hard", "easy"]
    assert tier(tm, "val", "missing") == "unknown" and forecast(tm, "val", "missing") is None
    assert forecast(tm, "val", "h") == 0.3
    assert fate_of(tm, "val", "d").fate == "dead_unconfirmed"  # one configuration cannot tell defect from gap
    assert fate_of(tm, "val", "d", defects={"d"}).fate == "defect"
    assert fate_of(tm, "val", "d", second=_map({"d": 0.0})).fate == "defect"  # dead for the second model too
    assert fate_of(tm, "val", "d", second=_map({"d": 0.5})).fate == "structural"  # alive elsewhere: a gap
    assert fate_of(tm, "val", "d", second=_map({"x": 0.5})).fate == "dead_unconfirmed"  # unseen there
    assert fate_of(tm, "val", "h").fate == "program_dependent"
    f = fate_of(tm, "val", "h", flips={"h": 0.5})
    assert f.fate == "flaky" and f.lever == LEVERS["flaky"]


def test_flips_regressions_and_card():
    fr = flip_rates({"a": [1, 0, 1, 0], "b": [1, 1, 1], "c": [0]})
    assert fr["b"] == 0.0 and abs(fr["a"] - 4 / 6) < 1e-9 and "c" not in fr
    assert regressions({"x": [1, 1], "y": [1, 0]}, {"x": [0, 0], "y": [0, 0]}) == ["x"]
    tm = _map({"d": 0.0, "h": 0.3, "x": 0.8})
    card = fate_card(tm, "val", ["d", "h", "x"], regressed={"x"}, weights={"d": 2.0})
    assert card["dead_unconfirmed"]["n"] == 1 and card["dead_unconfirmed"]["loss_share"] == 0.5
    assert card["regression"]["items"] == ["x"] and card["program_dependent"]["items"] == ["h"]


def test_referee_certifies_a_valid_code_and_rejects_a_noisy_one():
    rng = random.Random(0)
    rs = []
    for i in range(300):
        passed = rng.random() < 0.5
        good = ["GOOD"] if not passed and rng.random() < 0.8 else []
        noisy = ["NOISY"] if rng.random() < 0.6 else []
        rs.append(Rollout(i, passed, good + noisy, good + noisy))
    rep = referee(rs, n_boot=300)
    assert rep.codes["GOOD"].certified and rep.codes["GOOD"].pass_fire == 0.0
    assert not rep.codes["NOISY"].certified and rep.codes["NOISY"].criteria["lift"] is False
    assert rep.certified == ["GOOD"] and 0.5 < rep.pass_fire_any < 0.7


def test_referee_needs_a_retest_and_compares_with_history():
    rng = random.Random(1)
    rs, fates, tiers, rates = [], {}, {}, {}
    for i in range(200):
        r = rng.choice([0.0, 0.3, 0.9])
        tiers[i], rates[i] = {0.0: "dead", 0.3: "hard", 0.9: "easy"}[r], r
        rs.append(Rollout(i, False, [rng.choice(["A", "B"])]))  # codes unrelated to fate, no retest
        fates[i] = [int(rng.random() < r) for _ in range(3)]
    rep = referee(rs, fates=fates, tiers=tiers, rates=rates, n_boot=300)
    assert rep.certified == []  # stability cannot be tested without a second read
    assert all(v.criteria["stability"] is None for v in rep.codes.values())
    f = rep.fate
    assert f["eps2_tier"] > 0.3 and f["diff_ci"][0] > 0 and f["auc_rate"] > 0.8 and "fate of" in rep.summary()


def test_referee_needs_enough_fires_and_does_not_gate_increment():
    rs = [Rollout(i, i >= 5, ["RARE"] if i < 5 else [], ["RARE"] if i < 5 else []) for i in range(200)]
    rep = referee(rs, n_boot=200)
    v = rep.codes["RARE"]  # perfect but only 5 fires: reported, not certified
    assert v.criteria["lift"] and v.criteria["pass_fire"] and v.criteria["fires"] is False and not v.certified
    assert "increment" not in v.criteria


def test_cold_start_tiers_and_drift():
    t = cold_start_tiers({"a": [0, 0, 0, 0, 0], "b": [1, 0, 0, 0, 0], "c": [1, 1, 1, 1, 0], "d": [1]})
    assert t["a"][0] == "dead" and t["b"][0] == "hard" and t["c"][0] == "easy" and t["d"][0] == "unknown"
    saved = {i: [0, 0] if i < 10 else [1, 0] for i in range(40)}
    same = drift(saved, {i: v[::-1] for i, v in saved.items()})
    assert not same["flagged"] and abs(same["diff"]) < 1e-9
    moved = drift(saved, {i: [1, 1, 1] for i in range(40)})
    assert moved["flagged"] and moved["diff"] > 0.5 and len(moved["revived_dead"]) == 10


def test_rule_check_flags_a_rule_that_fires_on_noise():
    def gen(effect):
        return lambda rng: [rng.gauss(effect, 1.0) for _ in range(20)]

    def loose(xs):  # passes whenever the mean is positive: half of all null draws
        return sum(xs) / len(xs) > 0

    r = rule_check(loose, {"null": gen(0.0), "effect": gen(1.0)}, n_sims=200)
    assert r["pass"]["null"] > 0.3 and r["pass"]["effect"] > 0.95 and any("null" in w for w in r["warnings"])


def test_certification_power_separates_real_and_null_codes():
    p = certification_power(100, 100, sensitivity=0.3, pass_fire=0.0, kappa=0.95, n_sims=20, n_boot=100)
    assert p["p_certify_real"] >= 0.8 and p["p_certify_null"] <= 0.1
