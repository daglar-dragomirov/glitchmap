import random

from glitchmap.anatomy import gain_anatomy, reread_share


def test_gain_anatomy_bins_the_gain_by_the_seed_rate():
    seed = {"never": [0, 0, 0, 0], "flaky": [1, 0, 0, 0], "always": [1, 1, 1, 1]}
    best = {"never": [0, 0, 0, 0], "flaky": [1, 1, 1, 1], "always": [1, 1, 1, 1]}
    g = gain_anatomy(seed, best, holdout=False, n_boot=100)
    assert g["bins"]["flaky"]["gain_share"] == 1.0 and g["flaky_share"] == 1.0
    assert abs(g["net_gain"] - 0.75 / 3) < 1e-9 and g["never_rows_solved_by_best"] == 0
    assert g["seed_majority_5"] < 0.4  # a vote of a 25 % row stays a failure


def test_reread_share_counts_fixes_a_reread_also_makes():
    seed = {"a": [0, 1, 0, 1], "b": [0, 0, 0, 0]}
    best = {"a": [1, 1, 1, 1], "b": [1, 1, 1, 1]}
    r = reread_share(seed, best, n_boot=100)
    # 6 failing seed reads, all fixed by the optimizer; re-reads fix 2/3 on each of a's two failing reads, 0 on b's
    assert r["seed_fail_reads"] == 6 and r["best_solves"] == 1.0
    assert abs(r["reread_share"] - (2 * 2 / 3) / 6) < 1e-9


def test_holdout_removes_regression_to_the_mean():
    # no optimizer at all: "best" reads come from the same per-item rate as the seed's
    rng = random.Random(0)
    seed, best = {}, {}
    for i in range(3000):
        p = rng.random()
        seed[i] = [int(rng.random() < p) for _ in range(6)]
        best[i] = [int(rng.random() < p) for _ in range(4)]
    biased = gain_anatomy(seed, best, holdout=False, n_boot=10)
    fair = gain_anatomy(seed, best, holdout=True, n_boot=10)

    def contrib(g, b):
        x = g["bins"][b]
        return x["row_share"] * (x["best"] - x["seed"])

    assert contrib(biased, "never") > 0.01 and contrib(biased, "always") < -0.01
    for b in ("never", "flaky", "always"):
        assert abs(contrib(fair, b)) < 0.006
