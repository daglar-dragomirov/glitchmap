import pytest

from glitchmap.stats import (
    bootstrap_did_ci,
    bootstrap_kappa_ci,
    bootstrap_mean_ci,
    fleiss_kappa_binary,
    newcombe_diff_ci,
    wilson_ci,
)


def test_wilson_known():
    lo, hi = wilson_ci(81, 263)  # Newcombe 1998, example: 0.2553 .. 0.3662
    assert lo == pytest.approx(0.2553, abs=1e-3)
    assert hi == pytest.approx(0.3662, abs=1e-3)
    assert wilson_ci(0, 0) == (0.0, 1.0)


def test_newcombe_known():
    lo, hi = newcombe_diff_ci(56, 70, 48, 80)  # Newcombe 1998 method 10: 0.0524 .. 0.3339
    assert lo == pytest.approx(0.0524, abs=1e-3)
    assert hi == pytest.approx(0.3339, abs=1e-3)


def test_fleiss_perfect_and_undefined():
    assert fleiss_kappa_binary([[1, 1, 1], [0, 0, 0], [1, 1, 1]]) == pytest.approx(1.0)
    assert fleiss_kappa_binary([[0, 0], [0, 0]]) is None  # chance agreement is 1


def test_fleiss_matches_two_category_formula():
    rows = [[1, 1, 0], [0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 0, 1], [1, 1, 1]]
    m, n = 3, len(rows)
    p1 = sum(map(sum, rows)) / (n * m)
    pe = p1**2 + (1 - p1) ** 2
    pbar = sum((sum(r) ** 2 + (m - sum(r)) ** 2 - m) / (m * (m - 1)) for r in rows) / n
    assert fleiss_kappa_binary(rows) == pytest.approx((pbar - pe) / (1 - pe))


def test_bootstrap_intervals_contain_point():
    rows = [[1, 1, 1]] * 6 + [[0, 0, 0]] * 6 + [[1, 0, 1]] * 2
    k = fleiss_kappa_binary(rows)
    lo, hi = bootstrap_kappa_ci(rows, n_boot=500)
    assert lo <= k <= hi
    lo, hi = bootstrap_mean_ci([0.1, 0.2, 0.3, 0.4])
    assert lo <= 0.25 <= hi
    lo, hi = bootstrap_did_ci([1.0, 1.0, 0.0], [0.0, 0.0, 0.0])
    assert hi > 0
