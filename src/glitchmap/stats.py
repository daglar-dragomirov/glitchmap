"""Small, dependency-free statistics used for certification and causal checks.

Every number glitchmap reports comes with a 95 % interval; decisions use the interval's bound, never the
point estimate.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

Z95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int, z: float = Z95) -> tuple[float, float]:
    """Newcombe's hybrid score interval (method 10) for p1 - p2 of two independent proportions."""
    if n1 <= 0 or n2 <= 0:
        return (-1.0, 1.0)
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_ci(k1, n1, z)
    l2, u2 = wilson_ci(k2, n2, z)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (max(-1.0, lo), min(1.0, hi))


def fleiss_kappa_binary(rows: Sequence[Sequence[int]]) -> float | None:
    """Fleiss' kappa for binary ratings. rows[i] = the 0/1 ratings of subject i by each rater.

    Returns None when kappa is undefined (fewer than two raters, no subjects, or every rating identical, where
    chance agreement is 1).
    """
    rows = [list(r) for r in rows if len(r) >= 2]
    if not rows:
        return None
    m = len(rows[0])
    if any(len(r) != m for r in rows):
        raise ValueError("every subject needs the same number of raters")
    n = len(rows)
    ones = sum(sum(r) for r in rows)
    p1 = ones / (n * m)
    pe = p1 * p1 + (1 - p1) * (1 - p1)
    if pe >= 1.0 - 1e-12:
        return None
    pbar = 0.0
    for r in rows:
        a = sum(r)
        b = m - a
        pbar += (a * a + b * b - m) / (m * (m - 1))
    pbar /= n
    return (pbar - pe) / (1 - pe)


def bootstrap_kappa_ci(rows: Sequence[Sequence[int]], n_boot: int = 1000, seed: int = 0) -> tuple[float, float] | None:
    """Percentile bootstrap over subjects. Resamples where kappa is undefined count as perfect agreement only
    when every resampled rating agrees; otherwise they are skipped."""
    rows = [list(r) for r in rows]
    if len(rows) < 2:
        return None
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        k = fleiss_kappa_binary(sample)
        if k is None:
            if all(len(set(r)) == 1 for r in sample):
                vals.append(1.0)
            continue
        vals.append(k)
    if len(vals) < n_boot // 2:
        return None
    vals.sort()
    return (vals[int(0.025 * (len(vals) - 1))], vals[(math.ceil(0.975 * (len(vals) - 1)))])


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_mean_ci(xs: Sequence[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    xs = list(xs)
    if not xs:
        return (0.0, 0.0)
    if len(xs) == 1:
        return (xs[0], xs[0])
    rng = random.Random(seed)
    vals = sorted(mean([xs[rng.randrange(len(xs))] for _ in xs]) for _ in range(n_boot))
    return (vals[int(0.025 * (n_boot - 1))], vals[(math.ceil(0.975 * (n_boot - 1)))])


def bootstrap_did_ci(
    treated: Sequence[float], control: Sequence[float], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """CI for mean(treated) - mean(control), each resampled independently (paired deltas inside each group)."""
    t, c = list(treated), list(control)
    if not t or not c:
        return (-1.0, 1.0)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        mt = mean([t[rng.randrange(len(t))] for _ in t])
        mc = mean([c[rng.randrange(len(c))] for _ in c])
        vals.append(mt - mc)
    vals.sort()
    return (vals[int(0.025 * (n_boot - 1))], vals[(math.ceil(0.975 * (n_boot - 1)))])


def epsilon_squared(groups: Sequence, ys: Sequence[float]) -> float:
    """Share of the variance of ``ys`` explained by ``groups``, corrected for the number of groups (epsilon squared):
    a partition with more groups does not score higher by chance. 0 when there is one group or no variance."""
    n = len(ys)
    if n < 2:
        return 0.0
    m = sum(ys) / n
    tot = sum((y - m) ** 2 for y in ys)
    if tot == 0:
        return 0.0
    by: dict = {}
    for g, y in zip(groups, ys, strict=True):
        by.setdefault(g, []).append(y)
    k = len(by)
    if k < 2 or n <= k:
        return 0.0
    ssb = sum(len(v) * (sum(v) / len(v) - m) ** 2 for v in by.values())
    msw = (tot - ssb) / (n - k)
    return (ssb - (k - 1) * msw) / tot


def auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Probability that a positive outranks a negative (ties count half); nan without both classes."""
    pos = [s for s, t in zip(scores, labels, strict=True) if t]
    neg = [s for s, t in zip(scores, labels, strict=True) if not t]
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def cohen_kappa_binary(a: Sequence[int], b: Sequence[int]) -> float:
    """Cohen's kappa of two binary ratings of the same items (test-retest of one judge)."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def quantile(xs: Sequence[float], p: float) -> float:
    """Empirical quantile of the non-nan values (nan when there are none)."""
    v = sorted(x for x in xs if not math.isnan(x))
    return v[min(len(v) - 1, max(0, int(p * len(v))))] if v else float("nan")
