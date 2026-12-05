"""power - check a decision rule BEFORE a node pays for it.

Two rules in this project cost money and could not answer: P5's whole-run rule passed an A/A test 10.9 % of the time
and could not resolve the sampler's real effect, and criterion (iv) of the N1 certification was failed by a perfect
failure detector (docs/GLITCHMAP-NEXT-FABLE-20261205.md, sections 2.4 and 2.10). Both would have shown up in a
simulation of the rule under three scenarios:

  null     nothing is there (A/A: two draws of the same thing)          -> the rule should pass rarely (<= alpha)
  effect   the effect the node hopes to find, at its planned size        -> the rule should pass often (>= power)
  oracle   a perfect competitor / a perfect signal                        -> the rule must be passable at all

`rule_check` runs any rule over any such scenario generators. `certification_power` is the ready-made case for the
referee's criteria (i)-(iii).

Pure Python + the standard library.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from typing import Any


def rule_check(
    rule: Callable[[Any], bool],
    scenarios: Mapping[str, Callable[[random.Random], Any]],
    *,
    n_sims: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
    min_power: float = 0.8,
) -> dict:
    """Pass probability of `rule` under each scenario (a generator of one simulated data set from an RNG).

    Scenarios named 'null' / 'aa' are expected to pass at most `alpha` of the time, 'effect' and 'oracle' at least
    `min_power`; violations are listed under 'warnings'. Say in a node's plan what this returned."""
    out: dict = {"n_sims": n_sims, "pass": {}, "warnings": []}
    for name, gen in scenarios.items():
        rng = random.Random(f"{seed}:{name}")
        k = sum(bool(rule(gen(rng))) for _ in range(n_sims))
        p = k / n_sims
        out["pass"][name] = p
        if name in ("null", "aa") and p > alpha:
            out["warnings"].append(f"{name}: passes {p:.1%} > alpha {alpha:.0%} - the rule fires on noise")
        if name in ("effect", "oracle") and p < min_power:
            out["warnings"].append(f"{name}: passes {p:.1%} < {min_power:.0%} - the rule cannot see what it looks for")
    return out


def _code_reads(rng: random.Random, fail: list[int], p_fail: float, p_pass: float, kappa: float):
    """One code's two judge reads. The second read copies the first with probability `kappa`, else redraws from the
    same marginal; for a binary code that gives Cohen's kappa ~ `kappa`."""
    first = [int(rng.random() < (p_fail if f else p_pass)) for f in fail]
    second = [
        a if rng.random() < kappa else int(rng.random() < (p_fail if f else p_pass))
        for a, f in zip(first, fail, strict=True)
    ]
    return first, second


def certification_power(
    n_fail: int,
    n_pass: int,
    *,
    sensitivity: float = 0.3,
    pass_fire: float = 0.02,
    kappa: float = 0.87,
    n_sims: int = 200,
    n_boot: int = 200,
    seed: int = 0,
    max_pass_fire: float = 0.05,
    min_kappa: float = 0.6,
    min_fires: int = 8,
) -> dict:
    """Share of simulated taxonomies in which a real code (fires on `sensitivity` of failures and `pass_fire` of passes,
    test-retest `kappa`) is certified by `glitchmap.referee`, and in which a null code (same overall rate on both
    classes) is. Round-N reference: a real code at 0.30 / 0.02 / 0.87 is certified 97 % of the time at 100 / 100, a
    null code <= 3 %."""
    from .referee import Rollout, referee

    fail = [1] * n_fail + [0] * n_pass
    p0 = (sensitivity * n_fail + pass_fire * n_pass) / max(1, n_fail + n_pass)
    kw = {"max_pass_fire": max_pass_fire, "min_kappa": min_kappa, "min_fires": min_fires, "n_boot": n_boot}
    res = {}
    for name, (pf, pp) in {"real": (sensitivity, pass_fire), "null": (p0, p0)}.items():
        rng = random.Random(f"{seed}:{name}")
        k = 0
        for s in range(n_sims):
            a, b = _code_reads(rng, fail, pf, pp, kappa)
            rs = [Rollout(i, not f, ["C"] if x else [], ["C"] if y else []) for i, (f, x, y) in
                  enumerate(zip(fail, a, b, strict=True))]  # fmt: skip
            k += "C" in referee(rs, seed=s, **kw).certified
        res[name] = k / n_sims
    return {"n_fail": n_fail, "n_pass": n_pass, "sensitivity": sensitivity, "pass_fire": pass_fire, "kappa": kappa,
            "p_certify_real": res["real"], "p_certify_null": res["null"], "n_sims": n_sims}  # fmt: skip
