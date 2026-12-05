"""referee - certify any failure taxonomy (AdaMAST's, MAST, a hand list) against outcomes, not against itself.

A taxonomy gate that measures agreement between annotators (AdaMAST: four annotators of one model, Fleiss kappa >=
0.75 on 5-31 traces) can accept code lists that say little about failure. Round N measured it with a GLM taxonomy
builder and judge (docs/SCREENS.md): AdaMAST's accepted taxonomies fired on 26-88 % of PASSING rollouts on HotpotQA /
HoVer / IFBench and on 86-99 % on ToolHop / BFCL. Five codes did discriminate failures from passes (lift lower bound
above zero); none was also specific and stable enough to pass (i)-(iii) together.

The referee takes rollouts with their outcome and the codes a judge assigned (twice, for test-retest), and returns
for every code:

  (i)   lift        P(fires | failed) - P(fires | passed), bootstrap interval; certified needs lower bound > 0
  (ii)  pass-fire   P(fires | passed); certified needs <= `max_pass_fire` (default 5 %)
  (iii) stability   Cohen's kappa of the code between the two judge reads; certified needs lower bound >= `min_kappa`
  and   fires       at least `min_fires` fires (default 8): below that the intervals cannot clear the bars
  (iv)  increment   with `fates`, REPORTED, never gated: epsilon^2 of "the optimizer later fixed it" on (history tier x
                    fires) minus on the tier alone. A perfect failure detector does not pass it either (the row's
                    history leaves +0.03 to +0.14 epsilon^2 for any row-level code), so it is no certification bar.

`RefereeReport.power` gives the chance that a real code (and a null one) is certified at this sample size.

and for the taxonomy as a whole: the share of passing rollouts with any code (a code can describe behaviour that is
not a failure; "fires on passes" is the neutral reading), and (with `fates`) epsilon^2 / AUC of the fate
outcome on the history tier versus on the taxonomy's first code, with a bootstrap interval of the difference.

Pure Python + the standard library.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field

from .stats import auc, cohen_kappa_binary, epsilon_squared, quantile

ItemId = Hashable


@dataclass(frozen=True)
class Rollout:
    item: ItemId
    passed: bool
    codes: Sequence[str]  # the judge's codes, in its order (the first one is the rollout's partition)
    codes_retest: Sequence[str] | None = None  # a second, independent judge read of the same rollout


@dataclass
class CodeVerdict:
    code: str
    fires_fail: int
    fires_pass: int
    lift: float
    lift_ci: tuple[float, float]
    pass_fire: float
    kappa: float | None
    kappa_ci: tuple[float, float] | None
    increment: float | None
    increment_ci: tuple[float, float] | None
    criteria: dict[str, bool | None]
    certified: bool


@dataclass
class RefereeReport:
    n_pass: int
    n_fail: int
    pass_fire_any: float  # share of passing rollouts with any code
    fail_fire_any: float  # share of failing rollouts with any code
    codes: dict[str, CodeVerdict]
    certified: list[str]
    fate: dict = field(default_factory=dict)  # history tier vs taxonomy on the fate outcome (when `fates` given)
    settings: dict = field(default_factory=dict)

    def power(self, *, sensitivity: float = 0.3, pass_fire: float = 0.02, kappa: float = 0.87, n_sims: int = 200,
              seed: int = 0) -> dict:  # fmt: skip
        """Probability that a code with this sensitivity / pass-fire / test-retest kappa is certified, and that a null
        code (fires equally on passes and failures) is, at this report's n_fail / n_pass and thresholds."""
        from .power import certification_power

        return certification_power(self.n_fail, self.n_pass, sensitivity=sensitivity, pass_fire=pass_fire,
                                   kappa=kappa, n_sims=n_sims, seed=seed, **self.settings)  # fmt: skip

    def summary(self) -> str:
        s = (f"{self.n_fail} failing / {self.n_pass} passing rollouts; codes fire on "
             f"{self.pass_fire_any:.0%} of passes "
             f"and {self.fail_fire_any:.0%} of failures; certified {len(self.certified)} of {len(self.codes)}"
             f"{': ' + ', '.join(self.certified) if self.certified else ''}")  # fmt: skip
        if self.fate:
            f = self.fate
            s += (f"\nfate of {f['pairs']} failures: eps2 history tier {f['eps2_tier']:.3f} vs taxonomy "
                  f"{f['eps2_taxonomy']:.3f} (difference {f['diff']:+.3f} [{f['diff_ci'][0]:+.3f}, "
                  f"{f['diff_ci'][1]:+.3f}]); AUC history rate {f['auc_rate']:.3f} vs number of codes "
                  f"{f['auc_codes']:.3f}")  # fmt: skip
        return s


def referee(
    rollouts: Sequence[Rollout],
    *,
    fates: Mapping[ItemId, Sequence[int]] | None = None,
    tiers: Mapping[ItemId, str] | None = None,
    rates: Mapping[ItemId, float] | None = None,
    max_pass_fire: float = 0.05,
    min_kappa: float = 0.6,
    min_fires: int = 8,
    n_boot: int = 2000,
    seed: int = 0,
) -> RefereeReport:
    """Certify every code of a taxonomy against outcomes.

    rollouts  one per judged rollout; several rollouts may share an item (several reads, or several programs)
    fates     item -> outcomes (1 = an optimizer's best program later solved it) for the failures whose fate is
              known, one entry per (item, run); with `tiers` it enables criterion (iv) and the fate comparison.
              `glitchmap.fate.tier` gives the tiers, `glitchmap.fate.forecast` the rates.
    rates     item -> history rate, for the AUC comparison (optional)
    A code is certified iff (i)-(iii) are all testable and pass and it fires at least `min_fires` times; (iv) is
    reported only. Every code that fires at least once is reported."""
    rng = random.Random(seed)
    rs = list(rollouts)
    n = len(rs)
    fail = [int(not r.passed) for r in rs]
    n_fail = sum(fail)
    n_pass = n - n_fail
    retest = all(r.codes_retest is not None for r in rs)
    boots = [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)] if n else []

    fate_items = sorted((i for i in (fates or {}) if fates[i]), key=repr) if fates and tiers else []
    first_by_item: dict = {}
    ncodes_by_item: dict = {}
    for r in rs:
        first_by_item.setdefault(r.item, []).append(r.codes[0] if r.codes else "none")
        ncodes_by_item.setdefault(r.item, []).append(len(set(r.codes)))
    fate_items = [i for i in fate_items if i in first_by_item and i in tiers]
    fboots = []
    if fate_items:
        fboots = [[fate_items[rng.randrange(len(fate_items))] for _ in fate_items] for _ in range(n_boot)]

    def first(i):  # the item's partition: its first rollout's first code
        return first_by_item[i][0]

    codes = sorted({c for r in rs for c in r.codes} | ({c for r in rs for c in (r.codes_retest or ())}))
    out: dict[str, CodeVerdict] = {}
    for code in codes:
        f1 = [int(code in r.codes) for r in rs]
        f2 = [int(code in r.codes_retest) for r in rs] if retest else None

        def lift(s, f1=f1):
            a = [f1[t] for t in s if fail[t]]
            b = [f1[t] for t in s if not fail[t]]
            return (sum(a) / len(a) if a else 0.0) - (sum(b) / len(b) if b else 0.0)

        lifts = [lift(s) for s in boots]
        pp = sum(f1[t] for t in range(n) if not fail[t]) / n_pass if n_pass else float("nan")
        crit: dict[str, bool | None] = {
            "lift": quantile(lifts, 0.025) > 0,
            "pass_fire": pp <= max_pass_fire,
            "fires": sum(f1) >= min_fires,
        }
        kap = kci = None
        if f2 is not None:
            kaps = [cohen_kappa_binary([f1[t] for t in s], [f2[t] for t in s]) for s in boots]
            kap = cohen_kappa_binary(f1, f2)
            kci = (quantile(kaps, 0.025), quantile(kaps, 0.975))
            crit["stability"] = kci[0] >= min_kappa
        else:
            crit["stability"] = None
        inc = ici = None
        if fate_items:
            fires = {i: int(any(code in r.codes for r in rs if r.item == i)) for i in fate_items}

            def increment(sample, fires=fires):
                g0, g1, ys = [], [], []
                for i in sample:
                    for y in fates[i]:
                        g0.append(tiers[i])
                        g1.append((tiers[i], fires[i]))
                        ys.append(float(y))
                return epsilon_squared(g1, ys) - epsilon_squared(g0, ys)

            inc = increment(fate_items)
            if all(v for v in crit.values() if v is not None):  # the expensive bootstrap only for a live candidate
                incs = [increment(s) for s in fboots]
                ici = (quantile(incs, 0.025), quantile(incs, 0.975))
        gate = ("lift", "pass_fire", "stability", "fires")
        certified = crit["stability"] is not None and all(crit[k] for k in gate)
        out[code] = CodeVerdict(
            code, sum(f1[t] for t in range(n) if fail[t]), sum(f1[t] for t in range(n) if not fail[t]),
            lift(range(n)), (quantile(lifts, 0.025), quantile(lifts, 0.975)), pp, kap, kci, inc, ici, crit, certified,
        )  # fmt: skip

    fate = {}
    if fate_items:

        def eps(sample):
            gt, ga, ys = [], [], []
            for i in sample:
                for y in fates[i]:
                    gt.append(tiers[i])
                    ga.append(first(i))
                    ys.append(float(y))
            return epsilon_squared(gt, ys), epsilon_squared(ga, ys)

        et, ea = eps(fate_items)
        diffs = [a - b for a, b in (eps(s) for s in fboots)]
        ys = [y for i in fate_items for y in fates[i]]
        nc = [-sum(ncodes_by_item[i]) / len(ncodes_by_item[i]) for i in fate_items for _ in fates[i]]
        fate = {
            "items": len(fate_items),
            "pairs": len(ys),
            "eps2_tier": et,
            "eps2_taxonomy": ea,
            "diff": et - ea,
            "diff_ci": (quantile(diffs, 0.025), quantile(diffs, 0.975)),
            "auc_rate": auc([rates[i] for i in fate_items for _ in fates[i]], ys) if rates else float("nan"),
            "auc_codes": auc(nc, ys),
        }
    passes = [r for r in rs if r.passed]
    fails_ = [r for r in rs if not r.passed]
    return RefereeReport(
        n_pass=n_pass,
        n_fail=n_fail,
        pass_fire_any=sum(1 for r in passes if r.codes) / len(passes) if passes else float("nan"),
        fail_fire_any=sum(1 for r in fails_ if r.codes) / len(fails_) if fails_ else float("nan"),
        codes=out,
        certified=sorted(c for c, v in out.items() if v.certified),
        fate=fate,
        settings={"max_pass_fire": max_pass_fire, "min_kappa": min_kappa, "min_fires": min_fires},
    )
