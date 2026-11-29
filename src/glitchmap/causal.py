"""Causal check: did the mutation aimed at mode m raise the score where m fired, without harm elsewhere?

Difference in differences over paired per-item score changes (child - parent):
    targeted = items where m fired in the parent, other = the remaining evaluated items.
A plain correlation (AdaMAST §5.3: codes disappear while the score rises) cannot tell a real fix from a general
improvement; the contrast with the untargeted items can.
"""

from __future__ import annotations

from dataclasses import dataclass

from .stats import bootstrap_did_ci, bootstrap_mean_ci, mean
from .types import CausalVerdict


@dataclass
class CausalConfig:
    min_targeted: int = 3
    harm_tol: float = 0.0  # 'other' CI upper bound below -harm_tol is harm
    n_boot: int = 2000


def causal_check(
    mode_id: str | None,
    parent: dict[str, float],
    child: dict[str, float],
    targeted_keys: set[str],
    child_fired_keys: set[str] | None = None,
    config: CausalConfig | None = None,
) -> CausalVerdict:
    cfg = config or CausalConfig()
    keys = sorted(set(parent) & set(child))
    tgt = [child[k] - parent[k] for k in keys if k in targeted_keys]
    oth = [child[k] - parent[k] for k in keys if k not in targeted_keys]
    t_ci = bootstrap_mean_ci(tgt, cfg.n_boot) if tgt else (0.0, 0.0)
    o_ci = bootstrap_mean_ci(oth, cfg.n_boot, seed=1) if oth else (0.0, 0.0)
    did_ci = bootstrap_did_ci(tgt, oth, cfg.n_boot) if tgt and oth else t_ci
    before = len([k for k in keys if k in targeted_keys]) / len(keys) if keys else None
    after = (
        (len([k for k in keys if k in child_fired_keys]) / len(keys))
        if (keys and child_fired_keys is not None)
        else None
    )
    if mode_id is None:
        allv = [child[k] - parent[k] for k in keys]
        a_ci = bootstrap_mean_ci(allv, cfg.n_boot)
        verdict = "fixed" if a_ci[0] > 0 else "harm" if a_ci[1] < 0 else "no_effect"
    elif len(tgt) < cfg.min_targeted:
        verdict = "inconclusive"
    elif (oth and o_ci[1] < -cfg.harm_tol) or t_ci[1] < 0:
        verdict = "harm"
    elif t_ci[0] > 0:
        verdict = "fixed"
    else:
        verdict = "no_effect"
    return CausalVerdict(
        mode_id=mode_id,
        n_targeted=len(tgt),
        n_other=len(oth),
        targeted_delta=mean(tgt),
        targeted_ci=t_ci,
        other_delta=mean(oth),
        other_ci=o_ci,
        did=mean(tgt) - mean(oth),
        did_ci=did_ci,
        mode_rate_before=before,
        mode_rate_after=after,
        verdict=verdict,
    )


def success(v: CausalVerdict, harm_tol: float = 0.02) -> bool | None:
    """The bandit's binary outcome. Point estimates (small n): helped where targeted, did not hurt elsewhere."""
    if v.mode_id is None:
        return v.targeted_delta > 0 if v.n_targeted else (v.other_delta > 0)
    if v.n_targeted == 0:
        return None
    return v.targeted_delta > 0 and v.other_delta >= -harm_tol
