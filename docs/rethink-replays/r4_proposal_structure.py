"""R4. What makes proposals differ, and what best-of-k would pay (PS0-PS4 saved children, 60 PARETO items each).

Every (parent, minibatch) of the screens has 4-5 children written from the SAME traces (plain, plain_b and enricher
arms) and every parent has 3-4 minibatches, so the saved scores separate three sources of spread between proposals:
the parent, the minibatch (which examples and which component), and the reflection sample given the minibatch.
  A. variance components of a child's true score (evaluation noise removed with the test-retest sd of R3);
  B. does conditioning on a failure mode make a proposal MORE different from plain than a second plain sample is?
  C. honest best-of-k: choose among k siblings on one random half of the items, read the winner on the other half;
     k siblings from one minibatch vs from k different minibatches of the same parent; probe sizes 10 / 20 / 30;
  D. gain against the number of imperfect items in the reflection minibatch (within parent).
No model call.
"""

from __future__ import annotations

import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, boot_ci, fmt_ci, load, mean, ps_nodes, sd

NOISE = load(OUT / "r3.json")
GROUPS = {"luna-reflection (PS0-PS2)": ("PS0", "PS1", "PS2"), "glm-reflection (PS3-PS4)": ("PS3", "PS4"), "all (PS0-PS4)": ("PS0", "PS1", "PS2", "PS3", "PS4")}
nodes = [x for x in ps_nodes() if x[0] != "PS5"]
res = {}


def vec(scores, key, ids):
    return [scores[key][i] for i in ids]


# ------------------------------------------------------------------------------------------------ A. components
print("A. Variance components of a child's 60-item score (pp^2; true = evaluation noise removed)")
for ds in ("hotpot", "ifbench"):
    noise_var = (100 * NOISE[ds]["sd_total_diff_60"]) ** 2 / 2
    for gname, gnodes in GROUPS.items():
        tot, same_mb, same_par, n_child = [], [], [], 0
        gain_all = []
        for node, d, muts, scores, cfg in nodes:
            if d != ds or node not in gnodes:
                continue
            ids = list(scores[next(iter(scores))])
            cm = {}  # (mutation index, arm) -> child mean in pp
            for i, m in enumerate(muts):
                for a in m["children"]:
                    cm[(i, a)] = 100 * mean(vec(scores, f"M{i}:{a}", ids))
            mu = mean(cm.values())
            n_child += len(cm)
            tot += [(v - mu) ** 2 for v in cm.values()]
            by_parent = defaultdict(list)
            for i, m in enumerate(muts):
                by_parent[m["parent"]].append(i)
                arms = list(m["children"])
                for a, b in itertools.combinations(arms, 2):
                    same_mb.append((cm[(i, a)] - mu) * (cm[(i, b)] - mu))
                pm = 100 * mean(vec(scores, f"P{m['parent']}", ids))
                gain_all += [cm[(i, a)] - pm for a in arms]
            for p, idx in by_parent.items():
                for i, j in itertools.combinations(idx, 2):
                    for a in muts[i]["children"]:
                        for b in muts[j]["children"]:
                            same_par.append((cm[(i, a)] - mu) * (cm[(j, b)] - mu))
        if not tot:
            continue
        v_tot, c_mb, c_par = mean(tot), mean(same_mb), mean(same_par)
        comp = dict(children=n_child, total=v_tot, noise=noise_var, parent=c_par, minibatch=c_mb - c_par,
                    sample=v_tot - c_mb - noise_var, sd_gain_obs=sd(gain_all))
        res[f"A/{ds}/{gname}"] = comp
        true_within_parent = max(0.0, comp["minibatch"]) + max(0.0, comp["sample"])
        print(f"  {ds:<8}{gname:<28} n {n_child:>4}: total {v_tot:6.1f} = noise {noise_var:5.1f} + parent {c_par:6.1f} + minibatch|parent {comp['minibatch']:6.1f} + sample|minibatch {comp['sample']:6.1f}"
              f"   => real sd between proposals of one parent {true_within_parent ** 0.5:4.1f} pp (minibatch {max(0.0, comp['minibatch']) ** 0.5:4.1f}, sample {max(0.0, comp['sample']) ** 0.5:4.1f})")

# ------------------------------------------------------------------------------ B. does mode conditioning diversify
print("\nB. Is a mode-conditioned proposal more different from plain than a second plain sample? (same parent, same minibatch)")


def words(s):
    return set(s.lower().split())


for ds in ("hotpot", "ifbench"):
    for label, armsel in (("glitchmap* where it acted", lambda a, c: a.startswith("glitchmap") and c["enriched"]),
                          ("adamast where it acted", lambda a, c: a == "adamast" and c["enriched"])):
        ham_pb, ham_x, txt_pb, txt_x, dd_pb, dd_x, best_pb, best_x, single = [], [], [], [], [], [], [], [], []
        rng = random.Random(0)
        for node, d, muts, scores, cfg in nodes:
            if d != ds:
                continue
            ids = list(scores[next(iter(scores))])
            for i, m in enumerate(muts):
                ch = m["children"]
                if "plain" not in ch or "plain_b" not in ch:
                    continue
                for a, c in ch.items():
                    if not armsel(a, c) or c.get("retargeted"):
                        continue
                    vp, vb, vx = vec(scores, f"M{i}:plain", ids), vec(scores, f"M{i}:plain_b", ids), vec(scores, f"M{i}:{a}", ids)
                    par = vec(scores, f"P{m['parent']}", ids)
                    ham_pb.append(mean(x != y for x, y in zip(vp, vb)))
                    ham_x.append(mean(x != y for x, y in zip(vp, vx)))
                    wp, wb, wx = words(ch["plain"]["instruction"]), words(ch["plain_b"]["instruction"]), words(c["instruction"])
                    txt_pb.append(1 - len(wp & wb) / max(1, len(wp | wb)))
                    txt_x.append(1 - len(wp & wx) / max(1, len(wp | wx)))
                    dd_pb.append(abs(mean(vp) - mean(vb)))
                    dd_x.append(abs(mean(vp) - mean(vx)))
                    # honest best-of-2 over 50 random half splits
                    for _ in range(50):
                        perm = list(range(len(ids)))
                        rng.shuffle(perm)
                        A, B = perm[: len(perm) // 2], perm[len(perm) // 2:]
                        def h(v, idx):
                            return mean(v[k] for k in idx)
                        pb = vp if h(vp, A) >= h(vb, A) else vb
                        px = vp if h(vp, A) >= h(vx, A) else vx
                        best_pb.append(h(pb, B) - h(par, B))
                        best_x.append(h(px, B) - h(par, B))
                        single.append(h(vp, B) - h(par, B))
        if len(ham_x) < 5:
            continue
        n = len(ham_x)
        print(f"  {ds:<8}{label:<26} n {n:>3}: items scored differently  plain vs plain_b {100 * mean(ham_pb):.1f} %, plain vs mode-conditioned {100 * mean(ham_x):.1f} %")
        print(f"           instruction word distance (1 - Jaccard): plain vs plain_b {mean(txt_pb):.2f}, plain vs mode-conditioned {mean(txt_x):.2f};"
              f"  |score difference| {100 * mean(dd_pb):.2f} vs {100 * mean(dd_x):.2f} pp")
        k = 50
        g1 = [mean(single[j * k:(j + 1) * k]) for j in range(n)]
        g2 = [mean(best_pb[j * k:(j + 1) * k]) for j in range(n)]
        g3 = [mean(best_x[j * k:(j + 1) * k]) for j in range(n)]
        print(f"           held-out gain over parent: one plain {fmt_ci(boot_ci(g1))}; best of (plain, plain_b) {fmt_ci(boot_ci(g2))}; best of (plain, mode-conditioned) {fmt_ci(boot_ci(g3))};"
              f" difference {fmt_ci(boot_ci([x - y for x, y in zip(g3, g2)]))}")
        res[f"B/{ds}/{label}"] = dict(n=n, ham_plain_b=mean(ham_pb), ham_mode=mean(ham_x), txt_plain_b=mean(txt_pb), txt_mode=mean(txt_x),
                                      best2_plain=mean(g2), best2_mode=mean(g3), single=mean(g1))

# ------------------------------------------------------------------------------------------ C. honest best-of-k
print("\nC. Honest best-of-k (select on a random probe of m items, read the winner on the other 60-m; gain over the parent on those items, pp)")
SPLITS = 30
for ds in ("hotpot", "ifbench"):
    for gname, gnodes in GROUPS.items():
        for m_probe in (10, 20, 30):
            acc = defaultdict(list)  # scheme -> per-parent values
            rng = random.Random(1)
            for node, d, muts, scores, cfg in nodes:
                if d != ds or node not in gnodes:
                    continue
                ids = list(scores[next(iter(scores))])
                n = len(ids)
                by_parent = defaultdict(list)
                for i, mm in enumerate(muts):
                    by_parent[mm["parent"]].append(i)
                vecs = {k: vec(scores, k, ids) for k in scores}
                for p, idx in by_parent.items():
                    per = defaultdict(list)
                    for _ in range(SPLITS):
                        perm = list(range(n))
                        rng.shuffle(perm)
                        A, B = perm[:m_probe], perm[m_probe:]
                        pa = {k: mean(vecs[k][j] for j in A) for k in vecs if k == f"P{p}" or any(k.startswith(f"M{i}:") for i in idx)}
                        pb = {k: mean(vecs[k][j] for j in B) for k in pa}
                        base = pb[f"P{p}"]
                        kids = {i: [f"M{i}:{a}" for a in muts[i]["children"]] for i in idx}
                        allk = [k for i in idx for k in kids[i]]
                        per["k=1 (any child)"].append(mean(pb[k] for k in allk) - base)
                        for kk in (2, 3, 4):
                            # W: k siblings from one minibatch
                            vals = []
                            for i in idx:
                                for sub in itertools.combinations(kids[i], kk):
                                    best = max(sub, key=lambda z: pa[z])
                                    vals.append(pb[best] - base)
                            if vals:
                                per[f"k={kk} same minibatch"].append(mean(vals))
                            # A: one child from each of k different minibatches (sampled)
                            if len(idx) >= kk:
                                vals = []
                                for sub in itertools.combinations(idx, kk):
                                    for _r in range(12):
                                        pick = [rng.choice(kids[i]) for i in sub]
                                        best = max(pick, key=lambda z: pa[z])
                                        vals.append(pb[best] - base)
                                per[f"k={kk} different minibatches"].append(mean(vals))
                        # all children of the parent
                        best = max(allk, key=lambda z: pa[z])
                        per[f"all children of the parent (k={len(allk)})"].append(pb[best] - base)
                    for sch, v in per.items():
                        key = sch if not sch.startswith("all children") else "all children of the parent (k=12-20)"
                        acc[key].append(mean(v))
            if not acc:
                continue
            print(f"  {ds:<8}{gname:<28} probe m={m_probe}: " + "; ".join(f"{k}: {fmt_ci(boot_ci(v, n=2000))}" for k, v in sorted(acc.items())))
            res[f"C/{ds}/{gname}/m{m_probe}"] = {k: boot_ci(v, n=2000) for k, v in acc.items()}

# ------------------------------------------------------------------------- D. gain vs failures in the minibatch
print("\nD. Mean gain of a mutation's children (over arms) by number of imperfect items in its reflection minibatch")
for ds in ("hotpot", "ifbench"):
    raw, within = defaultdict(list), defaultdict(list)
    for node, d, muts, scores, cfg in nodes:
        if d != ds:
            continue
        ids = list(scores[next(iter(scores))])
        by_parent = defaultdict(list)
        for i, m in enumerate(muts):
            pm = mean(vec(scores, f"P{m['parent']}", ids))
            g = mean(mean(vec(scores, f"M{i}:{a}", ids)) - pm for a in m["children"])
            k = sum(1 for s in m["minibatch_scores"] if s < 1.0)
            raw[k].append(g)
            by_parent[m["parent"]].append((k, g))
        for p, lst in by_parent.items():
            pmean = mean(g for _, g in lst)
            if len({k for k, _ in lst}) > 1:
                for k, g in lst:
                    within[k].append(g - pmean)
    print(f"  {ds}: " + "; ".join(f"{k} imperfect: n {len(v)}, gain {fmt_ci(boot_ci(v))}" for k, v in sorted(raw.items())))
    print(f"  {ds} within parent (gain minus the parent's mean gain): " + "; ".join(f"{k}: n {len(v)}, {fmt_ci(boot_ci(v))}" for k, v in sorted(within.items())))
    res[f"D/{ds}"] = {str(k): boot_ci(v) for k, v in raw.items()}
    res[f"D-within/{ds}"] = {str(k): boot_ci(v) for k, v in within.items()}
(OUT / "r4.json").write_text(json.dumps(res, indent=1))
