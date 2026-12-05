"""X1: proposal screens PS0-PS5 re-derived from the saved children scores.

Question: the pooled "AdaMAST enricher -1.28 pp [-2.82, -0.06] over all mutations" - where does it come from?
An arm whose enricher left the reflective dataset unchanged ("inert") is one more plain sample, so its paired
difference to plain must be zero in expectation. Split every arm's paired difference by acted / inert, and
show plain_b on the same subsets. Bootstrap over mutations (4000 draws). No model call.
"""
import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rethink-replays"))
import common

def boot(v, n=4000, seed=0):
    v = list(v)
    if len(v) < 3:
        return (sum(v) / len(v) if v else float("nan"), float("nan"), float("nan"))
    rng = random.Random(seed)
    m = lambda x: sum(x) / len(x)
    bs = sorted(m([v[rng.randrange(len(v))] for _ in v]) for _ in range(n))
    return m(v), bs[int(0.025 * n)], bs[int(0.975 * n) - 1]

def f(t):
    return f"{100*t[0]:+.2f} [{100*t[1]:+.2f}, {100*t[2]:+.2f}]"

rows = []  # one per (node, ds, mutation, arm)
for node, ds, muts, scores, cfg in common.ps_nodes():
    mean = lambda k: sum(scores[k].values()) / len(scores[k])
    refl = "glm" if cfg.get("reflection_model") == "task" else ("sonnet" if node == "PS5" else "luna")
    arms = [a["name"] for a in cfg["arms"]]
    for i, m in enumerate(muts):
        par = mean(f"P{m['parent']}")
        g = {a: mean(f"M{i}:{a}") - par for a in arms}
        for pos, a in enumerate(arms):
            ch = m["children"][a]
            rows.append(dict(node=node, ds=ds, i=i, arm=a, pos=pos, kind=cfg["arms"][pos]["kind"], refl=refl,
                             acted=bool(ch.get("enriched")), failed=bool(ch.get("proposal_failed", False)),
                             same=(ch["instruction"] == m["children"]["plain"]["instruction"]),
                             g=g[a], gp=g["plain"], gb=g["plain_b"]))

print("mutations:", len({(r['node'], r['ds'], r['i']) for r in rows}))
print("\n=== A. pooled paired difference to plain, by arm (all / acted / inert) ===")
def line(name, sub):
    if not sub: return
    d = [r["g"] - r["gp"] for r in sub]
    db = [r["g"] - r["gb"] for r in sub]
    nb = [r["gb"] - r["gp"] for r in sub]
    print(f"  {name:<34} n {len(sub):>3}  arm-plain {f(boot(d)):<24} arm-plain_b {f(boot(db)):<24} plain_b-plain on the same mutations {f(boot(nb))}")
for arm in ("plain_b", "adamast", "glitchmap", "glitchmap_wide", "glitchmap_bank", "plain_bank", "glitchmap_target", "target_only"):
    sub = [r for r in rows if r["arm"] == arm]
    line(arm + " all", sub)
    if arm != "plain_b":
        line(arm + " acted", [r for r in sub if r["acted"]])
        line(arm + " inert", [r for r in sub if not r["acted"]])

print("\n=== B. every inert enricher-arm child (any arm that is not plain / plain_b and left the dataset unchanged) ===")
inert = [r for r in rows if r["arm"] not in ("plain", "plain_b") and not r["acted"]]
line("all inert children", inert)
for refl in ("luna", "glm", "sonnet"):
    line(f"  reflection {refl}", [r for r in inert if r["refl"] == refl])
for ds in ("hotpot", "ifbench"):
    line(f"  {ds}", [r for r in inert if r["ds"] == ds])
for pos in (2, 3, 4):
    line(f"  arm position {pos}", [r for r in inert if r["pos"] == pos])
print("  by node x dataset (arm-plain_b, pp):")
for node in ("PS0", "PS1", "PS2", "PS3", "PS4", "PS5"):
    for ds in ("hotpot", "ifbench"):
        sub = [r for r in inert if r["node"] == node and r["ds"] == ds]
        if sub:
            d = [r["g"] - r["gb"] for r in sub]; d2 = [r["g"] - r["gp"] for r in sub]
            print(f"    {node} {ds:<8} n {len(sub):>3}  vs plain_b {100*sum(d)/len(d):+.2f}   vs plain {100*sum(d2)/len(d2):+.2f}")
print("  cluster by mutation (mean of the inert arms of one mutation minus the mean of its two plain samples):")
by = {}
for r in inert:
    by.setdefault((r["node"], r["ds"], r["i"]), []).append(r)
dm = [sum(x["g"] for x in v) / len(v) - (v[0]["gp"] + v[0]["gb"]) / 2 for v in by.values()]
print(f"    {len(dm)} mutations: {f(boot(dm))}")
import math
m_ = sum(dm) / len(dm); s_ = math.sqrt(sum((x - m_) ** 2 for x in dm) / (len(dm) - 1)); 
print(f"    mean {100*m_:+.2f} pp, sd {100*s_:.2f}, se {100*s_/math.sqrt(len(dm)):.2f}, t = {m_/(s_/math.sqrt(len(dm))):.2f}")

print("\n=== C. proposals that failed or reproduced the parent/plain text ===")
for arm in sorted({r["arm"] for r in rows}):
    sub = [r for r in rows if r["arm"] == arm]
    print(f"  {arm:<18} n {len(sub):>3}  proposal_failed {sum(r['failed'] for r in sub):>2}  child == parent score exactly {sum(abs(r['g']) < 1e-12 for r in sub):>3}")

print("\n=== D. corrected reading: acted minus the same arm's inert level (difference of two paired means; bootstrap over mutations) ===")
for arm in ("adamast", "glitchmap"):
    sub = [r for r in rows if r["arm"] == arm]
    a = [r["g"] - r["gp"] for r in sub if r["acted"]]; b = [r["g"] - r["gp"] for r in sub if not r["acted"]]
    rng = random.Random(1); bs = []
    for _ in range(4000):
        aa = [a[rng.randrange(len(a))] for _ in a]; bb = [b[rng.randrange(len(b))] for _ in b]
        bs.append(sum(aa) / len(aa) - sum(bb) / len(bb))
    bs.sort()
    print(f"  {arm:<10} acted {100*sum(a)/len(a):+.2f} (n {len(a)})  inert {100*sum(b)/len(b):+.2f} (n {len(b)})  acted-inert {100*(sum(a)/len(a)-sum(b)/len(b)):+.2f} [{100*bs[100]:+.2f}, {100*bs[3899]:+.2f}]")

print("\n=== E. noise of one child's 60-row score: sd of plain_b - plain over all mutations, by dataset ===")
for ds in ("hotpot", "ifbench"):
    d = [r["gb"] - r["gp"] for r in rows if r["arm"] == "plain_b" and r["ds"] == ds]
    m_ = sum(d) / len(d); s_ = math.sqrt(sum((x - m_) ** 2 for x in d) / (len(d) - 1))
    print(f"  {ds:<8} n {len(d)}  sd {100*s_:.2f} pp  -> se of a paired mean over n mutations = {100*s_:.2f}/sqrt(n); 80 % power at 5 % two-sided for +1.0 pp needs n = {int((2.8*s_/0.01)**2)+1}")
