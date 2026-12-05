"""X2: does the AdaMAST judge fire more on failed rollouts than on perfect ones?

Data: the exact replication of the GEPA team's pipeline (gepa-named-failure-modes, AdaMAST taxonomy and judge,
IFBench, GLM 5.3 Flash for every role), docs/rethink-replays/data/replica/ifbench-taxonomy-seed{1,2,3}.
The judge is score-blind and judges every parent rollout of a reflection minibatch (5 rows).
judge_cache.jsonl: one line per new (candidate, example) pair. run_log.json: per iteration the parent index, the 5
training ids and the parent's scores on them.

Join (no ids are shared between the two files, so it is reconstructed and checked):
  1. candidate_key <-> parent index by order of first appearance; accepted for a parent only if the number of
     cache lines equals the number of first-seen (parent, id) pairs (a judge failure leaves no line: such parents
     are dropped).
  2. inside a parent, cache lines are cut into the iteration blocks in order (the 5 judge calls of a minibatch run
     concurrently, so the order INSIDE a block is unknown).
  3. training id <-> trace_id is solved by intersecting blocks that share a training id; the solution is verified
     (every later occurrence of the id must contain its trace_id).
Reported: (a) exact rates on the rollouts whose id is resolved; (b) assignment-free bounds per block
(min/max number of perfect rollouts that carry a code, from the block's counts alone). No model call.
"""
import json, math
from collections import Counter, defaultdict
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "rethink-replays" / "data" / "replica"

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (c - h) / d, (c + h) / d

resolved, blocks_all = [], []
for seed in ("seed1", "seed2", "seed3"):
    d = R / f"ifbench-taxonomy-{seed}"
    cache = [json.loads(x) for x in (d / "judge_cache.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    log = json.loads((d / "run_log.json").read_text(encoding="utf-8"))
    # first-seen pairs per parent, by iteration
    per_parent, seen, order = defaultdict(list), set(), []
    for it in log:
        for t in it.get("tasks") or [it]:
            p = t.get("parent_idx", it.get("selected_program_candidate"))
            new = [(i, s) for i, s in zip(t["subsample_ids"], t["subsample_scores"]) if (p, i) not in seen]
            for i, _ in new: seen.add((p, i))
            if p not in order: order.append(p)
            if new: per_parent[p].append(new)
    keys = list(dict.fromkeys(c["candidate_key"] for c in cache))
    lines = defaultdict(list)
    for c in cache: lines[c["candidate_key"]].append(c)
    print(f"{seed}: parents in order {order}; candidate keys {len(keys)}")
    if len(keys) != len(order):
        print("   number of keys differs from number of parents: seed skipped"); continue
    blocks = []
    for p, k in zip(order, keys):
        n_pairs = sum(len(b) for b in per_parent[p])
        if n_pairs != len(lines[k]):
            print(f"   parent {p}: {len(lines[k])} cache lines vs {n_pairs} pairs -> dropped (judge failure inside)"); continue
        pos = 0
        for b in per_parent[p]:
            blocks.append((p, b, lines[k][pos:pos + len(b)])); pos += len(b)
    # solve id <-> trace_id
    cand = {}
    for p, b, ls in blocks:
        tids = {c["trace_id"] for c in ls}
        for i, _ in b:
            cand[i] = (cand[i] & tids) if i in cand else set(tids)
    changed = True
    while changed:  # propagate singletons inside blocks
        changed = False
        for p, b, ls in blocks:
            fixed = {next(iter(cand[i])) for i, _ in b if len(cand[i]) == 1}
            for i, _ in b:
                if len(cand[i]) > 1 and cand[i] & fixed:
                    cand[i] -= fixed; changed = True
    bad = sum(len(v) == 0 for v in cand.values())
    print(f"   blocks kept {len(blocks)}; ids {len(cand)}, resolved {sum(len(v) == 1 for v in cand.values())}, contradictions {bad}")
    for p, b, ls in blocks:
        by_tid = {c["trace_id"]: c for c in ls}
        for i, s in b:
            if len(cand[i]) == 1:
                resolved.append((seed, s, by_tid[next(iter(cand[i]))]))
        blocks_all.append((seed, [s for _, s in b], ls))

print(f"\n(a) rollouts with a resolved id: {len(resolved)}")
perf = [c for _, s, c in resolved if s >= 1.0]; fail = [c for _, s, c in resolved if s < 1.0]
kp = sum(bool(c["occurrences"]) for c in perf); kf = sum(bool(c["occurrences"]) for c in fail)
a, b = wilson(kp, len(perf)), wilson(kf, len(fail))
print(f"  judge names >= 1 failure code on a PERFECT rollout (score 1.0): {kp}/{len(perf)} = {100*a[0]:.1f} % [{100*a[1]:.1f}, {100*a[2]:.1f}]")
print(f"  judge names >= 1 failure code on an IMPERFECT rollout (< 1.0):  {kf}/{len(fail)} = {100*b[0]:.1f} % [{100*b[1]:.1f}, {100*b[2]:.1f}]")
print(f"  codes per rollout: perfect {sum(len(c['occurrences']) for c in perf)/max(1,len(perf)):.2f}, imperfect {sum(len(c['occurrences']) for c in fail)/max(1,len(fail)):.2f}")
names = {o["code"]: o["name"] for c in perf + fail for o in c["occurrences"]}
codes = Counter(code for c in perf + fail for code in {o["code"] for o in c["occurrences"]})
print(f"  {'code':<6}{'name':<46}{'imperfect':>11}{'perfect':>10}{'lift pp':>9}  lower95")
for code, n in codes.most_common():
    f1 = sum(any(o["code"] == code for o in c["occurrences"]) for c in fail)
    p1 = sum(any(o["code"] == code for o in c["occurrences"]) for c in perf)
    wf, wp = wilson(f1, len(fail)), wilson(p1, len(perf))
    lift = wf[0] - wp[0]; lo = lift - math.sqrt((wf[0] - wf[1]) ** 2 + (wp[2] - wp[0]) ** 2)
    print(f"  {code:<6}{names[code][:44]:<46}{f1:>5}/{len(fail):<5}{p1:>4}/{len(perf):<5}{100*lift:>+8.1f}  {100*lo:+.1f}{'  <- would pass a lift test' if lo > 0 else ''}")

print("\n(b) assignment-free bounds per minibatch block (the order inside a block is unknown)")
for which in ("seed1", "all kept blocks"):
    sub = [x for x in blocks_all if which != "seed1" or x[0] == "seed1"]
    P = F = lo = hi = 0
    for _, scores, ls in sub:
        p = sum(s >= 1.0 for s in scores); f = sum(bool(c["occurrences"]) for c in ls); n = len(scores)
        P += p; F += f; lo += max(0, p + f - n); hi += min(p, f)
    N = sum(len(s) for _, s, _ in sub)
    print(f"  {which}: {len(sub)} blocks, {N} rollouts; perfect {P}; with >= 1 code {F}")
    print(f"     perfect rollouts that carry >= 1 code: between {lo} and {hi}  ->  {100*lo/P:.1f} % .. {100*hi/P:.1f} % of perfect rollouts")
    print(f"     imperfect rollouts that carry >= 1 code: between {F-hi} and {F-lo} ->  {100*(F-hi)/(N-P):.1f} % .. {100*(F-lo)/(N-P):.1f} % of imperfect rollouts")
print("  seed1 is the run whose join is verified (13 keys = 13 parents; its 3 judge failures = the 3 dropped parents).")
print("  In seeds 2-3 two parents have MORE cache lines than pairs, so their join is not verified: quote seed1.")
