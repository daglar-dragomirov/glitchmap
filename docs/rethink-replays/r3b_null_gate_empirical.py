"""R3b. GEPA's minibatch gate under the null, measured directly (no Bernoulli model).

The same saved candidate has 2-5 independent evaluations on the same 60 items (R3). Take evaluation A as "the parent
on the minibatch" and evaluation B of the SAME program as "the child": the share of minibatches (with at least one
imperfect item in A, as GEPA requires) on which B's sum is strictly higher is the pass rate of a child that changed
nothing. Then the same with a confirmation step: the imperfect items of the minibatch must be imperfect again in a
third evaluation C of the parent (one extra rollout per failed item) - a 'stable failure' gate.
No model call.
"""

from __future__ import annotations

import itertools
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, load, mean, ps_nodes, val_vec

evals = defaultdict(list)
for node, ds, muts, scores, cfg in ps_nodes():
    if node == "PS5":
        continue
    for key, sc in scores.items():
        if key.startswith("P"):
            evals[(ds, int(key[1:]))].append(list(sc.values()))
for ds in ("hotpot", "ifbench"):
    st = load(DATA / "luna" / "runs" / ds / "gepa-s0" / "gepa" / "state.json")
    for (d, p), lst in list(evals.items()):
        if d == ds:
            v = val_vec(st, p)
            lst.append([v[i] for i in range(60)])

rng = random.Random(0)
for ds in ("hotpot", "ifbench"):
    for mb in (3, 5):
        plain = defaultdict(lambda: [0, 0])
        conf = defaultdict(lambda: [0, 0])
        skipped_flaky = [0, 0]
        for (d, p), lst in evals.items():
            if d != ds or len(lst) < 2:
                continue
            for ia, ib in itertools.permutations(range(len(lst)), 2):
                A, B = lst[ia], lst[ib]
                others = [lst[j] for j in range(len(lst)) if j not in (ia, ib)]
                for _ in range(400):
                    idx = rng.sample(range(60), mb)
                    k = sum(1 for i in idx if A[i] < 1.0)
                    if k == 0:
                        continue
                    passed = sum(B[i] for i in idx) > sum(A[i] for i in idx) + 1e-9
                    plain[min(k, 3)][0] += 1
                    plain[min(k, 3)][1] += passed
                    plain["any"][0] += 1
                    plain["any"][1] += passed
                    if others:
                        C = rng.choice(others)
                        stable = all(C[i] <= A[i] + 1e-9 for i in idx if A[i] < 1.0)  # every failed item fails again
                        skipped_flaky[0] += 1
                        skipped_flaky[1] += not stable
                        if stable:
                            conf[min(k, 3)][0] += 1
                            conf[min(k, 3)][1] += passed
                            conf["any"][0] += 1
                            conf["any"][1] += passed
        if not plain["any"][0]:
            continue
        line = f"{ds:<8} minibatch {mb}: null pass rate " + ", ".join(
            f"{k} imperfect: {100 * plain[k][1] / plain[k][0]:.0f} %" for k in (1, 2, 3) if plain[k][0] > 200) + f"; all: {100 * plain['any'][1] / plain['any'][0]:.0f} %"
        if conf["any"][0]:
            line += " | with confirmed (stable) failures: " + ", ".join(
                f"{k}: {100 * conf[k][1] / conf[k][0]:.0f} %" for k in (1, 2, 3) if conf[k][0] > 200) + f"; all: {100 * conf['any'][1] / conf['any'][0]:.0f} %" \
                + f"; minibatches discarded as flaky: {100 * skipped_flaky[1] / skipped_flaky[0]:.0f} %"
        print(line)
