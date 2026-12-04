"""Causal, self-consistent replay of sparse-reading policies over saved runs whose candidates were all read in full.

For every candidate after the warm ones, a policy sees only what it would have seen in a run that had used it from the
start (earlier candidates' planned rows and their completed vectors), chooses rows, reads them from the saved full
vector, and estimates the full mean. Truth is the saved full mean.

Planners  : "var"    top share by pool variance of the values read (the library), + random audit of the rest
            "random" same number of rows, uniform
            "pred"   top share by the predictive variance of THIS child's outcome given its parent's (completed) value
                     and the pool's solve rate, + random audit of the rest
Estimators: "parent" unread rows copied from the parent's completed vector (the library)
            "calib"  unread rows = E[child | parent value, pool solve rate], a 2 x 5 table learned from rows read earlier
                     in the same run on top of a prior table from OTHER benchmarks (leave-one-benchmark-out)
            shift=l  add l x (mean residual on the audit rows) to every unread row (l = 1: stratified, unbiased for the
                     rest stratum; l = 0: none)
"""
from __future__ import annotations

import math

import numpy as np

BINS = np.array([1e-9, 0.25, 0.75, 1 - 1e-9])  # pool-rate bins: 0 | (0,.25] | (.25,.75] | (.75,1) | 1


def pool_bin(p):
    return np.searchsorted(BINS, p, side="left")


def flip_table(runs, warm=1):
    """Counts for E[child | parent in {fail, pass}, pool-rate bin] from full matrices (binary and graded alike:
    graded values are split fractionally). Returns (num[2,5], den[2,5])."""
    num, den = np.zeros((2, 5)), np.zeros((2, 5))
    for r in runs:
        S, par = r["S"], r["parents"]
        for c in range(max(1, warm), len(S)):
            p = par[c]
            if p is None or np.isnan(S[c]).any() or np.isnan(S[p]).any():
                continue
            pool = S[:c].mean(0)
            b = pool_bin(pool)
            w1 = np.clip(S[p], 0.0, 1.0)  # weight of "parent passed"
            y = np.clip(S[c], 0.0, 1.0)
            for k in range(5):
                m = b == k
                num[1, k] += (w1[m] * y[m]).sum()
                den[1, k] += w1[m].sum()
                num[0, k] += ((1 - w1[m]) * y[m]).sum()
                den[0, k] += (1 - w1[m]).sum()
    return num, den


class Replay:
    def __init__(self, run, *, planner="var", estimator="parent", top=0.4, audit=0.1, warm=3, shift=0.0, seed=0,
                 prior=None, prior_strength=20.0, pass_score=1.0):
        self.S = run["S"]
        self.par = run["parents"]
        self.K, self.n = self.S.shape
        self.planner, self.estimator, self.top, self.audit, self.warm, self.shift = planner, estimator, top, audit, warm, shift
        self.rng = np.random.default_rng(seed)
        self.read = np.zeros((self.K, self.n), dtype=bool)
        self.vec = np.full((self.K, self.n), np.nan)
        self.var_est = np.zeros(self.K)  # predicted variance of the estimate (calib only)
        self.est = np.full(self.K, np.nan)
        self.rows = np.zeros(self.K, dtype=int)
        self.is_audit = np.zeros((self.K, self.n), dtype=bool)
        self.audit_hist: list = []
        self.lam = np.zeros(self.K)
        self.lo = float(min(0.0, np.nanmin(self.S)))  # graded metrics below 0 (PUPA) are not clipped at 0
        pn, pd = prior if prior is not None else (np.zeros((2, 5)), np.zeros((2, 5)))
        base = np.where(pd > 0, pn / np.maximum(pd, 1e-9), 0.5)
        self.t_num = base * prior_strength
        self.t_den = np.full((2, 5), prior_strength)
        if prior is None:  # weak symmetric prior: keep the parent's value
            self.t_num = np.array([[0.05] * 5, [0.95] * 5]) * 2.0
            self.t_den = np.full((2, 5), 2.0)

    # -- pool statistics over the values actually read
    def pool_stats(self, c):
        R = self.read[:c]
        cnt = R.sum(0)
        X = np.where(R, self.S[:c], 0.0)
        mean = X.sum(0) / np.maximum(cnt, 1)
        var = np.where(R, (self.S[:c] - mean) ** 2, 0.0).sum(0) / np.maximum(cnt, 1)
        var = np.where(cnt < 2, np.inf, var)
        return mean, var, cnt

    def q(self, pv, pool):
        """E[child value | parent completed value pv, pool solve rate]."""
        T = self.t_num / self.t_den
        b = pool_bin(pool)
        w = np.clip(pv, 0.0, 1.0)
        return w * T[1, b] + (1 - w) * T[0, b]

    def learn(self, c, pv, pool):
        m = self.read[c]
        b = pool_bin(pool[m])
        y, w1 = np.clip(self.S[c][m], 0.0, 1.0), np.clip(pv[m], 0.0, 1.0)
        for k in range(5):
            mk = b == k
            self.t_num[1, k] += (w1[mk] * y[mk]).sum()
            self.t_den[1, k] += w1[mk].sum()
            self.t_num[0, k] += ((1 - w1[mk]) * y[mk]).sum()
            self.t_den[0, k] += (1 - w1[mk]).sum()

    def step(self, c):
        p = self.par[c]
        if c < self.warm or p is None:
            self.read[c] = True
            self.vec[c] = self.S[c]
            self.est[c] = self.S[c].mean()
            self.rows[c] = self.n
            if p is not None and self.estimator == "calib":
                pool, _, _ = self.pool_stats(c)
                self.learn(c, self.vec[p], pool)
            return
        pool, var, cnt = self.pool_stats(c)
        pv = self.vec[p]
        n = self.n
        k = min(n, round(self.top * n))
        a = round(self.audit * (1 - self.top) * n)  # as MapEvaluationPolicy passes audit * (1 - top)
        tie = self.rng.random(n)
        if self.planner == "random":
            order = np.argsort(tie)
            head, rest = order[: k + a], order[k + a :]
            aud = np.array([], dtype=int)
            aud_for_shift = head
        else:
            if self.planner == "var":
                key = var
            else:  # "pred": predictive variance of this child's outcome
                qq = self.q(pv, pool)
                key = qq * (1 - qq)
            order = np.lexsort((tie, -key))
            head, rest = order[:k], order[k:]
            aud = self.rng.choice(rest, size=min(a, len(rest)), replace=False) if a else np.array([], dtype=int)
            aud_for_shift = aud
        rows = np.concatenate([head, aud]).astype(int)
        self.read[c, rows] = True
        self.is_audit[c, aud] = True
        self.rows[c] = len(rows)
        unread = ~self.read[c]
        base = self.q(pv, pool) if self.estimator == "calib" else pv
        vec = np.where(self.read[c], self.S[c], base)
        lam, r, s2 = 0.0, 0.0, 0.0
        if self.shift and len(aud_for_shift) > 1:
            res = self.S[c][aud_for_shift] - base[aud_for_shift]
            r = float(res.mean())
            s2 = float(res.var(ddof=1)) / len(res) + 1e-12  # sampling variance of the audit mean
            if self.shift == "js":  # positive-part James-Stein: believe the audit only beyond its own noise
                lam = max(0.0, 1.0 - s2 / (r * r)) if r != 0 else 0.0
            elif self.shift == "eb":  # empirical Bayes: tau^2 from this run's earlier audit residuals
                hist = self.audit_hist
                tau2 = max(0.0, float(np.mean([h[0] ** 2 - h[1] for h in hist]))) if len(hist) >= 2 else max(0.0, r * r - s2)
                lam = tau2 / (tau2 + s2)
            else:
                lam = float(self.shift)
            self.audit_hist.append((r, s2))
            vec = np.where(unread, np.clip(base + lam * r, self.lo, 1.0), vec)
        self.lam[c] = lam
        self.vec[c] = vec
        self.est[c] = vec.mean()
        if self.estimator == "calib":
            self.var_est[c] = float((base[unread] * (1 - base[unread])).sum()) / n**2
            self.learn(c, pv, pool)

    def run(self):
        for c in range(self.K):
            self.step(c)
        return self


def metrics(rp: Replay):
    S = rp.S
    truth = S.mean(1)
    late = [c for c in range(rp.K) if rp.rows[c] < rp.n]
    if not late:
        return None
    err = rp.est[late] - truth[late]
    order = np.argsort(-rp.est, kind="stable")
    top3 = order[:3]
    pick = top3[np.argmax(truth[top3])]  # top 3 by estimate completed, best real returned
    real_rank = np.argsort(-truth, kind="stable")
    z = [(rp.est[c] - truth[c]) / math.sqrt(rp.var_est[c]) for c in late if rp.var_est[c] > 0]
    return {
        "n_late": len(late), "rows": float(rp.rows[late].mean() / rp.n), "se": float((err**2).sum()), "sum_err": float(err.sum()),
        "abs": float(np.abs(err).sum()), "in_top3": bool(pick in real_rank[:3]), "regret": float(truth.max() - truth[pick]),
        "regret_argmax": float(truth.max() - truth[order[0]]),
        "leader_err": float(rp.est[real_rank[0]] - truth[real_rank[0]]) if real_rank[0] in late else None,
        "z": z, "err": err.tolist(),
    }
