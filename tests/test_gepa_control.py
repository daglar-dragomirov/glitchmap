import random
from types import SimpleNamespace

from glitchmap.integrations.gepa_control import CarriedMapPolicy, MapEvaluationPolicy
from glitchmap.taskmap import TaskMap


class Loader:
    def __init__(self, n):
        self.n = n

    def all_ids(self):
        return list(range(self.n))


class State(SimpleNamespace):
    """The parts of GEPAState the policies touch, with GEPA's order: add the candidate, then ask for its score."""

    def __init__(self, subs, parents):
        super().__init__(prog_candidate_val_subscores=subs, parent_program_for_candidate=parents, i=0, fronts={})

    def _update_pareto_front_for_val_id(self, row, score, idx, output, run_dir, it):
        self.fronts.setdefault(row, set()).add(idx)

    def add(self, scores, parent):
        self.prog_candidate_val_subscores.append(dict(scores))
        self.parent_program_for_candidate.append([parent])
        return len(self.prog_candidate_val_subscores) - 1


def full(n, f):
    return {i: float(f(i)) for i in range(n)}


def test_policy_reads_full_then_sparse_and_estimates_with_parent():
    n = 20
    state = State(
        [full(n, lambda i: i % 2), full(n, lambda i: i < 10), full(n, lambda i: i % 3 == 0)], [[None], [0], [0]]
    )
    pol = MapEvaluationPolicy(top=0.4, audit=0.1, warm=3)
    assert pol.get_eval_batch(Loader(n), state) == list(range(n))  # no parent known yet
    pol.on_candidate_selected({"candidate_idx": 1})
    pol.on_iteration_start({})  # any other event is a no-op
    rows = pol.get_eval_batch(Loader(n), state)
    assert len(rows) == 8 + 1 and len(set(rows)) == len(rows)
    # the child equals its parent on the rows read -> its estimate equals the parent's mean
    idx = state.add({i: state.prog_candidate_val_subscores[1][i] for i in rows}, 1)
    assert abs(pol.get_valset_score(idx, state) - 0.5) < 1e-9
    assert pol.get_best_program(state) in (0, 1, 3)
    assert pol.plans[0]["parent"] == 1 and pol.plans[0]["rows"] == 9
    # defect 9 (2026-12-04): GEPA's aggregate (and so best_idx) must be the estimate, not the raw mean of the rows read
    assert len(state.prog_candidate_val_subscores[idx]) == n and len(pol.read_rows[idx]) == 9
    agg = sum(state.prog_candidate_val_subscores[idx].values()) / n
    assert abs(agg - 0.5) < 1e-9
    assert state.fronts == {}  # impute_fronts is off by default


def test_raw_subset_mean_no_longer_wins():
    """A child read on its parent's hard rows only, solving them, has a high raw mean but a modest estimate."""
    n = 20
    seed = full(n, lambda i: i < 15)  # 75 %
    state = State([seed, dict(seed), dict(seed)], [[None], [0], [0]])
    pol = MapEvaluationPolicy(top=0.25, audit=0.0, warm=3)
    pol.get_eval_batch(Loader(n), state)
    pol.on_candidate_selected({"candidate_idx": 0})
    rows = pol.get_eval_batch(Loader(n), state)
    idx = state.add({i: 1.0 for i in rows}, 0)
    est = pol.get_valset_score(idx, state)
    assert est < 0.95 and pol.get_best_program(state) == idx
    assert sum(state.prog_candidate_val_subscores[idx].values()) / n == est  # what GEPAResult.best_idx reads


def test_carried_policy_plans_from_the_map_and_fills_fronts():
    n = 40
    tm = TaskMap()
    rng = random.Random(0)
    for i in range(n):
        p = 0.0 if i < 10 else (1.0 if i < 25 else 0.5)  # 10 dead, 15 settled, 15 contested
        for c in range(12):
            tm.observe("val", i, float(rng.random() < p), run="old")
    seed = {i: (0.0 if i < 10 else 1.0 if i < 25 else float(i % 2)) for i in range(n)}
    state = State([seed], [[None]])
    pol = CarriedMapPolicy(tm, run_id="new", audit=0.2, min_audit=4)
    assert pol.get_eval_batch(Loader(n), state) == list(range(n))  # seed: full read
    assert abs(pol.get_valset_score(0, state) - sum(seed.values()) / n) < 1e-9
    pol.on_candidate_selected({"candidate_idx": 0})
    rows = pol.get_eval_batch(Loader(n), state)  # first proposal already planned: no warm-up
    assert set(range(25, 40)) <= set(rows) and len(rows) < n
    idx = state.add({i: seed[i] for i in rows}, 0)
    assert abs(pol.get_valset_score(idx, state) - sum(seed.values()) / n) < 1e-9
    assert len(state.prog_candidate_val_subscores[idx]) == n
    unread = set(range(n)) - set(rows)
    assert unread and all(idx in state.fronts[r] for r in unread)  # the child is on every imputed row's front
    assert all(r not in state.fronts for r in rows)
    assert tm.stats["val"][30].runs == {"old", "new"}  # rows read in this run enter the map
