from types import SimpleNamespace

from glitchmap.integrations.gepa_control import MapEvaluationPolicy


class Loader:
    def __init__(self, n):
        self.n = n

    def all_ids(self):
        return list(range(self.n))


def test_policy_reads_full_then_sparse_and_estimates_with_parent():
    n = 20
    full = lambda f: {i: float(f(i)) for i in range(n)}
    state = SimpleNamespace(
        prog_candidate_val_subscores=[full(lambda i: i % 2), full(lambda i: i < 10), full(lambda i: i % 3 == 0)],
        parent_program_for_candidate=[[None], [0], [0]],
    )
    pol = MapEvaluationPolicy(top=0.4, audit=0.1, warm=3)
    assert pol.get_eval_batch(Loader(n), state) == list(range(n))  # no parent known yet
    pol.on_candidate_selected({"candidate_idx": 1})
    pol.on_iteration_start({})  # any other event is a no-op
    rows = pol.get_eval_batch(Loader(n), state)
    assert len(rows) == 8 + 1 and len(set(rows)) == len(rows)
    # the child equals its parent on the rows read -> its estimate equals the parent's mean
    state.prog_candidate_val_subscores.append({i: state.prog_candidate_val_subscores[1][i] for i in rows})
    state.parent_program_for_candidate.append([1])
    assert abs(pol.get_valset_score(3, state) - 0.5) < 1e-9
    assert pol.get_best_program(state) in (0, 1, 3)
    assert pol.plans[0]["parent"] == 1 and pol.plans[0]["rows"] == 9
