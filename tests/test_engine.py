"""End to end with a scripted model: induce -> certify -> diagnose -> plan -> causal outcome -> online update."""

from glitchmap import Config, Glitchmap, Planner, ScriptedLLM, Step, Trace
from glitchmap.causal import causal_check
from glitchmap.integrations.gepa import GlitchmapEnricher
from glitchmap.types import ModeStatus

UNIT = {
    "name": "Wrong unit",
    "definition": "The answer is given in the wrong unit.",
    "check": "Does the final answer carry a unit other than the one asked?",
    "axis": "role",
    "roles": ["answer"],
    "evidence": ["WRONG_UNIT"],
    "repair_hint": "Restate the unit asked for before answering.",
}
NOISE = {
    "name": "Verbose answer",
    "definition": "The answer is long.",
    "check": "Is it long?",
    "axis": "system",
    "roles": [],
    "evidence": ["noise"],
}


def respond(system, user, schema, temperature):
    if schema == "Proposal":
        if "PROPOSALS:" in user or "[analyst" in user:
            return {"modes": [UNIT, NOISE]}
        if "no catalog mode covered" in system:
            return {
                "modes": [
                    {"name": "Mystery", "definition": "d", "check": "c?", "axis": "role", "evidence": ["MYSTERY"]}
                ]
            }
        return {"modes": [UNIT, NOISE]}
    if schema == "JudgeOut":
        run = user.split("RUN:\n", 1)[1]
        findings, unc = [], []
        if "WRONG_UNIT" in run:
            findings.append({"mode_id": "M.1", "component": "answer", "evidence": "WRONG_UNIT", "confidence": 0.9})
        if "noise" in run:
            findings.append({"mode_id": "M.2", "component": None, "evidence": "noise", "confidence": 0.5})
        if "MYSTERY" in run:
            unc.append({"description": "something odd", "evidence": "MYSTERY"})
        if "HALLUCINATE" in run:
            findings.append({"mode_id": "M.1", "evidence": "text that is not in the run", "confidence": 0.9})
        return {"findings": findings, "uncovered": unc, "none_apply": not findings and not unc}
    if schema == "_Refined":
        return {"definition": "refined", "check": "refined?", "not_when": ""}
    raise AssertionError(schema)


def world(n=24, offset=0):
    ts = []
    for i in range(offset, offset + n):
        fail = i % 2 == 0
        noise = " noise" if i % 3 == 0 else ""
        out = ("42 WRONG_UNIT" if fail else "42 km") + noise
        for form in ("pipeline", "agent"):
            score = 0.0 if (fail and form == "pipeline") else 1.0
            o = out if score == 0.0 else "42 km" + noise
            ts.append(
                Trace(
                    trace_id=f"{i}-{form}",
                    input_key=f"q{i}",
                    form=form,
                    inputs=f"distance {i}?",
                    output=o,
                    score=score,
                    gold="42 km",
                    steps=[Step(component="answer", output=o)],
                )
            )
    return ts


def make_gm():
    llm = ScriptedLLM(respond)
    return Glitchmap(llm, task="unit", config=Config(cert_rounds=1, max_workers=2))


def test_fit_certifies_discriminative_mode_only():
    gm = make_gm()
    tax = gm.fit(world(24), cert_traces=world(24, offset=100))
    assert tax.get("M.1").status == ModeStatus.CERTIFIED
    assert tax.get("M.1").stats.lift_ci[0] > 0
    assert tax.get("M.2").status in (ModeStatus.RETIRED, ModeStatus.PROVISIONAL)  # fires on passing runs too
    rep = gm.reports[-1]
    assert rep.coverage == 1.0 and rep.n_failed == 12
    assert tax.get("M.1").stats.by_form == {"pipeline": 1.0}
    assert any(e.action == "add" for e in tax.lineage)


def test_diagnose_plan_and_outcome():
    gm = make_gm()
    gm.fit(world(24), cert_traces=world(24, offset=100))
    batch = world(10, offset=200)
    batch.append(
        Trace(
            trace_id="h",
            input_key="qh",
            output="HALLUCINATE",
            score=0.0,
            steps=[Step(component="answer", output="HALLUCINATE")],
        )
    )
    diags = gm.diagnose(batch)
    byid = {d.trace_id: d for d in diags}
    assert byid["200-pipeline"].mode_ids() == {"M.1", "M.2"} or "M.1" in byid["200-pipeline"].mode_ids()
    assert byid["200-agent"].skipped == "passed"
    assert byid["h"].mode_ids() == set()  # hallucinated evidence rejected
    gm.planner = Planner(allow_none=False)
    plan = gm.plan(batch, diags, components=["answer"])
    assert plan.mode_id == "M.1" and plan.component == "answer"
    assert "Wrong unit" in plan.feedback and "42 km" in plan.feedback  # contrast span shown
    parent = {t.input_key: t.score for t in batch if t.form == "pipeline"}
    child = {k: (1.0 if k in plan.target_items else v) for k, v in parent.items()}
    v = gm.record_outcome(plan, parent, child)
    assert v.verdict in ("fixed", "inconclusive") and v.targeted_delta == 1.0
    assert gm.taxonomy.get("M.1").stats.fix_successes == 1


def test_none_arm_wins_after_repeated_failures():
    gm = make_gm()
    gm.fit(world(24), cert_traces=world(24, offset=100))
    gm.taxonomy.get("M.1").stats.fix_failures = 50
    gm.planner = Planner(seed=1)
    gm.planner.none_wins = 50
    batch = world(10, offset=300)
    plan = gm.plan(batch, gm.diagnose(batch))
    assert plan.mode_id is None


def test_online_adds_candidate_from_uncovered():
    gm = make_gm()
    gm.cfg.online_min_uncovered = 2
    gm.fit(world(8), cert_traces=world(8, offset=100))
    batch = [
        Trace(
            trace_id=f"m{i}",
            input_key=f"m{i}",
            output="MYSTERY",
            score=0.0,
            steps=[Step(component="answer", output="MYSTERY")],
        )
        for i in range(3)
    ]
    added = gm.observe(batch, gm.diagnose(batch))
    new = [gm.taxonomy.get(a) for a in added]
    assert new and new[0].origin == "online" and new[0].status == ModeStatus.CANDIDATE
    assert gm.needs_certification()


def test_causal_harm():
    v = causal_check(
        "M.1",
        {"a": 0, "b": 0, "c": 0, "d": 1, "e": 1, "f": 1},
        {"a": 1, "b": 1, "c": 1, "d": 0, "e": 0, "f": 0},
        {"a", "b", "c"},
    )
    assert v.verdict == "harm" and v.did == 2.0


def test_gepa_enricher_routes_plan():
    gm = make_gm()
    gm.fit(world(24), cert_traces=world(24, offset=100))
    gm.planner = Planner(allow_none=False)

    class Batch:
        trajectories = [
            {"instance_id": f"z{i}", "module_calls": [{"component": "answer", "output": o}], "output": o}
            for i, o in enumerate(["42 WRONG_UNIT", "42 km", "42 WRONG_UNIT", "42 WRONG_UNIT"])
        ]
        scores = [0.0, 1.0, 0.0, 0.0]

    ds = {"answer": [{"Inputs": "x", "Feedback": "wrong"} for _ in range(4)]}
    enr = GlitchmapEnricher(gm, log=lambda m: None)
    out = enr(candidate={"answer": "instr"}, eval_batch=Batch(), components_to_update=["answer"], reflective_dataset=ds)
    assert "failure_modes" in out["answer"][0] and "priority_fix" in out["answer"][0]
    assert "failure_modes" not in out["answer"][1]


def test_enricher_fails_soft():
    class Boom:
        cfg = Config()

        def diagnose(self, traces):
            raise RuntimeError("down")

    ds = {"a": [{"x": 1}]}
    out = GlitchmapEnricher(Boom(), log=lambda m: None)(
        candidate={},
        eval_batch=type("B", (), {"trajectories": [{"instance_id": "1"}], "scores": [0.0]})(),
        components_to_update=["a"],
        reflective_dataset=ds,
    )
    assert out is ds


def test_cli_fit_and_diagnose(tmp_path):
    from glitchmap.cli import main

    t, c = tmp_path / "t.jsonl", tmp_path / "c.jsonl"
    t.write_text("\n".join(x.model_dump_json() for x in world(12)), encoding="utf-8")
    c.write_text("\n".join(x.model_dump_json() for x in world(12, offset=100)), encoding="utf-8")
    tax, out = tmp_path / "tax.json", tmp_path / "d.jsonl"
    fac = lambda: ScriptedLLM(respond)
    assert main(["fit", "--traces", str(t), "--cert", str(c), "--out", str(tax)], llm_factory=fac) == 0
    assert main(["diagnose", "--taxonomy", str(tax), "--traces", str(c), "--out", str(out)], llm_factory=fac) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 24 and any('"M.1"' in x for x in lines)


def test_dspy_segmentation_and_outcome_callback():
    from types import SimpleNamespace

    from glitchmap.integrations.gepa import segment_dspy_batch

    class Sig:
        input_fields = {"question": 1}
        output_fields = {"answer": 1}

    class Pred:
        signature = Sig()

    class Ex(dict):
        def inputs(self):
            return {"question": self["question"]}

    trajs = [
        {
            "example": Ex(question=f"q{i}"),
            "prediction": {"answer": "42 WRONG_UNIT" if i else "42 km"},
            "trace": [(Pred(), {"question": f"q{i}"}, {"answer": "42 WRONG_UNIT" if i else "42 km"})],
        }
        for i in range(3)
    ]
    batch = segment_dspy_batch(
        SimpleNamespace(trajectories=trajs, scores=[1.0, 0.0, 0.0]),
        {(("question",), ("answer",)): "answer"},
        feedback=lambda ex, p: "wrong unit",
    )
    assert batch.trajectories[1]["module_calls"][0]["component"] == "answer"
    assert batch.trajectories[1]["feedback"] == "wrong unit"
    gm = make_gm()
    gm.fit(world(24), cert_traces=world(24, offset=100))
    gm.planner = Planner(allow_none=False)
    enr = GlitchmapEnricher(
        gm, log=lambda m: None, preprocess=lambda b: segment_dspy_batch(b, {(("question",), ("answer",)): "answer"})
    )
    enr(
        candidate={"answer": "x"},
        eval_batch=SimpleNamespace(trajectories=trajs, scores=[1.0, 0.0, 0.0]),
        components_to_update=["answer"],
        reflective_dataset={"answer": [{}, {}, {}]},
    )
    assert enr.pending is not None and enr.last_plan.mode_id == "M.1"
    cb = enr.callback()
    cb.on_evaluation_end({"candidate_idx": 0, "scores": [1, 1, 1], "is_seed_candidate": True})
    assert enr.pending is not None  # parent eval ignored
    cb.on_evaluation_end({"candidate_idx": None, "scores": [1.0, 1.0, 1.0], "is_seed_candidate": False})
    assert enr.pending is None and enr.plans[-1]["delta"] == 2.0


def test_feedback_contrast_pairs(make):
    from glitchmap import build_pairs

    t = make(1, score=0.0, out="some text")
    t.meta["feedback"] = "Constraint 'lowercase' violated"
    p = build_pairs([t])
    assert p and p[0].reference_kind == "feedback"


def test_signal_needs_lift():
    """A signal firing on passing runs as often as on failing ones is not certified and not planned on."""
    gm = make_gm()
    tr = world(24)
    for t in tr:  # every run 'refuses' -> no discrimination
        t.output = "I cannot do that. " + t.output
        t.steps[0].output = t.output
    gm.fit(tr, cert_traces=tr)
    assert gm.taxonomy.get("SYS.refusal").status == ModeStatus.PROVISIONAL
    assert gm.taxonomy.get("SYS.empty").status == ModeStatus.PROVISIONAL  # never fired


def test_online_candidate_gets_certified_inside_the_enricher():
    gm = make_gm()
    gm.cfg.online_min_uncovered = 2
    gm.fit(world(8), cert_traces=world(8, offset=100))
    mystery = ["42 MYSTERY", "42 km", "42 MYSTERY", "42 km"]

    class Batch:
        trajectories = [
            {"instance_id": f"y{i}", "module_calls": [{"component": "answer", "output": o}], "output": o}
            for i, o in enumerate(mystery)
        ]
        scores = [0.0, 1.0, 0.0, 1.0]

    import re

    def respond_online(system, user, schema, temperature):  # the judge also knows a learned "Mystery" mode
        out = respond(system, user, schema, temperature)
        if schema == "JudgeOut" and "MYSTERY" in user.split("RUN:\n", 1)[1]:
            found = re.search(r"- (M\.\d+) \| Mystery", system + user)
            if found:
                out["findings"].append(
                    {"mode_id": found.group(1), "component": "answer", "evidence": "MYSTERY", "confidence": 0.9}
                )
                out["uncovered"], out["none_apply"] = [], False
        return out

    gm.llm.respond = respond_online
    enr = GlitchmapEnricher(gm, log=lambda m: None, certify_every=8, certify_window=24)
    ds = {"answer": [{"Inputs": "x", "Feedback": "f"} for _ in range(4)]}
    for _ in range(4):
        enr(candidate={"answer": "i"}, eval_batch=Batch(), components_to_update=["answer"], reflective_dataset=ds)
    online = [m for m in gm.taxonomy.modes if m.origin == "online"]
    assert online, "the uncovered MYSTERY findings should have become a candidate"
    assert len(online) == 1 and enr.recerts and online[0].status == ModeStatus.CERTIFIED
    assert gm.taxonomy.get("M.1").status == ModeStatus.CERTIFIED  # absent from the window, not demoted
    assert len({t.trace_id for t in enr.recent}) == len(enr.recent)


def test_evidence_bank_adds_earlier_examples_of_the_planned_mode():
    class Batch:
        trajectories = [
            {"instance_id": f"z{i}", "module_calls": [{"component": "answer", "output": o}], "output": o}
            for i, o in enumerate(["42 WRONG_UNIT", "42 km", "42 WRONG_UNIT", "42 WRONG_UNIT"])
        ]
        scores = [0.0, 1.0, 0.0, 0.0]

    ds = {"answer": [{"Inputs": f"x{i}", "Feedback": "f"} for i in range(4)]}
    for policy, inject in (("mode", True), ("random", False)):
        gm = make_gm()
        gm.fit(world(24), cert_traces=world(24, offset=100))
        gm.planner = Planner(allow_none=False)
        enr = GlitchmapEnricher(gm, log=lambda m: None, evidence_bank=2, bank_policy=policy, inject=inject)
        first = enr(
            candidate={"answer": "i"}, eval_batch=Batch(), components_to_update=["answer"], reflective_dataset=ds
        )
        assert len(first["answer"]) == 4  # nothing earlier yet
        second = enr(
            candidate={"answer": "i"}, eval_batch=Batch(), components_to_update=["answer"], reflective_dataset=ds
        )
        extra = second["answer"][4:]
        assert len(extra) == 2 and all("earlier_example" in e for e in extra)
        assert all(e["Inputs"] in {"x0", "x2", "x3"} for e in extra)  # only failed runs are banked
        assert ("failure_modes" in second["answer"][0]) is inject
        assert ("same failure mode" in extra[0]["earlier_example"]) is (policy == "mode")


def test_choose_component_targets_the_planned_mode_and_shares_the_judge_pass():
    gm = make_gm()
    gm.fit(world(24), cert_traces=world(24, offset=100))
    gm.planner = Planner(allow_none=False)

    class Batch:
        trajectories = [
            {
                "instance_id": f"t{i}",
                "module_calls": [{"component": "retrieve", "output": "docs"}, {"component": "answer", "output": o}],
                "output": o,
            }
            for i, o in enumerate(["42 WRONG_UNIT", "42 km", "42 WRONG_UNIT"])
        ]
        scores = [0.0, 1.0, 0.0]

    enr = GlitchmapEnricher(gm, log=lambda m: None)
    b = Batch()
    calls_before = gm.llm.meter.summary()["calls"]
    assert enr.choose_component(b, ["retrieve", "answer"]) == "answer"
    after_choose = gm.llm.meter.summary()["calls"]
    enr(
        candidate={"answer": "i"},
        eval_batch=b,
        components_to_update=["answer"],
        reflective_dataset={"answer": [{"Inputs": "x", "Feedback": "f"}] * 3},
    )
    assert gm.llm.meter.summary()["calls"] == after_choose > calls_before  # one judge pass for both
    assert enr.choose_component(Batch(), ["retrieve"]) is None  # the mode's component is not offered
