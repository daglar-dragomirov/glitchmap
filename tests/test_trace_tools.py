from glitchmap import Step, Taxonomy, build_pairs
from glitchmap.contrast import first_divergent_step
from glitchmap.judge import Triage, verify_evidence
from glitchmap.roles import canonical_role
from glitchmap.signals import detect
from glitchmap.types import ModeStatus


def test_signals(make):
    assert {f.mode_id for f in detect(make(1, out=""))} == {"SYS.empty"}
    t = make(2, out="I cannot help with that request.")
    assert "SYS.refusal" in {f.mode_id for f in detect(t)}
    t = make(3, out="x", steps=[Step(component="tool", output="", error="Timeout")])
    assert "SYS.error" in {f.mode_id for f in detect(t)}
    t = make(4, out="ok", steps=[Step(component="s", output="same")] * 3)
    assert "SYS.loop" in {f.mode_id for f in detect(t)}
    assert detect(make(5, out="Paris")) == []


def test_roles():
    assert canonical_role("generate_query_hop2") == "retrieve"
    assert canonical_role("verify_answer") == "check"
    assert canonical_role("summarize1") == "answer"
    assert canonical_role("foo", {"foo": "plan"}) == "plan"


def test_contrast_pairs_and_divergence(make):
    ok = make(
        1,
        score=1.0,
        out="The capital is Paris.",
        steps=[
            Step(component="q", role="retrieve", output="france capital"),
            Step(component="a", role="answer", output="The capital is Paris."),
        ],
    )
    bad = make(
        1,
        form="agent",
        score=0.0,
        out="The capital is Lyon.",
        steps=[
            Step(component="search", role="retrieve", output="lyon city tourism guide"),
            Step(component="final", role="answer", output="The capital is Lyon."),
        ],
    )
    pairs = build_pairs([ok, bad])
    assert len(pairs) == 1
    p = pairs[0]
    assert p.reference_kind == "run" and "Lyon" in p.failed_span and "Paris" in p.reference_span
    assert first_divergent_step(bad, ok) == 0  # retrieval diverged first, across forms
    gold_only = build_pairs([make(2, score=0.0, out="7", gold="8")])
    assert gold_only[0].reference_kind == "gold"


def test_evidence_verification():
    text = "[STEP 0]\nout: The answer is “forty two”, as computed."
    assert verify_evidence('The answer is "forty two"', text)
    assert not verify_evidence("The answer is fifty", text)
    assert not verify_evidence("", text)


def test_triage(make):
    ts = [make(1, score=1.0, out="a"), make(2, score=0.0, out=""), make(3, score=0.0, out="b")]
    r = Triage(policy="failures").select(ts)
    assert r == {"t1-pipeline": "passed", "t2-pipeline": "signal", "t3-pipeline": ""}
    same = [make(1, out="x", key="k"), make(2, out="x", key="k", form="agent")]
    assert set(Triage(policy="disagreement").select(same).values()) == {"agreement"}


def test_taxonomy_io_and_transfer(tmp_path):
    tax = Taxonomy.seed("a")
    from glitchmap.types import Axis, FailureMode

    tax.add(
        FailureMode(id="M.1", name="r", definition="d", check="c?", axis=Axis.ROLE, status=ModeStatus.CERTIFIED),
        "induced",
    )
    tax.add(
        FailureMode(id="M.2", name="d", definition="d", check="c?", axis=Axis.DOMAIN, status=ModeStatus.CERTIFIED),
        "induced",
    )
    p = tmp_path / "t.json"
    tax.save(p)
    back = Taxonomy.load(p)
    assert back.get("M.1").name == "r" and len(back.lineage) == 2
    new = back.transfer("b")
    assert new.get("M.1").status == ModeStatus.PROVISIONAL
    assert new.get("M.2").status == ModeStatus.RETIRED
    assert new.get("SYS.empty").status == ModeStatus.CERTIFIED
    assert new.tasks == ["a", "b"]
