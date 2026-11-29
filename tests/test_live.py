"""The plugin's live mode, driven through the Claude Code hook handler with synthetic hook payloads."""

import io
import json

import pytest

from glitchmap.hosts import claude_code as H
from glitchmap.live import jobs as J
from glitchmap.live import session as S
from glitchmap.live.store import LiveStore, redact


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / ".glitchmap"
    monkeypatch.setenv("GLITCHMAP_STORE", str(root))
    LiveStore(root)
    (root / "config.json").write_text(json.dumps({"holdout": 0.0, "induce_after_failed": 3}), encoding="utf-8")
    return LiveStore(root)


def turn(sid, prompt, fail=True, cwd="."):
    H.handle("UserPromptSubmit", {"session_id": sid, "prompt": prompt, "cwd": cwd})
    H.handle(
        "PostToolUse",
        {"session_id": sid, "tool_name": "Edit", "tool_input": {"file_path": "a.py"}, "tool_response": {"ok": True}},
    )
    out = "E   assert add(2, 2) == 5\n1 failed, 3 passed" if fail else "4 passed in 0.1s"
    H.handle(
        "PostToolUse",
        {
            "session_id": sid,
            "tool_name": "Bash",
            "tool_input": {"command": "uv run pytest -q"},
            "tool_response": {"stdout": out, "stderr": ""},
        },
    )
    H.handle("Stop", {"session_id": sid, "transcript_path": None})


def test_episodes_and_labels(store):
    turn("s1", "fix the adder", fail=True)
    turn("s1", "no, still failing", fail=False)
    H.handle("SessionEnd", {"session_id": "s1"})
    eps = {e.inputs: e for e in store.episodes()}
    assert eps["fix the adder"].score == 0.0  # tests failed in the turn, then the user corrected it
    assert eps["no, still failing"].score == 1.0  # tests passed
    assert "passed" in (eps["fix the adder"].gold or "")  # contrast: the later passing turn
    assert eps["fix the adder"].meta["label_source"] == "test_fail_then_pass"  # the later, stronger label wins


def test_ack_and_unlabeled(store):
    H.handle("UserPromptSubmit", {"session_id": "s2", "prompt": "rename x"})
    H.handle("PostToolUse", {"session_id": "s2", "tool_name": "Edit", "tool_input": {}, "tool_response": {}})
    H.handle("UserPromptSubmit", {"session_id": "s2", "prompt": "thanks! now add docs"})
    H.handle("PostToolUse", {"session_id": "s2", "tool_name": "Edit", "tool_input": {}, "tool_response": {}})
    H.handle("SessionEnd", {"session_id": "s2"})
    scores = [e.score for e in store.episodes()]
    assert scores == [1.0, None]


def induce_receipt(store, quote):
    ((jid, meta),) = J.jobs(store, "pending")
    assert meta["kind"] == "induce"
    receipt = {
        "modes": [
            {
                "name": "Wrong arithmetic expectation",
                "definition": "The test asserts a wrong value.",
                "check": "Does a failing assertion compare against an arithmetically wrong value?",
                "axis": "domain",
                "roles": ["check"],
                "evidence": [quote],
            }
        ]
    }
    (store.path("jobs") / jid / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")


def answer_annotations(store, fire_on_failed=True):
    eps = {e.trace_id: e for e in store.episodes()}
    for jid, meta in J.jobs(store, "pending"):
        e = eps[meta["episode_id"]]
        fire = (e.score == 0.0) == fire_on_failed
        out = {
            "findings": [{"mode_id": "M.1", "evidence": "assert add(2, 2) == 5", "confidence": 0.9}] if fire else [],
            "uncovered": [],
            "none_apply": not fire,
        }
        (store.path("jobs") / jid / "receipt.json").write_text(json.dumps(out), encoding="utf-8")


def test_full_cycle_induce_certify_remind_report(store):
    for i in range(4):
        turn(f"a{i}", f"task {i}", fail=True)
        turn(f"a{i}", "ok", fail=False)
        H.handle("SessionEnd", {"session_id": f"a{i}"})
    J.plan_work(store)
    induce_receipt(store, "assert add(2, 2) == 5")
    assert J.reconcile(store)["applied"] == 1
    tax = store.taxonomy()
    assert [m.id for m in tax.judged()] == ["M.1"]
    J.plan_work(store)
    assert all(m["kind"] == "annotate" for _, m in J.jobs(store, "pending"))
    answer_annotations(store)
    J.reconcile(store)
    J.plan_work(store)  # the rest of the backlog
    answer_annotations(store)
    J.reconcile(store)
    tax = store.taxonomy()
    assert tax.get("M.1").status == "certified", tax.certification
    # reminder in an 'on' session, logged once per episode
    out = H.handle("UserPromptSubmit", {"session_id": "z", "prompt": "next task"})
    assert out and "GLITCHMAP reminder" in out["hookSpecificOutput"]["additionalContext"]
    assert len(store.rows("reminders.jsonl")) == 1
    rep = S.report(store)
    assert "M.1" in rep["modes"]


def test_holdout_withholds_but_logs(store, monkeypatch):
    store.path("config.json").write_text(json.dumps({"holdout": 1.0}), encoding="utf-8")
    st = LiveStore(store.root)
    tax = st.taxonomy()
    from glitchmap.types import FailureMode, ModeStatus

    tax.add(FailureMode(id="M.1", name="x", definition="d", check="c?", status=ModeStatus.CERTIFIED), "induced")
    st.save_taxonomy(tax)
    out = H.handle("UserPromptSubmit", {"session_id": "h", "prompt": "do it"})
    assert out is None or "reminder" not in json.dumps(out)
    (row,) = st.rows("reminders.jsonl")
    assert row["arm"] == "holdout" and row["shown"] is False


def test_bad_receipt_is_rejected(store):
    for i in range(3):
        turn(f"b{i}", f"t{i}", fail=True)
        H.handle("SessionEnd", {"session_id": f"b{i}"})
    J.plan_work(store)
    ((jid, _),) = J.jobs(store, "pending")
    (store.path("jobs") / jid / "receipt.json").write_text("not json at all", encoding="utf-8")
    assert J.reconcile(store) == {"applied": 0, "rejected": 1}
    assert store.taxonomy().judged() == []


def test_induced_mode_needs_verifiable_evidence(store):
    for i in range(3):
        turn(f"c{i}", f"t{i}", fail=True)
        H.handle("SessionEnd", {"session_id": f"c{i}"})
    J.plan_work(store)
    induce_receipt(store, "this text never appeared anywhere")
    J.reconcile(store)
    assert store.taxonomy().judged() == []


def test_strict_gate_blocks_once(store):
    store.path("config.json").write_text(json.dumps({"gate": "strict"}), encoding="utf-8")
    H.handle("UserPromptSubmit", {"session_id": "g", "prompt": "fix"})
    H.handle(
        "PostToolUse",
        {
            "session_id": "g",
            "tool_name": "Bash",
            "tool_input": {"command": "pytest"},
            "tool_response": {"stdout": "2 failed"},
        },
    )
    out = H.handle("Stop", {"session_id": "g"})
    assert out["decision"] == "block"
    assert H.handle("Stop", {"session_id": "g", "stop_hook_active": True}) is None


def test_default_never_blocks(store):
    H.handle("UserPromptSubmit", {"session_id": "n", "prompt": "fix"})
    H.handle(
        "PostToolUse",
        {
            "session_id": "n",
            "tool_name": "Bash",
            "tool_input": {"command": "pytest"},
            "tool_response": {"stdout": "2 failed"},
        },
    )
    assert H.handle("Stop", {"session_id": "n"}) is None


def test_subagent_launch_request_and_provider_backend(store):
    for i in range(3):
        turn(f"d{i}", f"t{i}", fail=True)
        H.handle("SessionEnd", {"session_id": f"d{i}"})
    out = H.handle("UserPromptSubmit", {"session_id": "d9", "prompt": "go"})
    text = out["hookSpecificOutput"]["additionalContext"]
    assert "glitchmap-diagnoser" in text and "prompt.md" in text
    # provider backend: answered by an LLM (scripted here)
    from glitchmap import ScriptedLLM

    llm = ScriptedLLM(lambda *a: {"modes": []})
    assert J.run_jobs_with(store, llm) == 1
    assert J.reconcile(store)["applied"] == 1


def test_hook_main_fail_soft(store, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("{broken json"))
    assert H.main("UserPromptSubmit") == 0
    assert capsys.readouterr().out == ""


def test_redaction():
    assert "sk-or-" not in redact("key sk-or-v1-abcdefghijklmnopqrstuvwx and api_key=supersecretvalue")
    assert "supersecretvalue" not in redact("api_key=supersecretvalue")


def test_cli_live_status(store, capsys):
    from glitchmap.cli import main

    turn("e", "x", fail=True)
    assert main(["live", "status", "--store", str(store.root)]) == 0
    assert "episodes" in capsys.readouterr().out


def test_shell_launcher_end_to_end(tmp_path):
    """The plugin's own launcher (bin/glitchmap-hook, as hooks.json calls it) on a real session-like sequence."""
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("no sh")
    hook = Path(__file__).resolve().parents[1] / "plugins/glitchmap/bin/glitchmap-hook"
    env = {**os.environ, "GLITCHMAP_PYTHON": sys.executable, "GLITCHMAP_STORE": str(tmp_path / "st")}

    def fire(event, payload):
        r = subprocess.run(
            [sh, str(hook), event], input=json.dumps(payload), capture_output=True, text=True, env=env, timeout=60
        )
        assert r.returncode == 0, r.stderr
        return r.stdout

    fire("SessionStart", {"session_id": "e2e", "cwd": str(tmp_path)})
    fire("UserPromptSubmit", {"session_id": "e2e", "prompt": "make the tests pass", "cwd": str(tmp_path)})
    fire(
        "PostToolUse",
        {
            "session_id": "e2e",
            "tool_name": "Bash",
            "tool_input": {"command": "python -m pytest -q"},
            "tool_response": {"stdout": "1 failed in 0.1s"},
        },
    )
    fire("Stop", {"session_id": "e2e"})
    fire("UserPromptSubmit", {"session_id": "e2e", "prompt": "that's wrong, try again"})
    fire("SessionEnd", {"session_id": "e2e"})
    st = LiveStore(tmp_path / "st")
    (first,) = st.episodes()  # the second turn had no activity, so it is not an episode
    assert first.score == 0.0 and first.steps[0].component == "Bash"
    # no glitchmap available: the launcher is a silent no-op, never an error
    env.pop("GLITCHMAP_PYTHON")
    env["PATH"] = str(tmp_path)
    r = subprocess.run([sh, str(hook), "Stop"], input="{}", capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0 and r.stdout == ""
