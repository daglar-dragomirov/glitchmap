"""Episodes, outcome labels and reminders, driven by host lifecycle events.

An episode is one user turn: the prompt, the tool calls that followed, the agent's final message. Its label comes
from the session itself, strongest first:
  1. tests:      the last run of a test/build/lint command in the turn failed (0) or passed (1); a failed episode
                 whose command passes in a later turn gets that turn's result as its contrast reference;
  2. the user:   the next prompt corrects or rejects the result (0) or acknowledges it (1);
  3. otherwise:  unlabeled, never counted as a success.
Reminders: at most one per episode, only certified modes, never in holdout sessions (which log what they would have
shown, so `report()` can compare).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from ..stats import newcombe_diff_ci
from ..types import Step, Trace
from .jobs import certified_modes
from .store import LiveStore, SessionState, redact

TEST_CMD = re.compile(
    r"\b(pytest|py\.test|unittest|tox|nox|(?:npm|pnpm|yarn)\s+(?:run\s+)?test|jest|vitest|mocha|cargo\s+(?:test|check|build)"
    r"|go\s+(?:test|build|vet)|mvn\s+\S*test|gradle\S*\s+test|dotnet\s+test|make\s+(?:test|check)|ruff\s+check|mypy|pyright"
    r"|tsc\b|eslint|cmake\s+--build)",
    re.I,
)
FAIL_OUT = re.compile(
    r"(\b[1-9]\d* (?:failed|errors?)\b|\bFAILED\b|Traceback \(most recent call last\)|\berror(?:\[|:)|npm ERR!|"
    r"exit (?:code|status) [1-9]|Found [1-9]\d* errors?)",
    re.I,
)
PASS_OUT = re.compile(r"(\b\d+ passed\b|\bOK\b|All checks passed|\b0 errors\b|Finished|BUILD SUCCESS)", re.I)
CORRECTION = re.compile(
    r"^\s*(no\b|nope|wrong|that'?s (?:not|wrong)|doesn'?t work|does not work|still (?:fail|broken|wrong)|revert|undo|"
    r"не так|неправильно|не работает|ошибк|откати|верни|опять)",
    re.I,
)
ACK = re.compile(r"^\s*(thanks|thank you|great|perfect|works|lgtm|отлично|спасибо|работает|супер|класс)\b", re.I)


def _short(v: Any, n: int) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    s = redact(s)
    return s if len(s) <= n else s[: n // 2] + " …[cut]… " + s[-n // 2 :]


def _cmd_sig(cmd: str) -> str:
    return " ".join(cmd.split())[:200]


def _new_episode(prompt: str, session: SessionState) -> dict[str, Any]:
    return {
        "id": time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6],
        "prompt": redact(prompt)[:4000],
        "steps": [],
        "tests": {},
        "output": "",
        "reminded": None,
        "started": time.time(),
        "arm": session.arm,
    }


def record_tool(store: LiveStore, s: SessionState, tool: str, tool_input: Any, response: Any, error: str = "") -> None:
    ep = s.episode
    if ep is None:
        s.episode = ep = _new_episode("(no prompt recorded)", s)
    cfg = store.config
    if len(ep["steps"]) < cfg.max_steps:
        ep["steps"].append(
            {
                "component": tool,
                "inputs": _short(tool_input, cfg.max_step_chars),
                "output": _short(response, cfg.max_step_chars),
                "error": _short(error, 600) if error else "",
            }
        )
    cmd = tool_input.get("command") if isinstance(tool_input, dict) else None
    if tool == "Bash" and isinstance(cmd, str) and TEST_CMD.search(cmd):
        sig = _cmd_sig(cmd)
        text = _short(response, 20000) + " " + (error or "")
        code = response.get("exit_code", response.get("returncode")) if isinstance(response, dict) else None
        failed = bool(error) or (code not in (None, 0)) or (FAIL_OUT.search(text) is not None)
        if not failed and code is None and not PASS_OUT.search(text):
            return  # no clear outcome
        status = "fail" if failed else "pass"
        ep["tests"][sig] = status
        if status == "pass" and s.tests.get(sig) == "fail":
            prev = s.last_fail_episode.get(sig)
            if prev and prev != ep["id"]:
                ref = f"After the fix, `{sig}` passed. The fixing turn did: " + "; ".join(
                    f"{st['component']}: {st['inputs'][:160]}" for st in ep["steps"][-6:]
                )
                store.append(
                    "labels.jsonl",
                    {"episode_id": prev, "score": 0.0, "source": "test_fail_then_pass", "reference": ref[:1500]},
                )
        if status == "fail":
            s.last_fail_episode[sig] = ep["id"]
        s.tests[sig] = status


def close_episode(store: LiveStore, s: SessionState, next_prompt: str | None) -> Trace | None:
    ep = s.episode
    s.episode = None
    if ep is None or (not ep["steps"] and not ep["output"]):
        return None
    score, source = None, ""
    feedback = ""
    if ep["tests"]:
        cmd, last = list(ep["tests"].items())[-1]
        score, source = (0.0, "tests_failed") if last == "fail" else (1.0, "tests_passed")
        if last == "fail":
            outs = [st for st in ep["steps"] if st["component"] == "Bash" and cmd in " ".join(st["inputs"].split())]
            tail = (outs[-1]["output"] + " " + outs[-1]["error"])[-700:] if outs else ""
            feedback = f"The check `{cmd}` failed at the end of the turn: {tail}"
    if next_prompt is not None:
        if CORRECTION.search(next_prompt):
            score, source = 0.0, "user_correction"
        elif ACK.search(next_prompt) and score is None:
            score, source = 1.0, "user_ack"
    trace = Trace(
        trace_id=ep["id"],
        input_key=ep["id"],
        task="live",
        form="agent",
        inputs=ep["prompt"],
        output=redact(ep["output"])[:4000],
        score=score,
        steps=[Step(**st) for st in ep["steps"]],
        meta={
            "session": s.session_id,
            "arm": ep["arm"],
            "label_source": source,
            "closed": time.time(),
            "reminded": ep.get("reminded"),
            **(
                {"feedback": "The user corrected this result: " + redact(next_prompt)[:600]}
                if source == "user_correction" and next_prompt
                else {"feedback": feedback}
                if feedback
                else {}
            ),
        },
    )
    store.append("episodes.jsonl", trace.model_dump())
    s.episodes += 1
    return trace


def start_episode(s: SessionState, prompt: str) -> None:
    s.episode = _new_episode(prompt, s)


def last_assistant_text(transcript_path: str | None, limit: int = 4000) -> str:
    """The final assistant message of the turn, from the host's JSONL transcript (best effort)."""
    if not transcript_path or not Path(transcript_path).exists():
        return ""
    try:
        lines = Path(transcript_path).read_text(encoding="utf-8", errors="replace").splitlines()[-200:]
    except OSError:
        return ""
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = row.get("message") if isinstance(row, dict) else None
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            content = msg.get("content")
            if isinstance(content, str):
                return content[:limit]
            texts = [c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text"]
            if any(texts):
                return "\n".join(texts)[:limit]
    return ""


# -- reminders ---------------------------------------------------------------------------------------


def reminder(store: LiveStore, s: SessionState, where: str) -> str | None:
    """One reminder per episode: the certified mode most prevalent among failures, unless the report disabled it."""
    cfg = store.config
    ep = s.episode
    if not cfg.reminders or ep is None or ep.get("reminded"):
        return None
    tax = store.taxonomy()
    disabled = set((tax.certification or {}).get("reminders_disabled", []))
    modes = [m for m in certified_modes(tax) if m.id not in disabled]
    if not modes:
        return None
    m = max(modes, key=lambda m: (m.stats.prevalence * max(m.stats.lift, 0.0), m.id))
    ep["reminded"] = m.id
    shown = s.arm == "on"
    store.append(
        "reminders.jsonl",
        {
            "t": time.time(),
            "session": s.session_id,
            "episode": ep["id"],
            "mode": m.id,
            "arm": s.arm,
            "shown": shown,
            "where": where,
        },
    )
    if not shown:
        return None
    hint = f" {m.repair_hint}" if m.repair_hint else ""
    return (
        f"GLITCHMAP reminder (a failure mode this project has shown, certified on its own sessions): "
        f"{m.name} — check: {m.check}{hint}"
    )


def report(store: LiveStore, min_n: int = 10) -> dict[str, Any]:
    """Reminded vs holdout sessions: failed-episode rate overall and per reminded mode, with Newcombe CIs.

    A mode whose reminders do not lower the failure rate (upper CI bound of the difference >= 0 once both arms have
    min_n labeled episodes) is added to `reminders_disabled`."""
    eps = [e for e in store.episodes() if e.score is not None]
    out: dict[str, Any] = {"labeled_episodes": len(eps), "modes": {}}

    def rate(group):
        k = sum(1 for e in group if e.score is not None and e.score < 1.0)
        return k, len(group)

    on = [e for e in eps if e.meta.get("arm") == "on"]
    off = [e for e in eps if e.meta.get("arm") == "holdout"]
    k1, n1 = rate(on)
    k0, n0 = rate(off)
    out["overall"] = {
        "failed_on": [k1, n1],
        "failed_holdout": [k0, n0],
        "diff_ci": newcombe_diff_ci(k1, n1, k0, n0) if n1 and n0 else None,
    }
    tax = store.taxonomy()
    disabled = set((tax.certification or {}).get("reminders_disabled", []))
    for m in certified_modes(tax):
        a = [e for e in on if e.meta.get("reminded") == m.id]
        b = [e for e in off if e.meta.get("reminded") == m.id]
        ka, na = rate(a)
        kb, nb = rate(b)
        ci = newcombe_diff_ci(ka, na, kb, nb) if na and nb else None
        verdict = "insufficient"
        if na >= min_n and nb >= min_n and ci is not None:
            verdict = "helps" if ci[1] < 0 else "no_effect"
            if verdict == "no_effect":
                disabled.add(m.id)
        out["modes"][m.id] = {
            "name": m.name,
            "failed_reminded": [ka, na],
            "failed_holdout": [kb, nb],
            "diff_ci": ci,
            "verdict": verdict,
        }
    if disabled != set((tax.certification or {}).get("reminders_disabled", [])):
        tax.certification = {**(tax.certification or {}), "reminders_disabled": sorted(disabled)}
        store.save_taxonomy(tax)
    out["reminders_disabled"] = sorted(disabled)
    return out
