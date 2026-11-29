"""Deterministic failure signals: caught without any model call.

These cover the system axis (empty output, truncation, errors, refusals, loops). A trace whose failure is
fully explained by a signal never reaches the LLM judge, which is the first half of the cheap mode.
"""

from __future__ import annotations

import re

from .types import Axis, FailureMode, Finding, ModeStatus, Trace

_REFUSAL = re.compile(r"\b(i can(?:no|')t|i am unable|i'm unable|as an ai|i won't be able)\b", re.I)
_TRUNC_TAIL = re.compile(r"(\.\.\.|…|,|\(|\[|\{|:|\band\b|\bthe\b|\bof\b)\s*$", re.I)

SIGNAL_MODES: list[FailureMode] = [
    FailureMode(
        id="SYS.empty",
        name="Empty final output",
        definition="The program returned no final output (empty or whitespace).",
        check="Is the final output empty?",
        axis=Axis.SYSTEM,
        status=ModeStatus.CERTIFIED,
        origin="signal",
        repair_hint="Make the output field mandatory and give a fallback answer format.",
    ),
    FailureMode(
        id="SYS.error",
        name="Step raised an error",
        definition="A step or tool call raised an exception or returned an error instead of a result.",
        check="Does any step carry an error message?",
        axis=Axis.SYSTEM,
        status=ModeStatus.CERTIFIED,
        origin="signal",
        repair_hint="Validate tool arguments and handle tool errors explicitly.",
    ),
    FailureMode(
        id="SYS.refusal",
        name="Refusal",
        definition="The final output refuses or declines the task instead of attempting it.",
        check="Does the final output decline the task?",
        axis=Axis.SYSTEM,
        status=ModeStatus.CERTIFIED,
        origin="signal",
        repair_hint="State that the task is benign and that an answer is always required.",
    ),
    FailureMode(
        id="SYS.truncated",
        name="Truncated output",
        definition="The final output stops mid-sentence or mid-structure, typically at a token limit.",
        check="Does the final output end mid-sentence or mid-structure?",
        axis=Axis.SYSTEM,
        status=ModeStatus.CERTIFIED,
        origin="signal",
        repair_hint="Ask for a shorter answer, or raise the output budget.",
    ),
    FailureMode(
        id="SYS.loop",
        name="Repeated step",
        definition="The same step output is produced three or more times in one run without new information.",
        check="Is one step output repeated verbatim three or more times?",
        axis=Axis.SYSTEM,
        status=ModeStatus.CERTIFIED,
        origin="signal",
        repair_hint="Tell the agent to stop and answer once a step repeats.",
    ),
]


def _unbalanced(text: str) -> bool:
    return text.count("{") > text.count("}") or text.count("[") > text.count("]")


def detect(trace: Trace) -> list[Finding]:
    """Findings that hold by construction (confidence 1.0, source='signal')."""
    out: list[Finding] = []
    final = (trace.output or "").strip()
    if not final:
        out.append(Finding(mode_id="SYS.empty", evidence="", confidence=1.0, source="signal"))
    for s in trace.steps:
        if s.error.strip():
            out.append(
                Finding(
                    mode_id="SYS.error", component=s.component, evidence=s.error[:300], confidence=1.0, source="signal"
                )
            )
            break
    if final and _REFUSAL.search(final[:400]):
        out.append(Finding(mode_id="SYS.refusal", evidence=final[:200], confidence=1.0, source="signal"))
    if final and len(final) > 200 and (_unbalanced(final) or _TRUNC_TAIL.search(final)):
        out.append(Finding(mode_id="SYS.truncated", evidence=final[-120:], confidence=1.0, source="signal"))
    outs = [s.output.strip() for s in trace.steps if s.output.strip()]
    if outs:
        top = max(set(outs), key=outs.count)
        if outs.count(top) >= 3:
            out.append(Finding(mode_id="SYS.loop", evidence=top[:200], confidence=1.0, source="signal"))
    return out
