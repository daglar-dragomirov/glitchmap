"""Text handed to the reflection model: a targeted plan, or per-run findings for a reflective dataset."""

from __future__ import annotations

from .types import ContrastPair, Diagnosis, FailureMode, Finding, Trace


def finding_text(f: Finding, mode: FailureMode | None) -> str:
    name = mode.name if mode else f.mode_id
    where = f" in `{f.component}`" if f.component else ""
    s = f"[{f.mode_id}] {name}{where}"
    if f.evidence:
        s += f' — evidence: "{f.evidence[:200]}"'
    if f.contrast:
        s += f' — a correct run had: "{f.contrast[:200]}"'
    return s


def plan_feedback(
    mode: FailureMode,
    fired: list[Trace],
    n_failed: int,
    diagnoses: list[Diagnosis],
    pairs: dict[str, ContrastPair],
    max_examples: int = 3,
) -> str:
    s = mode.stats
    cert = f"certified, kappa={s.kappa:.2f}" if s.kappa is not None and mode.status == "certified" else str(mode.status)
    lines = [
        f"PRIORITY FAILURE MODE {mode.id}: {mode.name} ({cert}; seen in {len(fired)} of {n_failed} failed runs "
        f"in this batch).",
        f"Definition: {mode.definition}",
        f"How to recognise it: {mode.check}",
    ]
    if mode.repair_hint:
        lines.append(f"Suggested direction: {mode.repair_hint}")
    by_id = {d.trace_id: d for d in diagnoses}
    shown = 0
    for t in fired:
        if shown >= max_examples:
            break
        d = by_id.get(t.trace_id)
        f = next((f for f in (d.findings if d else []) if f.mode_id == mode.id), None)
        p = pairs.get(t.trace_id)
        ex = f"- input {t.input_key}:"
        if f and f.evidence:
            ex += f' the run said "{f.evidence[:200]}"'
        if p and p.reference_span:
            ex += f'; a correct output has "{p.reference_span[:200]}"'
        lines.append(ex)
        shown += 1
    lines.append("Change the instruction so this mode stops occurring, without breaking the runs that already pass.")
    return "\n".join(lines)
