"""Span contrast: localize a failure by comparing it with a correct output on the same input.

AdaMAST's judge sees one trace at a time and is score-blind. When the same input also has a correct run (from
another candidate, another form, another sample) or a gold answer, the place where the failed run departs from
the correct one is direct evidence of where the failure is. This module finds that place deterministically.
"""

from __future__ import annotations

import difflib
from collections import defaultdict
from collections.abc import Iterable

from .types import ContrastPair, Trace


def _norm(s: str) -> str:
    return " ".join((s or "").split())


def _diff_spans(a: str, b: str, max_len: int = 240) -> tuple[str, str]:
    """The largest differing region between a (failed) and b (correct), word level."""
    wa, wb = _norm(a).split(), _norm(b).split()
    sm = difflib.SequenceMatcher(a=wa, b=wb, autojunk=False)
    best = (0, "", "")
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        size = (i2 - i1) + (j2 - j1)
        if size > best[0]:
            lo_a, lo_b = max(0, i1 - 4), max(0, j1 - 4)
            best = (size, " ".join(wa[lo_a : i2 + 4]), " ".join(wb[lo_b : j2 + 4]))
    return best[1][:max_len], best[2][:max_len]


def first_divergent_step(failed: Trace, correct: Trace, threshold: float = 0.6) -> int | None:
    """Index of the first step of `failed` whose output is unlike the same-role step of `correct`.

    Steps are aligned by canonical role in order of appearance, so a pipeline can be contrasted with an agent.
    """
    by_role: dict[str, list[str]] = defaultdict(list)
    for s in correct.steps:
        by_role[s.role or s.component].append(s.output)
    seen: dict[str, int] = defaultdict(int)
    for i, s in enumerate(failed.steps):
        key = s.role or s.component
        k = seen[key]
        seen[key] += 1
        refs = by_role.get(key, [])
        if k >= len(refs):
            continue
        ratio = difflib.SequenceMatcher(a=_norm(s.output), b=_norm(refs[k]), autojunk=False).ratio()
        if ratio < threshold:
            return i
    return None


def build_pairs(traces: Iterable[Trace], pass_threshold: float = 1.0, use_gold: bool = True) -> list[ContrastPair]:
    """One pair per failed trace: against the best correct run on the same input, else against the gold."""
    groups: dict[str, list[Trace]] = defaultdict(list)
    for t in traces:
        groups[t.input_key].append(t)
    pairs: list[ContrastPair] = []
    for key, ts in groups.items():
        correct = [t for t in ts if t.score is not None and t.score >= pass_threshold]
        for t in ts:
            if not t.failed(pass_threshold):
                continue
            if correct:
                # prefer a correct run of the same form, then any
                ref = next((c for c in correct if c.form == t.form), correct[0])
                fs, rs = _diff_spans(t.output, ref.output)
                pairs.append(
                    ContrastPair(
                        input_key=key,
                        failed=t,
                        reference=ref.output,
                        reference_kind="run",
                        divergent_step=first_divergent_step(t, ref),
                        failed_span=fs,
                        reference_span=rs,
                    )
                )
            elif use_gold and t.gold:
                fs, rs = _diff_spans(t.output, t.gold)
                pairs.append(
                    ContrastPair(
                        input_key=key,
                        failed=t,
                        reference=t.gold,
                        reference_kind="gold",
                        failed_span=fs,
                        reference_span=rs,
                    )
                )
            elif t.meta.get("feedback"):
                # no correct output exists (e.g. instruction following): the evaluator's feedback is the reference
                fb = str(t.meta["feedback"])
                pairs.append(
                    ContrastPair(
                        input_key=key,
                        failed=t,
                        reference=fb[:1500],
                        reference_kind="feedback",
                        failed_span=t.output[-240:],
                        reference_span=fb[:240],
                    )
                )
    return pairs
