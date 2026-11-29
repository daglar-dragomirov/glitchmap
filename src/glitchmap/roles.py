"""Canonical roles: the vocabulary that lets one taxonomy cover several program forms.

A pipeline names its steps `generate_query_hop2`, an agent names its turns `react_step_3`, an assembled form
names them `draft` and `review`. Failure modes attach to canonical roles, not to component names, so a mode
learned on one form can be looked for in another.
"""

from __future__ import annotations

import re

ROLES = ("retrieve", "plan", "draft", "check", "repair", "tool", "answer", "other")

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("retrieve", re.compile(r"retriev|search|query|hop|lookup|fetch|bm25|recall", re.I)),
    ("plan", re.compile(r"plan|decompos|outline|route|select_tool|router", re.I)),
    ("check", re.compile(r"check|verif|critic|review|judge|validat|test", re.I)),
    ("repair", re.compile(r"repair|fix|refine|revis|correct|rewrite|edit", re.I)),
    ("tool", re.compile(r"tool|python|sql|exec|run_|call_|api", re.I)),
    ("answer", re.compile(r"answer|final|respond|summar|extract|predict|classif|output", re.I)),
    ("draft", re.compile(r"draft|generat|write|compose|solve|reason|think|cot", re.I)),
]


def canonical_role(component: str, overrides: dict[str, str] | None = None) -> str:
    """Map a component name to a canonical role. Explicit overrides win."""
    if overrides and component in overrides:
        return overrides[component]
    for role, pat in _PATTERNS:
        if pat.search(component):
            return role
    return "other"
