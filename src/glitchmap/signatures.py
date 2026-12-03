"""Failure signatures as executable predicates (GLITCHMAP 2, universal report layer).

A signature is a Python *expression* over one record ``r`` — a plain view of any agent run that any system can
produce: ``r["input"]``, ``r["output"]``, ``r["gold"]``, ``r["feedback"]`` (the metric's own text, "" if none) and
``r["steps"]`` (a list of ``{"component", "role", "input", "output", "error"}``). The score is deliberately absent:
a signature describes *how* a run failed, it never restates *that* it failed.

Because a signature executes, two runs never disagree about it (kappa = 1 by construction). Certification therefore
needs only counting: on held-out records it must fire on failures more often than on passes (Newcombe lower bound of
the difference > 0), have support, rarely fire on passes, and not cover (nearly) every failure — a "mode" that covers
everything is the failure restated.

Signatures are proposed by an LLM from contrast pairs (``induce_predicates``) or written by hand; either way they run
in a restricted evaluator: an AST whitelist (no attribute access except safe string methods, no dunders, no
imports, no lambdas, no assignment), helper functions only, no builtins.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import string
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from .stats import newcombe_diff_ci, wilson_ci

# ----------------------------------------------------------------------------------------------- the record view


def _s(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return "" if x in ("None", "null") else x
    return json.dumps(x, ensure_ascii=False, default=str)


def record_view(trace: Any) -> dict[str, Any]:
    """The universal record a signature sees. Accepts a ``Trace`` or its dict form (``glitchmap-traces.jsonl``)."""
    t = trace.model_dump() if hasattr(trace, "model_dump") else dict(trace)
    meta = t.get("meta") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except json.JSONDecodeError:
            meta = {}
    steps = []
    for s in t.get("steps") or []:
        steps.append(
            {
                "component": _s(s.get("component")),
                "role": _s(s.get("role")),
                "input": _s(s.get("inputs", s.get("input"))),
                "output": _s(s.get("output", s.get("outputs"))),
                "error": _s(s.get("error")),
            }
        )
    return {
        "input": _s(t.get("inputs", t.get("input"))),
        "output": _s(t.get("output")),
        "gold": _s(t.get("gold")),
        "feedback": _s(meta.get("feedback") if isinstance(meta, dict) else ""),
        "steps": steps,
    }


def score_of(trace: Any) -> float | None:
    t = trace.model_dump() if hasattr(trace, "model_dump") else trace
    v = t.get("score")
    if v in (None, "None", ""):
        return None
    return float(v)


# ----------------------------------------------------------------------------------------------- helpers


def norm(x: Any) -> str:
    """Lower-case, strip punctuation and articles, collapse whitespace."""
    s = _s(x).lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def field_of(text: Any, name: str) -> str:
    """The value of ``name:`` in a ``key: value`` block (DSPy-style outputs); "" if absent."""
    m = re.search(rf"(?:^|\n){re.escape(name)}:\s*(.*?)(?=\n\w+:|\Z)", _s(text), re.S)
    return m.group(1).strip() if m else ""


def has(text: Any, needle: Any) -> bool:
    """Case- and punctuation-insensitive containment; False for an empty needle."""
    n = norm(needle)
    return bool(n) and n in norm(text)


def rx(pattern: str, text: Any) -> bool:
    """Case-insensitive regex search (patterns over 200 characters are refused)."""
    if len(pattern) > 200:
        raise ValueError("pattern too long")
    return re.search(pattern, _s(text)[:20000], re.I | re.S) is not None


def words(text: Any) -> int:
    return len(_s(text).split())


def step_outputs(r: dict, component: str = "") -> list[str]:
    return [s["output"] for s in r["steps"] if component.lower() in s["component"].lower()]


def step_inputs(r: dict, component: str = "") -> list[str]:
    return [s["input"] for s in r["steps"] if component.lower() in s["component"].lower()]


def items(text: Any) -> list[str]:
    """Items of a list-like text: Python/JSON list literal, else non-empty lines."""
    s = _s(text).strip()
    if re.match(r"(set|list|dict|tuple)\(\)", s):  # Python's empty containers
        return []
    m = re.search(r"\{(.*?)\}|\[(.*?)\]", s, re.S)
    if m:
        body = m.group(1) if m.group(1) is not None else m.group(2)
        return [x.strip().strip("'\"") for x in re.split(r"',\s*'|\",\s*\"|,\s*", body) if x.strip().strip("'\"")]
    return [x.strip() for x in s.splitlines() if x.strip()]


def trail(r: dict, text: Any) -> list[str]:
    """Where ``text`` appears along the run, one entry per step: "out" (in the step's output), "in" (only in its
    input) or "" (absent). Normalised containment, as ``has``."""
    return ["out" if has(s["output"], text) else "in" if has(s["input"], text) else "" for s in r["steps"]]


def first_seen(r: dict, text: Any) -> str:
    """Component of the first step whose input or output contains ``text``; "" if no step does."""
    return next((s["component"] for s, t in zip(r["steps"], trail(r, text), strict=True) if t), "")


def lost_at(r: dict, text: Any) -> str:
    """Component of the LAST step whose input or output contains ``text`` ("never" if no step does). Compare it with
    the final step's component to tell "never obtained" from "obtained, then dropped" from "carried to the end"."""
    seen = [s["component"] for s, t in zip(r["steps"], trail(r, text), strict=True) if t]
    return seen[-1] if seen else "never"


def components(r: dict) -> list[str]:
    return [s["component"] for s in r["steps"]]


HELPERS: dict[str, Callable[..., Any]] = {
    "norm": norm,
    "field_of": field_of,
    "has": has,
    "rx": rx,
    "words": words,
    "step_outputs": step_outputs,
    "step_inputs": step_inputs,
    "items": items,
    "trail": trail,
    "first_seen": first_seen,
    "lost_at": lost_at,
    "components": components,
    "len": len,
    "any": any,
    "all": all,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "set": set,
    "sorted": sorted,
    "str": str,
    "int": int,
}

HELP_TEXT = """Helpers (no other functions exist): norm(x) lower-case, no punctuation/articles; field_of(text, name) the
value of "name:" in a "key: value" block; has(text, needle) normalised containment; rx(pattern, text) case-insensitive
regex search; words(text) word count; step_outputs(r, component_substring="") / step_inputs(r, ...) lists of step
texts; items(text) items of a list-like text; components(r) the step components in order.
Provenance (where information went along the run): trail(r, text) one entry per step, "out" / "in" / "" (text in the
step's output / only in its input / absent); first_seen(r, text) the component of the first step that saw text ("" if
none); lost_at(r, text) the component of the last step that saw text ("never" if none), e.g. compare it with
components(r)[-1] to tell "never obtained" from "obtained, then dropped".
Builtins: len, any, all, min, max, sum, abs, set, sorted, str, int.
String methods allowed: lower, upper, strip, lstrip, rstrip, split, splitlines, join, startswith, endswith, count,
find, replace, isdigit, isalpha, isupper, islower; dict methods get, keys, values."""

_STR_METHODS = {
    "lower", "upper", "strip", "lstrip", "rstrip", "split", "splitlines", "join", "startswith", "endswith", "count",
    "find", "replace", "isdigit", "isalpha", "isupper", "islower", "get", "keys", "values",
}  # fmt: skip
_ALLOWED = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.BinOp, ast.Add, ast.Sub,
    ast.Mult, ast.Div, ast.Mod, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.Is, ast.IsNot, ast.Call, ast.Name, ast.Load, ast.Store, ast.Constant, ast.Subscript, ast.Slice,
    ast.Attribute, ast.List, ast.Tuple, ast.Set,
    ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.comprehension, ast.IfExp, ast.keyword,
)  # fmt: skip


class UnsafeExpression(ValueError):
    pass


def compile_predicate(expr: str) -> Callable[[dict], bool]:
    """Validate ``expr`` against the whitelist and return ``f(record) -> bool``. Raises UnsafeExpression."""
    if len(expr) > 1200:
        raise UnsafeExpression("expression longer than 1200 characters")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise UnsafeExpression(f"syntax: {e.msg}") from e
    bound = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise UnsafeExpression(f"not allowed: {type(node).__name__}")
        loaded = isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        if loaded and node.id not in HELPERS and node.id != "r" and node.id not in bound:
            raise UnsafeExpression(f"unknown name: {node.id}")
        if isinstance(node, (ast.Name,)) and node.id.startswith("_"):
            raise UnsafeExpression("names starting with _ are not allowed")
        if isinstance(node, ast.Attribute) and node.attr not in _STR_METHODS:
            raise UnsafeExpression(f"attribute not allowed: {node.attr}")
        if isinstance(node, ast.Constant) and isinstance(node.value, (bytes,)):
            raise UnsafeExpression("bytes constants are not allowed")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):  # no "x" * 10**9, no len(a) * len(b)
            small = [
                isinstance(s, ast.Constant) and isinstance(s.value, (int, float)) and abs(s.value) <= 1000
                for s in (node.left, node.right)
            ]
            if not any(small):
                raise UnsafeExpression("multiplication needs a numeric constant of at most 1000 on one side")
    code = compile(tree, "<signature>", "eval")
    env = {"__builtins__": {}, **HELPERS}

    def run(record: dict) -> bool:
        return bool(eval(code, env, {"r": record}))

    return run


# ----------------------------------------------------------------------------------------------- signatures


@dataclass
class Signature:
    name: str
    expr: str
    description: str = ""
    source: str = "llm"  # llm / hand / refine
    parent: str = ""  # for a refinement: the name of the signature it splits
    _fn: Callable[[dict], bool] | None = field(default=None, repr=False, compare=False)

    def fn(self) -> Callable[[dict], bool]:
        if self._fn is None:
            self._fn = compile_predicate(self.expr)
        return self._fn

    def fire(self, records: Sequence[dict]) -> tuple[list[bool], int]:
        """Evaluate on every record; an exception counts as not firing. Returns (fires, n_errors)."""
        f = self.fn()
        out, errors = [], 0
        for r in records:
            try:
                out.append(f(r))
            except Exception:
                out.append(False)
                errors += 1
        return out, errors

    def check(self, records: Sequence[dict], max_error_rate: float = 0.2) -> str:
        """Empty if the expression compiles and raises on at most ``max_error_rate`` of ``records``; else the reason,
        with the first exception's text (fed back to the LM by the repair step)."""
        try:
            f = self.fn()
        except UnsafeExpression as e:
            return str(e)
        errors, first = 0, ""
        for r in records:
            try:
                f(r)
            except Exception as e:
                errors += 1
                first = first or f"{type(e).__name__}: {str(e)[:160]}"
        if errors > max_error_rate * max(1, len(records)):
            return f"raises on {errors} of {len(records)} records, e.g. {first}"
        return ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_fn", None)
        return d


@dataclass
class CertRule:
    min_support: int = 4  # failures it fires on (held-out)
    max_false_fire: float = 0.10  # share of passes it fires on
    max_coverage: float = 0.85  # above this share of failures it is the failure restated
    max_error_rate: float = 0.20
    alpha_z: float = 1.959963984540054


def certify(sig: Signature, fails: Sequence[dict], passes: Sequence[dict], rule: CertRule | None = None) -> dict:
    """Count-based certification of one signature on (held-out) failed and passed records."""
    rule = rule or CertRule()
    ff, ef = sig.fire(fails)
    fp, ep = sig.fire(passes)
    kf, kp, nf, npass = sum(ff), sum(fp), len(fails), len(passes)
    lo, hi = newcombe_diff_ci(kf, nf, kp, npass, rule.alpha_z)
    cov = kf / nf if nf else 0.0
    false_fire = kp / npass if npass else 0.0
    err = (ef + ep) / max(1, nf + npass)
    reasons = []
    if kf < rule.min_support:
        reasons.append("support")
    if lo <= 0:
        reasons.append("lift")
    if false_fire > rule.max_false_fire:
        reasons.append("false-fire")
    if cov > rule.max_coverage:
        reasons.append("restates failure")
    if err > rule.max_error_rate:
        reasons.append("errors")
    return {
        "name": sig.name,
        "coverage": cov,
        "coverage_ci": wilson_ci(kf, nf),
        "false_fire": false_fire,
        "lift": cov - false_fire,
        "lift_ci": (lo, hi),
        "support": kf,
        "error_rate": err,
        "certified": not reasons,
        "reasons": reasons,
        "fires_fail": ff,
    }


def select_cover(certs: Sequence[dict], *, min_gain: float = 0.03, max_k: int = 8) -> list[str]:
    """Greedy non-redundant set: repeatedly add the certified signature that covers the most not-yet-covered
    failures, while it adds at least ``min_gain`` of them. Returns names in selection order."""
    pool = [c for c in certs if c["certified"]]
    if not pool:
        return []
    n = len(pool[0]["fires_fail"])
    covered = [False] * n
    chosen: list[str] = []
    while pool and len(chosen) < max_k:

        def new(c: dict, covered: list[bool] = covered) -> int:
            return sum(f and not v for f, v in zip(c["fires_fail"], covered, strict=False))

        best = max(pool, key=lambda c: (new(c), -c["false_fire"]))
        gain = new(best) / max(1, n)
        if gain < min_gain:
            break
        chosen.append(best["name"])
        covered = [v or f for v, f in zip(covered, best["fires_fail"], strict=False)]
        pool = [c for c in pool if c is not best]
    return chosen


def union_coverage(certs: Sequence[dict], names: Iterable[str]) -> float:
    sel = [c for c in certs if c["name"] in set(names)]
    if not sel:
        return 0.0
    n = len(sel[0]["fires_fail"])
    return sum(any(c["fires_fail"][i] for c in sel) for i in range(n)) / max(1, n)


def jaccard(a: Sequence[bool], b: Sequence[bool]) -> float:
    inter = sum(x and y for x, y in zip(a, b, strict=False))
    union = sum(x or y for x, y in zip(a, b, strict=False))
    return inter / union if union else 0.0


# ----------------------------------------------------------------------------------------------- induction


class ProposedSignature(BaseModel):
    name: str = Field(description="short name of the failure mode, under 60 characters")
    description: str = Field(description="one sentence: what goes wrong in runs where it fires")
    expr: str = Field(description="a Python expression over the record r, using only the listed helpers")


class ProposedSignatures(BaseModel):
    signatures: list[ProposedSignature]


INDUCE_SYSTEM = """You study failures of an AI system (any agent, pipeline or program) from its saved runs and write
failure signatures: Python boolean expressions that are True on runs failing in one specific way and False otherwise.

A run is a dict r with keys: r["input"] (task input text), r["output"] (final output text), r["gold"] (reference
answer, "" when none), r["feedback"] (the evaluation metric's own text about this run, "" when none), r["steps"] (list
of dicts with "component", "role", "input", "output", "error").

{help}

Rules:
- One expression per signature; it must run on every record without raising. No imports, no lambdas, no assignment.
- Describe HOW a run fails (the mechanism visible in the record), never restate THAT it failed: a signature that is
  True on nearly every failure is useless. Different signatures should cover different failures.
- Prefer facts the record shows (the output vs the gold, what the feedback says, which step lost information, what a
  step produced) over guesses about intent.
- Use the feedback when it names the problem; parse it with rx/has/items.
- Write general expressions (no hard-coded entity names from the examples)."""

INDUCE_USER = """Task: {task}
Below are {nf} FAILED runs and {np} PASSED runs of the same system (fields truncated).

{records}

Write up to {k} failure signatures that together explain as many of the failed runs as possible while staying False
on the passed runs."""


def render_record(r: dict, label: str, max_field: int = 700, max_step: int = 350) -> str:
    def cut(x: str, n: int) -> str:
        x = x or ""
        return x if len(x) <= n else x[: n // 2] + " [...] " + x[-n // 2 :]

    lines = [
        f"=== {label} ===",
        f'r["input"]: {cut(r["input"], max_field)}',
        f'r["output"]: {cut(r["output"], max_field)}',
        f'r["gold"]: {cut(r["gold"], 300)}',
        f'r["feedback"]: {cut(r["feedback"], max_field)}',
    ]
    for i, s in enumerate(r["steps"]):
        lines.append(
            f'r["steps"][{i}] component={s["component"]!r}: input: {cut(s["input"], max_step)} || '
            f"output: {cut(s['output'], max_step)}" + (f" || error: {cut(s['error'], 200)}" if s["error"] else "")
        )
    return "\n".join(lines)


REPAIR_USER = """These failure signatures do not run. Fix each expression so that it runs on every record without
raising (guard indexing, use the helpers, keep the meaning). Return each fixed signature with its original name; drop
one you cannot fix.

{broken}

One record for reference:
{record}"""

REFINE_USER = """Task: {task}
The failure signature below fires on {share} of the failed runs: it is too broad to say what to fix.

[{name}] {description}
expr: {expr}

Below are {nf} FAILED runs where it fires and {np} PASSED runs (fields truncated). Split it into 2 to {k} narrower
signatures, each one distinct mechanism (for example by WHERE along the steps the run went wrong, or by what the
output did instead), that together still cover the failed runs shown and stay False on the passed runs.

{records}"""


def _batch(fails: Sequence[dict], passes: Sequence[dict]) -> str:
    recs = [render_record(r, f"FAILED run {j + 1}") for j, r in enumerate(fails)]
    recs += [render_record(r, f"PASSED run {j + 1}") for j, r in enumerate(passes)]
    return "\n\n".join(recs)


def _accept(
    llm: Any,
    proposals: Sequence[ProposedSignature],
    records: Sequence[dict],
    seen: set[str],
    out: list[Signature],
    rejected: list[dict],
    *,
    repair: bool,
    tag: str,
    source: str = "llm",
    parent: str = "",
) -> None:
    """Keep executable proposals; with ``repair``, send the broken ones back once with their errors."""
    broken: list[tuple[Signature, str]] = []
    for p in proposals:
        key = hashlib.sha1(" ".join(p.expr.split()).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        sig = Signature(p.name.strip()[:80], p.expr.strip(), p.description.strip(), source=source, parent=parent)
        why = sig.check(records)
        if why:
            broken.append((sig, why))
        else:
            out.append(sig)
    if repair and broken and records:
        text = "\n\n".join(f"[{b.name}] {b.description}\nexpr: {b.expr}\nerror: {why}" for b, why in broken)
        user = REPAIR_USER.format(broken=text, record=render_record(records[0], "a record"))
        try:
            fixed = llm.json(INDUCE_SYSTEM.format(help=HELP_TEXT), user, ProposedSignatures, tag=f"{tag}-fix")
            names = {b.name for b, _ in broken}
            again = [f for f in fixed.signatures if f.name.strip()[:80] in names]
            kept: list[Signature] = []
            _accept(llm, again, records, seen, kept, rejected, repair=False, tag=tag, source=source, parent=parent)
            for k in kept:
                k.source = source + "+fix"
            out.extend(kept)
            done = {k.name for k in kept}
            broken = [(b, w) for b, w in broken if b.name not in done]
        except Exception as e:
            rejected.append({"name": "repair", "expr": "", "why": f"llm: {str(e)[:200]}"})
    rejected.extend({"name": b.name, "expr": b.expr, "why": why} for b, why in broken)


def induce_predicates(
    llm: Any,
    fails: Sequence[dict],
    passes: Sequence[dict],
    *,
    task: str = "",
    rounds: int = 2,
    per_round_fail: int = 14,
    per_round_pass: int = 6,
    k: int = 8,
    seed: int = 0,
    tag: str = "signatures",
    repair: bool = False,
) -> tuple[list[Signature], list[dict]]:
    """Ask the LLM for signatures from disjoint batches of failed and passed records; keep those that run (with
    ``repair``, broken ones are sent back once with their error). Returns (signatures, rejected {name, expr, why})."""
    import random

    rng = random.Random(seed)
    fi = list(range(len(fails)))
    pi = list(range(len(passes)))
    rng.shuffle(fi)
    rng.shuffle(pi)
    out: list[Signature] = []
    rejected: list[dict] = []
    seen: set[str] = set()
    system = INDUCE_SYSTEM.format(help=HELP_TEXT)
    for rd in range(rounds):
        fsl = fi[rd * per_round_fail : (rd + 1) * per_round_fail] or fi[:per_round_fail]
        psl = pi[rd * per_round_pass : (rd + 1) * per_round_pass] or pi[:per_round_pass]
        fb, pb = [fails[i] for i in fsl], [passes[i] for i in psl]
        user = INDUCE_USER.format(task=task or "unspecified", nf=len(fb), np=len(pb), records=_batch(fb, pb), k=k)
        try:
            resp = llm.json(system, user, ProposedSignatures, tag=f"{tag}-r{rd}")
        except Exception as e:  # one failed round does not end induction
            rejected.append({"name": f"round {rd}", "expr": "", "why": f"llm: {str(e)[:200]}"})
            continue
        _accept(llm, resp.signatures, list(fb) + list(pb), seen, out, rejected, repair=repair, tag=f"{tag}-r{rd}")
    return out, rejected


def refine_predicates(
    llm: Any,
    sigs: Sequence[Signature],
    fails: Sequence[dict],
    passes: Sequence[dict],
    *,
    task: str = "",
    above: float = 0.35,
    max_false_fire: float = 0.10,
    max_parents: int = 3,
    per_parent_fail: int = 12,
    per_parent_pass: int = 6,
    k: int = 4,
    seed: int = 0,
    tag: str = "refine",
    repair: bool = True,
) -> tuple[list[Signature], list[dict]]:
    """Split broad signatures. Every signature that fires on more than ``above`` of ``fails`` and on at most
    ``max_false_fire`` of ``passes`` (on the records given: the induction half) is sent to the LM with the failed runs
    it fires on; the children it writes carry ``parent``. The broadest ``max_parents`` are refined."""
    import random

    rng = random.Random(seed)
    broad = []
    for sg in sigs:
        ff, _ = sg.fire(fails)
        fp, _ = sg.fire(passes)
        cov, fpr = sum(ff) / max(1, len(fails)), sum(fp) / max(1, len(passes))
        if cov > above and fpr <= max_false_fire:
            broad.append((cov, sg, [r for r, f in zip(fails, ff, strict=True) if f]))
    broad.sort(key=lambda x: -x[0])
    out: list[Signature] = []
    rejected: list[dict] = []
    seen: set[str] = set()
    system = INDUCE_SYSTEM.format(help=HELP_TEXT)
    for cov, sg, fired in broad[:max_parents]:
        fb = rng.sample(fired, min(per_parent_fail, len(fired)))
        pb = rng.sample(list(passes), min(per_parent_pass, len(passes)))
        user = REFINE_USER.format(task=task or "unspecified", share=f"{100 * cov:.0f} %", name=sg.name,
                                  description=sg.description, expr=sg.expr, nf=len(fb), np=len(pb), k=k,
                                  records=_batch(fb, pb))  # fmt: skip
        try:
            resp = llm.json(system, user, ProposedSignatures, tag=f"{tag}-{len(out)}")
        except Exception as e:
            rejected.append({"name": f"refine {sg.name}", "expr": "", "why": f"llm: {str(e)[:200]}"})
            continue
        _accept(llm, resp.signatures, list(fb) + list(pb), seen, out, rejected, repair=repair, tag=tag,
                source="refine", parent=sg.name)  # fmt: skip
    return out, rejected


def prefer_refinements(certs: Sequence[dict], sigs: Sequence[Signature], min_share: float = 0.8) -> list[dict]:
    """Drop a certified parent from selection when its certified children together cover at least ``min_share`` of
    the failures it covers: the finer modes say more about what to fix. ``certs`` and ``sigs`` are aligned."""
    by_name = {c["name"]: c for c in certs}
    drop = set()
    for c, sg in zip(certs, sigs, strict=True):
        if not c["certified"]:
            continue
        kids = [by_name[s.name] for s in sigs if s.parent == sg.name and by_name[s.name]["certified"]]
        if not kids:
            continue
        mine = [i for i, f in enumerate(c["fires_fail"]) if f]
        kept = sum(any(k["fires_fail"][i] for k in kids) for i in mine)
        if mine and kept / len(mine) >= min_share:
            drop.add(c["name"])
    return [c for c in certs if c["name"] not in drop]


def split_half(keys: Sequence[str], seed: int = 0, strata: Sequence[Any] | None = None) -> list[int]:
    """Deterministic 0/1 assignment: 0 = induction half, 1 = certification half. Within each stratum (e.g. failed /
    passed) records are ordered by a hash of (seed, key) and alternate, so both halves get the same number of
    failures (+-1); without strata the hash parity decides."""
    h = [int(hashlib.sha256(f"{seed}:{k}".encode()).hexdigest(), 16) for k in keys]
    if strata is None:
        return [x % 2 for x in h]
    out = [0] * len(keys)
    for st in set(strata):
        idx = sorted((i for i in range(len(keys)) if strata[i] == st), key=lambda i: h[i])
        for j, i in enumerate(idx):
            out[i] = j % 2
    return out
