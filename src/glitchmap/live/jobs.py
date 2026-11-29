"""Model work in live mode, done as jobs: a frozen prompt + schema on disk, answered by a receipt.

Who answers is the backend's business:
  * subagent  - the host's own model: the main agent is asked (once, in the background) to launch the read-only
                `glitchmap-diagnoser` subagent on the job file; no API key, no network install;
  * provider  - `glitchmap live run-jobs` answers them with an OpenRouter model (needs a key);
  * any other - a test, or a person.
The coordinator never trusts a receipt: it is validated against the job's schema, every quote is checked against the
episode text, and only then does it change the store. The agent that did the work never classifies its own episode.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..certify import CertConfig, Certifier
from ..contrast import build_pairs
from ..induce import Proposal, render_pair, to_mode
from ..judge import Judge, JudgeOut
from ..llm import ScriptedLLM, extract_json
from ..prompts import INDUCE_SYSTEM
from ..taxonomy import Taxonomy
from ..types import ContrastPair, ModeStatus, Trace
from .store import LiveStore

RECEIPT_NOTE = (
    "\n\n---\nWrite ONLY the JSON object (no prose, no code fence) to this file with the Write tool:\n{receipt}\n"
    "Do not read anything else, do not run commands, do not edit other files, do not work on the user's task."
)


def _schema(model: type[BaseModel]) -> str:
    return json.dumps(model.model_json_schema(), ensure_ascii=False, indent=1)


def _job_dir(store: LiveStore, job_id: str) -> Path:
    return store.path("jobs") / job_id


def create_job(store: LiveStore, kind: str, system: str, user: str, schema: type[BaseModel], meta: dict) -> str:
    job_id = time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
    d = _job_dir(store, job_id)
    d.mkdir(parents=True)
    receipt = d / "receipt.json"
    prompt = (
        f"# GLITCHMAP job {job_id} ({kind})\n\n## Instructions\n{system}\n\n## Reply schema (JSON)\n{_schema(schema)}"
        f"\n\n## Input\n{user}" + RECEIPT_NOTE.format(receipt=receipt.as_posix())
    )
    (d / "prompt.md").write_text(prompt, encoding="utf-8")
    (d / "meta.json").write_text(
        json.dumps({"kind": kind, "status": "pending", "created": time.time(), **meta}, ensure_ascii=False),
        encoding="utf-8",
    )
    store.log(f"job {job_id} {kind} created")
    return job_id


def jobs(store: LiveStore, status: str | None = None) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for d in sorted(store.path("jobs").iterdir()) if store.path("jobs").exists() else []:
        mp = d / "meta.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        if status is None or m.get("status") == status:
            out.append((d.name, m))
    return out


def _set(store: LiveStore, job_id: str, **upd) -> None:
    mp = _job_dir(store, job_id) / "meta.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m.update(upd)
    mp.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")


def job_prompt_path(store: LiveStore, job_id: str) -> Path:
    return _job_dir(store, job_id) / "prompt.md"


# -- creating work -----------------------------------------------------------------------------------


def annotate_jobs(store: LiveStore, tax: Taxonomy, episode: Trace) -> list[str]:
    """Blind annotations (no score, no contrast) by independent reading styles: the certification input."""
    ids = []
    for style in range(store.config.annotate_styles):
        judge = Judge(ScriptedLLM(lambda *a: {}), tax, style=style)
        system, user = judge.prompt(episode)
        ids.append(
            create_job(
                store,
                "annotate",
                system,
                user,
                JudgeOut,
                {"episode_id": episode.trace_id, "style": style, "taxonomy_version": tax.version},
            )
        )
    return ids


def induce_job(store: LiveStore, pairs: list[ContrastPair], task: str) -> str:
    system = INDUCE_SYSTEM.format(max_modes=10)
    user = f"TASK: {task}\n\n" + "\n".join(render_pair(p, 2000) for p in pairs[:12])
    return create_job(store, "induce", system, user, Proposal, {"episodes": [p.failed.trace_id for p in pairs[:12]]})


def plan_work(store: LiveStore) -> list[str]:
    """Create the jobs the store needs now (bounded). Pure bookkeeping; no model call."""
    cfg = store.config
    if cfg.backend == "off":
        return []
    pending = jobs(store, "pending")
    if len(pending) >= cfg.max_pending_jobs:
        return []
    tax = store.taxonomy()
    eps = store.episodes()
    labeled_failed = [e for e in eps if e.score is not None and e.score < 1.0]
    induced = [m for m in tax.modes if m.origin in ("induced", "online")]
    created: list[str] = []
    last_induced_at = int(tax.certification.get("induced_at_failed", 0)) if tax.certification else 0
    if any(m["kind"] == "induce" for _, m in pending):
        return []
    if (not induced and len(labeled_failed) >= cfg.induce_after_failed) or (
        induced and len(labeled_failed) - last_induced_at >= cfg.reinduce_every
    ):
        pairs = build_pairs(eps)
        if len(pairs) >= 2:
            created.append(induce_job(store, pairs[-12:], "assist a developer in this repository"))
            return created
    if not induced:
        return created
    done = {(a["episode_id"], a["style"], a.get("taxonomy_version")) for a in store.rows("annotations.jsonl")}
    queued = {
        (m.get("episode_id"), m.get("style"), m.get("taxonomy_version"))
        for _, m in jobs(store)
        if m["kind"] == "annotate"
    }
    budget = cfg.max_pending_jobs - len(pending)
    for e in sorted((e for e in eps if e.score is not None), key=lambda e: e.meta.get("closed", 0), reverse=True):
        if budget <= 0:
            break
        need = [s for s in range(cfg.annotate_styles) if (e.trace_id, s, tax.version) not in done | queued]
        if len(need) == cfg.annotate_styles:
            created += annotate_jobs(store, tax, e)
            budget -= cfg.annotate_styles
    return created


# -- taking work back --------------------------------------------------------------------------------


def reconcile(store: LiveStore) -> dict[str, int]:
    """Validate every receipt that arrived; apply what passes. Idempotent."""
    counts = {"applied": 0, "rejected": 0}
    tax = store.taxonomy()
    eps = {e.trace_id: e for e in store.episodes()}
    changed_tax = False
    for job_id, meta in jobs(store, "pending"):
        receipt = _job_dir(store, job_id) / "receipt.json"
        if not receipt.exists():
            continue
        try:
            data = extract_json(receipt.read_text(encoding="utf-8"))
            if meta["kind"] == "annotate":
                ep = eps.get(meta["episode_id"])
                if ep is None or meta.get("taxonomy_version") != tax.version:
                    raise ValueError("stale annotation (episode gone or taxonomy changed)")
                out = JudgeOut.model_validate(data)
                judge = Judge(ScriptedLLM(lambda *a: {}), tax, style=meta["style"])
                diag = judge.postprocess(ep, out, annotator=f"style{meta['style']}")
                store.append(
                    "annotations.jsonl",
                    {
                        "episode_id": ep.trace_id,
                        "style": meta["style"],
                        "taxonomy_version": tax.version,
                        "diagnosis": diag.model_dump(),
                        "job": job_id,
                        "rejected_evidence": judge.stats["rejected_evidence"],
                    },
                )
            elif meta["kind"] == "induce":
                prop = Proposal.model_validate(data)
                tax.bump()
                for i, pm in enumerate(prop.modes):
                    mode = to_mode(pm, tax.next_id(), "live")
                    # an induced mode must quote at least one of the episodes it came from
                    texts = " ".join(eps[x].render(10**9) for x in meta.get("episodes", []) if x in eps)
                    mode.examples = [q for q in mode.examples if q and q.strip() and q.strip()[:40] in texts]
                    if not mode.examples:
                        store.log(f"induce {job_id}: mode {i} dropped (no verifiable evidence)")
                        continue
                    tax.add(mode, origin="induced")
                labeled_failed = sum(1 for e in eps.values() if e.score is not None and e.score < 1.0)
                tax.certification = {**(tax.certification or {}), "induced_at_failed": labeled_failed}
                changed_tax = True
            _set(store, job_id, status="applied", applied=time.time())
            counts["applied"] += 1
        except Exception as e:  # a bad receipt never reaches the store
            _set(store, job_id, status="rejected", error=f"{type(e).__name__}: {str(e)[:200]}")
            counts["rejected"] += 1
            store.log(f"job {job_id} rejected: {e}")
    if changed_tax:
        store.save_taxonomy(tax)
    if counts["applied"]:
        certify(store)
    return counts


def certify(store: LiveStore) -> dict[str, Any] | None:
    """The offline certification, on episodes with a label and every style's blind annotation."""
    tax = store.taxonomy()
    if not tax.judged():
        return None
    styles = store.config.annotate_styles
    ann: dict[str, dict[int, Any]] = {}
    from ..types import Diagnosis

    for a in store.rows("annotations.jsonl"):
        if a.get("taxonomy_version") == tax.version:
            ann.setdefault(a["episode_id"], {})[a["style"]] = Diagnosis.model_validate(a["diagnosis"])
    eps = [e for e in store.episodes() if e.score is not None and len(ann.get(e.trace_id, {})) >= styles]
    if len(eps) < 4 or not any(e.score is not None and e.score < 1.0 for e in eps):
        return None
    lists = [[ann[e.trace_id][s] for e in eps] for s in range(styles)]
    cert = Certifier([ScriptedLLM(lambda *a: {})] * max(2, styles), CertConfig(n_boot=500))
    keep = {k: v for k, v in (tax.certification or {}).items() if k in ("induced_at_failed", "reminders_disabled")}
    report = cert.measure(tax, eps, lists)
    tax.certification.update(keep)
    store.save_taxonomy(tax)
    store.log(f"certified v{tax.version}: {report.certified} on {len(eps)} episodes")
    return {"certified": report.certified, "n": len(eps), "coverage": report.coverage}


def certified_modes(tax: Taxonomy) -> list:
    return [m for m in tax.judged() if m.status == ModeStatus.CERTIFIED]


def run_jobs_with(store: LiveStore, llm, limit: int = 20) -> int:
    """Answer pending jobs with an LLM (provider backend, or tests)."""
    n = 0
    for job_id, meta in jobs(store, "pending")[:limit]:
        d = _job_dir(store, job_id)
        if (d / "receipt.json").exists():
            continue
        schema = JudgeOut if meta["kind"] == "annotate" else Proposal
        text = (d / "prompt.md").read_text(encoding="utf-8")
        head, _, tail = text.partition("## Input\n")
        system = head.split("## Instructions\n", 1)[-1].split("## Reply schema", 1)[0].strip()
        user = tail.split("\n\n---\n", 1)[0]
        try:
            out = llm.json(system, user, schema, tag=f"live-{meta['kind']}")
            (d / "receipt.json").write_text(out.model_dump_json(), encoding="utf-8")
            n += 1
        except Exception as e:
            store.log(f"job {job_id} provider failure: {e}")
    return n
