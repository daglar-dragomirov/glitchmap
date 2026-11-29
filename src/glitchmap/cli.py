"""Offline CLI.

  glitchmap show TAXONOMY.json
  glitchmap fit --traces T.jsonl [--cert C.jsonl] --out TAXONOMY.json [--task NAME] [--describe TEXT]
  glitchmap diagnose --taxonomy TAXONOMY.json --traces T.jsonl --out DIAG.jsonl [--triage failures|all|disagreement]

Traces are JSONL in glitchmap's Trace format. Model calls go to OpenRouter (OPENROUTER_API_KEY, or --env FILE).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .taxonomy import Taxonomy
from .types import Trace


def _fmt_ci(ci) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "n/a"


def show(path: str) -> None:
    tax = Taxonomy.load(path)
    print(f"{tax.name} v{tax.version}  tasks={','.join(tax.tasks)}  modes={len(tax.active())}")
    for m in tax.modes:
        s = m.stats
        k = f"{s.kappa:.2f} {_fmt_ci(s.kappa_ci)}" if s.kappa is not None else "n/a"
        print(
            f"{m.id:<14} {m.status.value:<11} {m.axis.value:<6} {m.name[:48]:<48} "
            f"prev={s.prevalence:.2f} lift={s.lift:+.2f} {_fmt_ci(s.lift_ci)} kappa={k}"
        )
    c = tax.certification
    if c:
        print(
            f"coverage={c.get('coverage', 0):.2f} {_fmt_ci(c.get('coverage_ci'))}  "
            f"failed={c.get('n_failed')} passed={c.get('n_passed')}"
        )


def read_traces(path: str) -> list[Trace]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Trace.model_validate_json(x) for x in lines if x.strip()]


def _llm(a):
    from .llm import OpenRouterLLM, load_env_file

    if a.env:
        load_env_file(a.env)
    return OpenRouterLLM(a.model, provider=a.provider or None, max_tokens=a.max_tokens)


def live(a, llm_factory=None) -> int:
    from .live import jobs as J
    from .live import session as S
    from .live.store import LiveStore, store_for

    store = LiveStore(a.store) if a.store else store_for(None)
    if a.action == "init":
        cfg = store.path("config.json")
        data = json.loads(cfg.read_text(encoding="utf-8")) if cfg.exists() else {}
        if a.backend:
            data["backend"] = a.backend
        cfg.write_text(json.dumps(data, indent=1), encoding="utf-8")
        print(f"store {store.root} config {data}")
    elif a.action == "reconcile":
        print(J.reconcile(store))
    elif a.action == "plan":
        print(J.plan_work(store))
    elif a.action == "run-jobs":
        from .models import default_llm

        llm = llm_factory() if llm_factory else default_llm()
        n = J.run_jobs_with(store, llm)
        print({"answered": n, **J.reconcile(store)})
    elif a.action == "report":
        print(json.dumps(S.report(store), indent=1, default=str))
    else:  # status
        eps = store.episodes()
        tax = store.taxonomy()
        labeled = [e for e in eps if e.score is not None]
        print(f"store {store.root}  backend={store.config.backend}")
        n_failed = sum(1 for e in labeled if (e.score or 0.0) < 1.0)
        print(f"episodes {len(eps)}  labeled {len(labeled)}  failed {n_failed}")
        print(
            f"jobs pending {len(J.jobs(store, 'pending'))}  applied {len(J.jobs(store, 'applied'))}  "
            f"rejected {len(J.jobs(store, 'rejected'))}"
        )
        print(
            f"taxonomy v{tax.version}: {len(tax.judged())} judged modes, "
            f"certified {[m.id for m in J.certified_modes(tax)]}"
        )
    return 0


def main(argv: list[str] | None = None, llm_factory=None) -> int:
    ap = argparse.ArgumentParser(prog="glitchmap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="print a taxonomy")
    s.add_argument("path")
    for name in ("fit", "diagnose"):
        p = sub.add_parser(name)
        p.add_argument("--traces", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--model", default="z-ai/glm-5.3-flash")
        p.add_argument("--provider", default="open-inference")
        p.add_argument("--max-tokens", type=int, default=8192)
        p.add_argument("--env", default=None)
        p.add_argument("--workers", type=int, default=8)
        if name == "fit":
            p.add_argument("--cert", default=None, help="held-out traces for certification")
            p.add_argument("--task", default="default")
            p.add_argument("--describe", default="")
            p.add_argument("--pass-threshold", type=float, default=1.0)
        else:
            p.add_argument("--taxonomy", required=True)
            p.add_argument("--triage", default="failures", choices=["failures", "all", "disagreement"])
            p.add_argument("--no-contrast", action="store_true")
    h = sub.add_parser("hook", help="Claude Code hook entry point (reads the hook JSON on stdin)")
    h.add_argument("event")
    lv = sub.add_parser("live", help="inspect or drive the live (plugin) store")
    lv.add_argument("action", choices=["status", "report", "reconcile", "plan", "run-jobs", "init"])
    lv.add_argument("--store", default=None, help="store directory (default ./.glitchmap)")
    lv.add_argument("--backend", default=None, choices=["subagent", "provider", "off"], help="init: backend")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        show(a.path)
        return 0
    if a.cmd == "hook":
        from .hosts.claude_code import main as hook_main

        return hook_main(a.event)
    if a.cmd == "live":
        return live(a, llm_factory)
    from .engine import Config, Glitchmap
    from .judge import Triage

    llm = llm_factory() if llm_factory else _llm(a)
    if a.workers > 48:
        ap.error("--workers is capped at 48")
    if a.cmd == "fit":
        cfg = Config(max_workers=a.workers, pass_threshold=a.pass_threshold)
        gm = Glitchmap(llm, task=a.task, task_description=a.describe, config=cfg)
        gm.fit(read_traces(a.traces), cert_traces=read_traces(a.cert) if a.cert else None)
        gm.taxonomy.save(a.out)
        show(a.out)
    else:
        gm = Glitchmap(llm, taxonomy=Taxonomy.load(a.taxonomy), config=Config(max_workers=a.workers))
        traces = read_traces(a.traces)
        diags = gm.diagnose(traces, triage=Triage(policy=a.triage), contrast=not a.no_contrast)
        Path(a.out).write_text("\n".join(d.model_dump_json() for d in diags), encoding="utf-8")
        judged = sum(1 for d in diags if not d.skipped)
        print(f"{len(diags)} runs, {judged} judged, {sum(len(d.findings) for d in diags)} findings -> {a.out}")
    print(json.dumps(gm.cost(), default=str), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
