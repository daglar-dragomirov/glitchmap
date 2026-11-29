"""`glitchmap show taxonomy.json` — print a taxonomy with its certification numbers."""

from __future__ import annotations

import argparse
import sys

from .taxonomy import Taxonomy


def _fmt_ci(ci) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "n/a"


def show(path: str) -> None:
    tax = Taxonomy.load(path)
    print(f"{tax.name} v{tax.version}  tasks={','.join(tax.tasks)}  modes={len(tax.active())}")
    for m in tax.modes:
        s = m.stats
        k = f"{s.kappa:.2f} {_fmt_ci(s.kappa_ci)}" if s.kappa is not None else "n/a"
        print(f"{m.id:<14} {m.status.value:<11} {m.axis.value:<6} {m.name[:48]:<48} "
              f"prev={s.prevalence:.2f} lift={s.lift:+.2f} {_fmt_ci(s.lift_ci)} kappa={k}")
    c = tax.certification
    if c:
        print(f"coverage={c.get('coverage', 0):.2f} {_fmt_ci(c.get('coverage_ci'))}  "
              f"failed={c.get('n_failed')} passed={c.get('n_passed')}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="glitchmap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="print a taxonomy")
    s.add_argument("path")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        show(a.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
