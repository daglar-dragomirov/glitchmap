"""The live store: everything the plugin keeps, as plain files under <project>/.glitchmap/.

config.json        settings (see LiveConfig)
state/<sid>.json   per-session state: randomized arm, open episode, last test results
episodes.jsonl     closed episodes (glitchmap Trace JSON; label in score / meta)
labels.jsonl       later label updates (an episode labeled by a test that passed in a later turn)
jobs/<id>/         prompt.md, schema.json, meta.json, receipt.json (written by the diagnoser)
annotations.jsonl  verified diagnoses: {episode_id, style, diagnosis}
taxonomy.json      the project's taxonomy (versioned, with lineage)
reminders.jsonl    every reminder shown (or withheld in holdout sessions)
events.log         hook errors and decisions (never shown to the user)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..taxonomy import Taxonomy
from ..types import Trace

_SECRET = re.compile(
    r"(sk-[A-Za-z0-9_\-]{16,}|sk-or-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
    r"xox[abpr]-[A-Za-z0-9\-]{10,}|(?i:(?:api[_-]?key|token|secret|password)\s*[=:]\s*)\S{8,})"
)


def redact(text: str) -> str:
    return _SECRET.sub("[REDACTED]", text or "")


@dataclass
class LiveConfig:
    backend: str = "subagent"  # subagent (no API key: the host's own model) | provider (OpenRouter) | off
    reminders: bool = True
    holdout: float = 0.2  # share of sessions that never get reminders (the causal control)
    gate: str = "off"  # off | strict (block Stop once when the last test run of the turn failed)
    induce_after_failed: int = 6  # labeled failed episodes before the first induction
    reinduce_every: int = 20  # new labeled failed episodes before looking for new modes
    annotate_styles: int = 2  # independent annotations per episode (certification needs >= 2)
    annotate_backlog: int = 24  # episodes annotated right after an induction
    max_pending_jobs: int = 6
    max_step_chars: int = 1500
    max_steps: int = 40

    @classmethod
    def load(cls, path: Path) -> LiveConfig:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class SessionState:
    session_id: str
    arm: str  # "on" | "holdout"
    episode: dict[str, Any] | None = None
    tests: dict[str, str] = field(default_factory=dict)  # command signature -> "pass" | "fail"
    last_fail_episode: dict[str, str] = field(default_factory=dict)  # command signature -> episode id
    episodes: int = 0


class LiveStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        for sub in ("state", "jobs"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        gi = self.root / ".gitignore"
        if not gi.exists():
            gi.write_text("*\n", encoding="utf-8")  # the store holds session content: keep it out of git
        self.config = LiveConfig.load(self.root / "config.json")

    # -- files ----------------------------------------------------------------------------------------

    def path(self, name: str) -> Path:
        return self.root / name

    def append(self, name: str, row: dict[str, Any]) -> None:
        with (self.root / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def rows(self, name: str) -> list[dict[str, Any]]:
        p = self.root / name
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def log(self, msg: str) -> None:
        with (self.root / "events.log").open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + msg + "\n")

    # -- sessions -------------------------------------------------------------------------------------

    def session(self, session_id: str) -> SessionState:
        p = self.root / "state" / f"{_safe(session_id)}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return SessionState(**d)
        h = int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return SessionState(session_id=session_id, arm="holdout" if h < self.config.holdout else "on")

    def save_session(self, s: SessionState) -> None:
        p = self.root / "state" / f"{_safe(s.session_id)}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(s), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)

    # -- episodes -------------------------------------------------------------------------------------

    def episodes(self) -> list[Trace]:
        eps = {r["trace_id"]: Trace.model_validate(r) for r in self.rows("episodes.jsonl")}
        for lab in self.rows("labels.jsonl"):
            t = eps.get(lab["episode_id"])
            if t is None:
                continue
            if lab.get("score") is not None:
                t.score = lab["score"]
                t.meta["label_source"] = lab.get("source", "")
            if lab.get("reference"):
                t.gold = lab["reference"]
        return list(eps.values())

    # -- taxonomy -------------------------------------------------------------------------------------

    def taxonomy(self) -> Taxonomy:
        p = self.root / "taxonomy.json"
        return Taxonomy.load(p) if p.exists() else Taxonomy.seed("live")

    def save_taxonomy(self, tax: Taxonomy) -> None:
        tmp = self.root / "taxonomy.json.tmp"
        tax.save(tmp)
        os.replace(tmp, self.root / "taxonomy.json")


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)[:120] or "session"


def store_for(cwd: str | None) -> LiveStore:
    """The store of the project the session works in (GLITCHMAP_STORE overrides)."""
    root = os.environ.get("GLITCHMAP_STORE") or str(Path(cwd or os.getcwd()) / ".glitchmap")
    return LiveStore(root)
