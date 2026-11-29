"""The taxonomy: versioned, with a lineage of every change, shared across forms and transferable across tasks."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .errors import TaxonomyError
from .signals import SIGNAL_MODES
from .types import FailureMode, ModeStatus


class LineageEvent(BaseModel):
    version: int
    action: str  # add / refine / certify / retire / transfer / merge
    mode_id: str
    detail: str = ""
    at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))


class Taxonomy(BaseModel):
    name: str = "glitchmap"
    version: int = 0
    tasks: list[str] = Field(default_factory=list)
    modes: list[FailureMode] = Field(default_factory=list)
    lineage: list[LineageEvent] = Field(default_factory=list)
    certification: dict[str, Any] = Field(default_factory=dict)  # last certification summary

    # -- construction ---------------------------------------------------------------------------------

    @classmethod
    def seed(cls, task: str = "default") -> Taxonomy:
        """Start from the deterministic system modes; everything else is learned from traces."""
        tax = cls(tasks=[task])
        for m in SIGNAL_MODES:
            tax.modes.append(m.model_copy(deep=True))
        return tax

    # -- access ---------------------------------------------------------------------------------------

    def get(self, mode_id: str) -> FailureMode | None:
        return next((m for m in self.modes if m.id == mode_id), None)

    def require(self, mode_id: str) -> FailureMode:
        m = self.get(mode_id)
        if m is None:
            raise TaxonomyError(f"unknown mode {mode_id!r} in taxonomy v{self.version}")
        return m

    def active(self, include_signals: bool = True) -> list[FailureMode]:
        return [m for m in self.modes if m.status != ModeStatus.RETIRED and (include_signals or m.origin != "signal")]

    def judged(self) -> list[FailureMode]:
        """Modes the LLM judge is asked about (signal modes are detected in code)."""
        return [m for m in self.active() if m.origin != "signal"]

    def ids(self) -> set[str]:
        return {m.id for m in self.modes}

    def next_id(self, prefix: str = "M") -> str:
        n = 1 + max(
            (
                int(m.id.split(".")[-1])
                for m in self.modes
                if m.id.startswith(prefix + ".") and m.id.split(".")[-1].isdigit()
            ),
            default=0,
        )
        return f"{prefix}.{n}"

    def catalog(self, modes: list[FailureMode] | None = None, with_examples: bool = True) -> str:
        """The catalog as the judge sees it."""
        lines = []
        for m in modes if modes is not None else self.judged():
            lines.append(f"- {m.id} | {m.name}")
            lines.append(f"  definition: {m.definition}")
            lines.append(f"  check: {m.check}")
            if m.not_when:
                lines.append(f"  not when: {m.not_when}")
            if m.roles:
                lines.append(f"  roles: {', '.join(m.roles)}")
            if with_examples and m.examples:
                lines.append(f'  example evidence: "{m.examples[0][:160]}"')
        return "\n".join(lines)

    # -- change, always recorded ----------------------------------------------------------------------

    def bump(self) -> int:
        self.version += 1
        return self.version

    def record(self, action: str, mode_id: str, detail: str = "") -> None:
        self.lineage.append(LineageEvent(version=self.version, action=action, mode_id=mode_id, detail=detail))

    def add(self, mode: FailureMode, origin: str) -> FailureMode:
        if mode.id in self.ids():
            mode = mode.model_copy(update={"id": self.next_id()})
        mode.origin = origin
        mode.version_added = self.version
        self.modes.append(mode)
        self.record("add", mode.id, f"{origin}: {mode.name}")
        return mode

    def retire(self, mode_id: str, reason: str) -> None:
        m = self.get(mode_id)
        if m and m.status != ModeStatus.RETIRED:
            m.status = ModeStatus.RETIRED
            self.record("retire", mode_id, reason)

    def transfer(self, task: str) -> Taxonomy:
        """A copy for a new task: role and system modes carry over as provisional, domain modes stay behind.

        Every carried mode must be re-certified on the new task before it drives mutations there.
        """
        new = self.model_copy(deep=True)
        new.bump()
        new.tasks = sorted(set(self.tasks) | {task})
        for m in new.modes:
            if m.origin == "signal" or m.status == ModeStatus.RETIRED:
                continue
            if m.axis == "domain":
                m.status = ModeStatus.RETIRED
                new.record("retire", m.id, f"domain mode not transferred to {task}")
            else:
                m.status = ModeStatus.PROVISIONAL
                m.stats = type(m.stats)()
                new.record("transfer", m.id, f"to {task}; needs re-certification")
        return new

    # -- io -------------------------------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Taxonomy:
        try:
            return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
        except FileNotFoundError:
            raise
        except (ValueError, ValidationError) as e:
            raise TaxonomyError(f"{path}: not a glitchmap taxonomy ({str(e)[:200]})") from e
