"""Taxonomy induction from contrast pairs: several independent proposers, then one consolidation."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field

from .llm import LLM
from .prompts import CONSOLIDATE_SYSTEM, INDUCE_SYSTEM, ONLINE_SYSTEM
from .roles import ROLES
from .types import Axis, ContrastPair, FailureMode, ModeStatus, Uncovered


class ProposedMode(BaseModel):
    name: str
    definition: str
    check: str
    axis: str = "role"
    roles: list[str] = Field(default_factory=list)
    not_when: str = ""
    evidence: list[str] = Field(default_factory=list)
    repair_hint: str = ""


class Proposal(BaseModel):
    modes: list[ProposedMode] = Field(default_factory=list)


def render_pair(p: ContrastPair, max_chars: int = 2500) -> str:
    where = f"first divergent step: {p.divergent_step}" if p.divergent_step is not None else "divergent step: unknown"
    return (
        f"### RUN input={p.input_key} form={p.failed.form}\n{p.failed.render(max_chars)}\n"
        f"### CORRECT OUTPUT ({p.reference_kind})\n{p.reference[:800]}\n"
        f"### DIFFERENCE ({where})\nfailed: «{p.failed_span}»\ncorrect: «{p.reference_span}»\n"
    )


def to_mode(pm: ProposedMode, mode_id: str, task: str) -> FailureMode:
    axis = pm.axis if pm.axis in {a.value for a in Axis} else "role"
    roles = [r for r in pm.roles if r in ROLES]
    return FailureMode(
        id=mode_id,
        name=pm.name.strip()[:80],
        definition=pm.definition.strip(),
        check=pm.check.strip(),
        axis=Axis(axis),
        roles=roles,
        not_when=pm.not_when.strip(),
        examples=[e for e in pm.evidence if e.strip()][:3],
        repair_hint=pm.repair_hint.strip(),
        tasks=[task],
        status=ModeStatus.CANDIDATE,
    )


class Inducer:
    def __init__(
        self,
        proposers: list[LLM],
        consolidator: LLM,
        *,
        n_proposals: int = 3,
        pairs_per_proposal: int = 12,
        max_modes: int = 12,
        max_workers: int = 8,
        seed: int = 0,
    ) -> None:
        self.proposers = proposers
        self.consolidator = consolidator
        self.n_proposals = n_proposals
        self.pairs_per_proposal = pairs_per_proposal
        self.max_modes = max_modes
        self.max_workers = max_workers
        self.seed = seed

    def _batches(self, pairs: list[ContrastPair]) -> list[list[ContrastPair]]:
        """Each proposer sees its own random subset, stratified by form, so proposals are independent."""
        rng = random.Random(self.seed)
        out = []
        by_form: dict[str, list[ContrastPair]] = {}
        for p in pairs:
            by_form.setdefault(p.failed.form, []).append(p)
        for i in range(self.n_proposals):
            pool: list[ContrastPair] = []
            forms = list(by_form)
            k = 0
            shuffled = {f: rng.sample(v, len(v)) for f, v in by_form.items()}
            while len(pool) < min(self.pairs_per_proposal, len(pairs)) and forms:
                f = forms[k % len(forms)]
                if shuffled[f]:
                    pool.append(shuffled[f].pop())
                else:
                    forms.remove(f)
                    continue
                k += 1
            out.append(pool)
        return out

    def propose(self, pairs: list[ContrastPair], task_description: str = "") -> list[Proposal]:
        batches = self._batches(pairs)
        system = INDUCE_SYSTEM.format(max_modes=self.max_modes)

        def one(i: int) -> Proposal:
            llm = self.proposers[i % len(self.proposers)]
            body = "\n".join(render_pair(p) for p in batches[i])
            user = (f"TASK: {task_description}\n\n" if task_description else "") + body
            try:
                return llm.json(system, user, Proposal, tag="induce", temperature=0.7)
            except Exception:  # a lost proposal must not cost the run
                return Proposal()

        with ThreadPoolExecutor(self.max_workers) as ex:
            return list(ex.map(one, range(len(batches))))

    def consolidate(self, proposals: list[Proposal], task_description: str = "") -> list[ProposedMode]:
        flat = [m for p in proposals for m in p.modes]
        if not flat:
            return []
        lines = []
        for i, p in enumerate(proposals):
            for m in p.modes:
                lines.append(f"[analyst {i}] {m.model_dump_json()}")
        user = (f"TASK: {task_description}\n\n" if task_description else "") + "PROPOSALS:\n" + "\n".join(lines)
        out = self.consolidator.json(
            CONSOLIDATE_SYSTEM.format(max_modes=self.max_modes), user, Proposal, tag="consolidate", temperature=0.0
        )
        return out.modes[: self.max_modes]

    def induce(self, pairs: list[ContrastPair], task: str, task_description: str = "") -> list[FailureMode]:
        proposals = self.propose(pairs, task_description)
        merged = self.consolidate(proposals, task_description)
        return [to_mode(pm, f"M.{i + 1}", task) for i, pm in enumerate(merged)]

    def from_uncovered(self, items: list[Uncovered], task: str, start_id: int) -> list[FailureMode]:
        if len(items) < 2:
            return []
        user = "\n".join(
            f"- [{u.component or 'general'}] {u.description} | evidence: «{u.evidence[:200]}»" for u in items
        )
        out = self.consolidator.json(ONLINE_SYSTEM, user, Proposal, tag="online", temperature=0.0)
        return [to_mode(pm, f"M.{start_id + i}", task) for i, pm in enumerate(out.modes[:3])]
