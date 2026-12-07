"""E6: the labelling workbook (docs/e6-human-check/labels-template.xlsx) from docs/e6-human-check/items.jsonl.

uv run --project . --with openpyxl python docs/round-r-data/e6_workbook.py
"""

from __future__ import annotations

import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

D = Path(__file__).resolve().parents[2] / "docs" / "e6-human-check"

INSTR = [
    "GLITCHMAP E6 - human check of failure codes / ручная проверка кодов сбоев",
    "",
    "Each row is one (trace, code) pair: an LLM agent's run on a task (file in traces/) and one failure code that an",
    "LLM judge assigned to that run. The judge read the run without its score. Your question for each row:",
    "",
    "    Is the behaviour that the code describes actually present in this trace?",
    "",
    "Label (column LABEL):",
    "  present  - you can point to a step where the behaviour the code describes happens, as the code defines it",
    "  absent   - you read the trace and the behaviour is not there (or only what the code excludes)",
    "  unclear  - the trace or the code definition does not let you decide",
    "Judge only against the code's own definition (code_description, when_to_use), not against whether the task was",
    "solved. You are not told whether the run passed; please do not try to work it out from the gold answer.",
    "EVIDENCE: the step number ([STEP k of n]) and a short quote. COMMENT: anything else (e.g. 'behaviour present but",
    "harmless', 'code describes style, not failure'). MINUTES: rough time spent on the row.",
    "",
    "Каждая строка - пара (трасса, код): запуск агента (файл в traces/) и код сбоя, который ему поставил LLM-судья, не",
    "видевший оценку. Вопрос: есть ли в трассе поведение, описанное кодом, строго по его определению?",
    "present - есть (укажите шаг и цитату), absent - нет, unclear - нельзя решить. Решена ли задача, не сообщается.",
    "Два человека размечают независимо, каждый в своей копии файла, не обсуждая строки до конца разметки.",
]
COLS = [
    ("item", 10),
    ("task", 9),
    ("code", 7),
    ("code_name", 28),
    ("code_description", 70),
    ("when_to_use", 60),
    ("trace_file", 20),
    ("trace_chars", 10),
    ("LABEL", 10),
    ("EVIDENCE", 40),
    ("COMMENT", 40),
    ("MINUTES", 9),
]


def main() -> None:
    rows = [json.loads(x) for x in (D / "items.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    for i, line in enumerate(INSTR, 1):
        ws.cell(i, 1, line).font = Font(bold=i == 1, size=12 if i == 1 else 11)
    ws.column_dimensions["A"].width = 120
    it = wb.create_sheet("Items")
    hdr = PatternFill("solid", fgColor="DDDDDD")
    lab = PatternFill("solid", fgColor="FFF2CC")
    for j, (name, w) in enumerate(COLS, 1):
        c = it.cell(1, j, name)
        c.font, c.fill = Font(bold=True), (lab if name.isupper() else hdr)
        it.column_dimensions[c.column_letter].width = w
    for i, r in enumerate(rows, 2):
        for j, (name, _) in enumerate(COLS, 1):
            c = it.cell(i, j, r.get(name, ""))
            c.alignment = Alignment(wrap_text=name in ("code_description", "when_to_use", "EVIDENCE", "COMMENT"),
                                    vertical="top")  # fmt: skip
            if name.isupper():
                c.fill = lab
    dv = DataValidation(type="list", formula1='"present,absent,unclear"', allow_blank=True)
    it.add_data_validation(dv)
    dv.add(f"I2:I{len(rows) + 1}")
    it.freeze_panes = "D2"
    wb.save(D / "labels-template.xlsx")
    print(f"{len(rows)} rows -> {D / 'labels-template.xlsx'}")


if __name__ == "__main__":
    main()
