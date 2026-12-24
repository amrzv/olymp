"""Parse the markdown problem tree into Problem objects.

File layout: YYYY-YYYY/<Stage>/[Location/...]/<grade>.md
Stage-IV training-camp README.md collections without grade filenames are
treated as grade 11. Other README files remain excluded.

Structure is detected with real parsers rather than ad-hoc regex:
  * `markdown-it-py` tokenizes the file so headings are found robustly (and
    `#` characters inside fenced ```math``` blocks are never mistaken for
    headings). Problems are headings whose title starts with a number
    (`# 1`, `## 2`); day separators like `# Перший день` are skipped.
  * `BeautifulSoup` parses the `<details>`/`<summary>` HTML that holds the
    answer and (optionally nested) solution.

Answer lives in `<details><summary>Відповідь</summary>...`; the solution, when
present, is a nested `<details><summary>Розв'язання</summary>...`. Proof-only
problems (a `Розв'язання` block with no `Відповідь`) are dropped — they have no
checkable answer.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

from .models import Problem

_YEAR = re.compile(r"^\d{4}-\d{4}$")
_NUMERIC = re.compile(r"^(\d+)")
_VALID_STAGES = {"I", "II", "III", "IV"}
_TRAINING_CAMP = re.compile(r"^відбірково[-\s]+тренувальні\s+збори\b", re.IGNORECASE)

_md = MarkdownIt("commonmark")  # need block rules (headings, fenced code)


def _split_into_problems(text: str) -> Iterator[tuple[int, str, str]]:
    """Yield (round, number, block_text) for each numbered heading in the file.

    `round` is the 1-based index of the enclosing level-1 (`#`) section. Most
    files are a single round; multi-round selection sets restart their numbering
    under successive `# N тур` headers, so the round is what tells an otherwise
    identical problem number apart (used by load_problems only when it repeats).
    """
    lines = text.split("\n")
    tokens = _md.parse(text)

    headings: list[tuple[int, int, int, str]] = []  # (level, start, end, title)
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.map:
            level = int(tok.tag[1:])  # 'h1' -> 1, 'h2' -> 2, ...
            title = tokens[i + 1].content if i + 1 < len(tokens) else ""
            headings.append((level, tok.map[0], tok.map[1], title))

    round_no = 0
    for j, (level, _start, end, title) in enumerate(headings):
        if level == 1:
            round_no += 1
        m = _NUMERIC.match(title.strip())
        if not m:
            continue  # day/round separator or other non-problem heading
        next_start = headings[j + 1][1] if j + 1 < len(headings) else len(lines)
        block = "\n".join(lines[end:next_start])
        yield round_no, m.group(1), block


def _extract(block: str) -> tuple[str, str | None, str | None]:
    """Return (statement, answer, solution) for one problem block.

    The statement is kept as raw markdown (LaTeX preserved); only the
    `<details>` HTML is run through BeautifulSoup.
    """
    idx = block.find("<details")
    if idx == -1:
        return block.strip(), None, None

    statement = block[:idx].strip()
    soup = BeautifulSoup(block[idx:], "html.parser")

    outer = soup.find("details")
    if outer is None:
        return statement, None, None

    summary = outer.find("summary")
    label = summary.get_text(strip=True) if summary else ""

    nested = outer.find("details")  # solution nested inside the answer block
    solution = None
    if nested is not None:
        nested.extract()  # detach so the answer body excludes it
        nested_summary = nested.find("summary")
        if nested_summary:
            nested_summary.extract()
        solution = nested.get_text().strip() or None

    if summary is not None:
        summary.extract()
    body = outer.get_text().strip() or None

    if "Відповідь" in label:
        return statement, body, solution
    # proof-only block: `body` is actually the solution, there is no answer
    return statement, None, body


def problem_file_metadata(rel: str | Path) -> tuple[str, str, str, str | None] | None:
    """Read year, stage, grade and location from a source-relative Markdown path."""
    rel = Path(rel)
    parts = rel.parts
    if len(parts) < 3 or rel.suffix.lower() != ".md":
        return None
    year, stage = parts[0], parts[1]
    if not _YEAR.match(year) or stage not in _VALID_STAGES:
        return None
    grade = rel.stem
    if rel.name.lower() == "readme.md" and stage == "IV" and any(_TRAINING_CAMP.match(part) for part in parts[2:-1]):
        grade = "11"
    if not grade.isdigit():
        return None
    return year, stage, grade, "/".join(parts[2:-1]) or None


def load_problems(root: str | Path) -> list[Problem]:
    """Load all problems that have a reference answer from the tree at `root`."""
    root = Path(root)
    problems: list[Problem] = []

    for md in sorted(root.rglob("*.md")):
        rel = md.relative_to(root)
        metadata = problem_file_metadata(rel)
        if metadata is None:
            continue
        year, stage, grade, location = metadata
        text = md.read_text(encoding="utf-8")

        parsed = []  # (round, number, statement, answer, solution)
        for round_no, number, block in _split_into_problems(text):
            statement, answer, solution = _extract(block)
            if not answer:
                continue  # proof-only: no checkable answer
            parsed.append((round_no, number, statement, answer, solution))

        # Qualify ids/paths by round only when a number actually repeats within
        # the file (multi-round "N тур" sets); single-round files keep plain ids.
        num_counts: dict[str, int] = {}
        for _round, number, *_ in parsed:
            num_counts[number] = num_counts.get(number, 0) + 1
        multi_round = any(c > 1 for c in num_counts.values())

        for round_no, number, statement, answer, solution in parsed:
            rnd = str(round_no) if multi_round else None
            pid = f"{rel.as_posix()}#{rnd}.{number}" if rnd else f"{rel.as_posix()}#{number}"
            problems.append(
                Problem(
                    id=pid,
                    year=year,
                    stage=stage,
                    grade=grade,
                    number=number,
                    statement=statement,
                    answer=answer,
                    relpath=rel.as_posix(),
                    location=location,
                    reference_solution=solution,
                    round=rnd,
                )
            )

    return problems
