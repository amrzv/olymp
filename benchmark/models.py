"""Core data structures: Problem and Solution.

A `Problem` is one olympiad problem extracted from the markdown tree. Only
problems that have an answer (`Відповідь`) are kept for benchmarking — pure
proof problems are excluded upstream by the parser.

A `Solution` is one LLM's attempt at a problem: the full reasoning plus the
extracted final answer, and (after stage 2) the judge's verdict on whether the
answer matches the reference.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Optional

_SAVE_LOCK = Lock()


def _write_group(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _date_group(directory, model):
    first = None
    for path in sorted(directory.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("model") == model and "solutions" in data:
            if data.get("model_date"):
                return path, data
            if first is None:
                first = path, data
    return first


def saved_model_date(directory, model):
    group = _date_group(directory, model)
    return group[1].get("model_date") if group else None


def save_model_date(directory, model, date):
    if not date:
        return
    with _SAVE_LOCK:
        group = _date_group(directory, model)
        if group:
            path, data = group
            if data.get("model_date") != date:
                _write_group(path, {**data, "model_date": date})


@dataclass
class Problem:
    """A single olympiad problem with a checkable answer."""

    id: str  # unique key, e.g. "2006-2007/IV/8.md#1"
    year: str  # "2006-2007"
    stage: str  # "I" | "II" | "III" | "IV"
    grade: str  # class/grade form: "6".."11"
    number: str  # problem number within the file
    statement: str  # problem text (LaTeX preserved)
    answer: str  # reference answer (the ground truth)
    relpath: str  # source file path, posix, relative to repo root
    location: Optional[str] = None  # e.g. "Слов'янськ"
    round: Optional[str] = None  # round index in multi-round files ("N тур")
    reference_solution: Optional[str] = None  # official solution, if present

    # LLM-produced solutions, keyed by provider name (filled in at runtime).
    solutions: dict[str, "Solution"] = field(default_factory=dict, repr=False)


@dataclass
class Verdict:
    """The solver's judgment of whether its own answer matches the reference."""

    is_match: bool
    reasoning: str


@dataclass
class RecoveryAttempt:
    answer: str = ""
    error: Optional[str] = None
    truncated: bool = False
    raw_response: Optional[str] = None
    reasoning: Optional[str] = None
    stop_reason: Optional[str] = None


@dataclass
class Solution:
    """One LLM's full solution and final answer for a problem."""

    problem_id: str
    model: str
    solution: str  # full step-by-step reasoning
    answer: Optional[str]  # null and blank answers are retried unless permanently failed
    error: Optional[str] = None  # failure or truncation details
    verdict: Optional[Verdict] = None  # populated in stage 2
    # Request diagnostics are transient; saved entries use the same five fields.
    truncated: bool = False
    raw_response: Optional[str] = None
    reasoning: Optional[str] = None
    recovery: Optional[RecoveryAttempt] = None
    stop_reason: Optional[str] = None
    retryable: bool = False

    @property
    def has_answer(self) -> bool:
        return bool(self.answer and self.answer.strip())

    # ---- serialization -------------------------------------------------
    def to_dict(self) -> dict:
        verdict = asdict(self.verdict) if self.verdict else None
        return {
            "problem_id": self.problem_id,
            "model": self.model,
            "solution": self.solution if self.solution.strip() else (self.reasoning or ""),
            "answer": self.answer,
            "error": self.error if self.error and self.error.startswith(("AnswerRecoveryPending:", "PermanentError:", "TemporaryError:")) else ("TruncatedGenerationError" if self.truncated else self.error),
            "verdict": verdict,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Solution":
        verdict = d.get("verdict")
        if verdict and verdict.get("judge_model", d["model"]) != d["model"]:
            verdict = None  # Legacy cross-model verdicts must be judged again by the solver.
        # Read older verbose entries, but never write their duplicate diagnostics.
        recovery = d.get("recovery") or {}
        error = d.get("error")
        classified = bool(error and error.startswith(("AnswerRecoveryPending:", "PermanentError:", "TemporaryError:")))
        cause = error.partition(":")[2].lstrip() if classified else (error or "")
        truncated = bool(d.get("truncated")) or cause.startswith("TruncatedGenerationError")
        solution = d.get("solution", "")
        answer = d.get("answer", "")
        if not (answer or "").strip() and recovery.get("answer"):
            answer = recovery["answer"]
        return cls(
            problem_id=d["problem_id"],
            model=d["model"],
            solution=solution if solution.strip() else (d.get("reasoning") or ""),
            answer=answer,
            error="TruncatedGenerationError" if truncated and not classified else error,
            verdict=Verdict(is_match=verdict["is_match"], reasoning=verdict["reasoning"]) if verdict else None,
            truncated=truncated,
        )

    def save(self, path: Path) -> None:
        """Update one problem without losing other answers or concurrent verdicts."""
        path = Path(path)
        with _SAVE_LOCK:
            group = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            solutions = self._decode_group(group, path) if path.exists() else {}
            if any(sol.model != self.model for sol in solutions.values()):
                raise ValueError(f"{path} contains a different model; refusing to overwrite it.")
            solutions[self.problem_id] = self
            ordered_ids = sorted(solutions, key=lambda pid: [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", pid)])
            data = {
                "model": self.model,
                "solutions": [{key: value for key, value in solutions[pid].to_dict().items() if key != "model"} for pid in ordered_ids],
            }
            if group.get("model_date"):
                data["model_date"] = group["model_date"]
            _write_group(path, data)

    @classmethod
    def load_all(cls, path: Path) -> dict[str, "Solution"]:
        if not path.exists():
            return {}
        return cls._decode_group(json.loads(path.read_text(encoding="utf-8")), path)

    @classmethod
    def _decode_group(cls, data, path):
        if not isinstance(data, dict):
            raise ValueError(f"Invalid solution file: {path}")
        if "problem_id" in data:
            # Accept the old single-answer format when migrating saved results.
            sol = cls.from_dict(data)
            return {sol.problem_id: sol}
        if not isinstance(data.get("model"), str) or not isinstance(data.get("solutions"), list):
            raise ValueError(f"Invalid grouped solution file: {path}")
        solutions = {}
        for item in data["solutions"]:
            sol = cls.from_dict({**item, "model": data["model"]})
            if sol.problem_id in solutions:
                raise ValueError(f"Duplicate problem ID {sol.problem_id!r} in {path}")
            solutions[sol.problem_id] = sol
        return solutions

    @classmethod
    def load(cls, path: Path, problem_id: str) -> Optional["Solution"]:
        return cls.load_all(path).get(problem_id)


GROUPED_MODEL_FAMILIES = {"gpt", "claude", "phi", "grok", "gemini"}


def model_directory(model: str) -> str:
    """Return the relative run directory, grouping selected model families."""
    label = model.replace("\\", "/").rsplit("/", 1)[-1]
    family, separator, variant = label.partition("-")
    grouped = bool(separator and variant and family.lower() in GROUPED_MODEL_FAMILIES)
    if grouped:
        label = variant
    label = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", label).strip(" .")[:120].rstrip(" .") or "model"
    if re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", label, re.IGNORECASE):
        label = "_" + label
    return f"{family.lower()}/{label}" if grouped else label


def solution_path(solutions_dir: Path, model_dir: str, problem: Problem) -> Path:
    """Mirror each source Markdown file as one JSON file, including all rounds."""
    return Path(solutions_dir) / model_dir / Path(problem.relpath).with_suffix(".json")
