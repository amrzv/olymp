"""Aggregate judged solutions into pass-rate charts and tables (eval.md).

An Overall section reports the total problem count and each model's overall
pass rate (table + a bar chart, one bar per model). Three further groupings
follow, each with grouped bars, a line chart of the same pass rates, and a
markdown table with a `total` problem count per category:
  1. by year   (2006-2007, 2007-2008, ...)
  2. by stage  (I, II, III, IV)
  3. by grade  (6, 7, 8, 9, 10, 11) across all years

Bars are heighted by pass rate (%) but labelled with the absolute number of
problems solved; chart legends/axes use model names (Agent.model).

A "pass" is a solution whose final answer the judge ruled equivalent to the
reference. Pass rate within a group = matches / judged attempts.

The Overall table reads dates from saved solution groups; generating a report
never requests metadata.
"""

from __future__ import annotations

import logging
import os
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from itertools import cycle
from pathlib import Path
from textwrap import fill
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .models import GROUPED_MODEL_FAMILIES, Problem, Solution, saved_model_date, solution_path
from .parser import problem_file_metadata

_STAGE_ORDER = ["I", "II", "III", "IV"]
log = logging.getLogger(__name__)
_AGGREGATE_MODEL_NAMES = {
    "claude-fable-5-2": "Claude Fable 5.2",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-opus-5-6": "Claude Opus 5.6",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-sonnet-5-6": "Claude Sonnet 5.6",
    "deepseek-r1-distill-qwen-32b": "DeepSeek R1 32B",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-4-argon": "Gemini 4 Argon",
    "gemini-4-carbon": "Gemini 4 Carbon",
    "gemini-4-neon": "Gemini 4 Neon",
    "gemini-helium": "Gemini Helium",
    "gemma-4-12b-qat": "Gemma 4 12B",
    "gpt-6-astra": "GPT-6 Astra",
    "gpt-6-luna": "GPT-6 Luna",
    "gpt-6.1-sol": "GPT-6.1 Sol",
    "gpt-6.1-terra": "GPT-6.1 Terra",
    "gpt-6.2-astra": "GPT-6.2 Astra",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "grok-4.3": "Grok 4.3",
    "grok-4.5": "Grok 4.5",
    "grok-4.6": "Grok 4.6",
    "grok-4.7": "Grok 4.7",
    "mathstral-7b-v0.1": "MathΣtral",
    "muse-glimmer": "Muse Glimmer",
    "phi-3.1-mini-128k-instruct": "Phi 3.1 mini",
    "phi-4-mini-reasoning": "Phi 4 mini",
    "qwen/qwen3.8-27b": "Qwen 3.8 27B",
    "thinkingmachines/inkling-2-mini": "Inkling 2 Mini",
    "utter-project_eurollm-22b-instruct-2512": "EuroLLM",
}
_RECORD_COLUMNS = [
    "problem_id",
    "year",
    "stage",
    "grade",
    "provider",
    "model",
    "error",
    "truncated",
    "partial_with_answer",
    "judged",
    "is_match",
]


def _model_name(provider: str, model_names: dict[str, str] | None = None) -> str:
    """Display name for a provider — its model id (Agent.model), e.g. 'gpt-5'."""
    if model_names and provider in model_names:
        return model_names[provider]
    return provider


def _record(problem: Problem, provider: str, sol: Solution) -> dict:
    return {
        "problem_id": problem.id,
        "year": problem.year,
        "stage": problem.stage,
        "grade": problem.grade,
        "provider": provider,
        "model": sol.model,
        "error": bool(sol.error),
        "truncated": sol.truncated,
        "partial_with_answer": sol.truncated and sol.has_answer,
        "judged": sol.verdict is not None,
        "is_match": bool(sol.verdict and sol.verdict.is_match),
    }


def gather_records(
    problems: list[Problem],
    providers: list[str],
    solutions_dir: Path,
) -> pd.DataFrame:
    """Build a tidy DataFrame of judged attempts, one row per (problem, provider)."""
    rows = []
    for p in problems:
        for prov in providers:
            path = solution_path(solutions_dir, prov, p)
            sol = Solution.load(path, p.id)
            if sol is None:
                continue
            rows.append(_record(p, prov, sol))
    return pd.DataFrame(rows, columns=_RECORD_COLUMNS)


def build_aggregate_report(
    problems: list[Problem],
    solutions_dir: Path,
    out_path: Path,
    charts_dir: Path,
    *,
    source_root: Path = Path("."),
) -> pd.DataFrame:
    """Compare every saved model/run, independently of the active agents or limit."""
    catalog = {p.id: p for p in problems}
    rows, providers = [], []
    solutions_dir = Path(solutions_dir)
    runs = defaultdict(list)
    for path in sorted(solutions_dir.rglob("*.json")):
        parts = path.relative_to(solutions_dir).parts
        if len(parts) < 2:
            continue
        # A run is followed by its source tree (year/stage/...). Bare family
        # names used as legacy flat runs still have a stage in position two.
        grouped = parts[0] in GROUPED_MODEL_FAMILIES and len(parts) > 3 and parts[2] not in _STAGE_ORDER
        run = "/".join(parts[:2]) if grouped else parts[0]
        runs[run].append(path)
    for run, paths in runs.items():
        directory = solutions_dir / run
        saved: dict[str, Solution] = {}
        for path in paths:
            for pid, sol in Solution.load_all(path).items():
                if pid in saved:
                    raise ValueError(f"Duplicate saved problem {pid!r} in {directory}.")
                saved[pid] = sol
        if not saved:
            continue
        if len({sol.model for sol in saved.values()}) != 1:
            raise ValueError(f"{directory} contains different models. Use separate model/run directories.")
        providers.append(run)
        for pid, sol in saved.items():
            if pid not in catalog:
                # Historical results still count if the source is no longer in the catalog.
                relpath, separator, number = pid.rpartition("#")
                metadata = problem_file_metadata(relpath)
                if not separator or not number or metadata is None:
                    raise ValueError(f"Cannot determine problem metadata for {pid!r} in {directory}.")
                year, stage, grade, location = metadata
                catalog[pid] = Problem(
                    id=pid,
                    year=year,
                    stage=stage,
                    grade=grade,
                    number=number.rsplit(".", 1)[-1],
                    statement="",
                    answer="",
                    relpath=relpath,
                    location=location,
                )
            rows.append(_record(catalog[pid], run, sol))
    return _write_report(
        pd.DataFrame(rows, columns=_RECORD_COLUMNS),
        list(catalog.values()),
        providers,
        out_path,
        charts_dir,
        solutions_dir=solutions_dir,
        model_aliases=_AGGREGATE_MODEL_NAMES,
        source_root=source_root,
    )


def _ordered(values, dim: str) -> list:
    vals = list(values)
    if dim == "stage":
        return [s for s in _STAGE_ORDER if s in vals]
    if dim == "grade":
        return sorted(vals, key=int)
    return sorted(vals)


def _pass_pivot(df: pd.DataFrame, dim: str, providers: list[str]):
    """Return (rate_pivot, count_pivot) for a grouping dimension.

    rate_pivot[cat][provider] = pass rate (0..1); count_pivot = (matches, judged).
    """
    judged = df[df["judged"]]
    cats = _ordered(judged[dim].unique() if not judged.empty else [], dim)
    rate = pd.DataFrame(index=cats, columns=providers, dtype=float)
    counts: dict[tuple[str, str], tuple[int, int]] = {}
    for cat in cats:
        for prov in providers:
            sub = judged[(judged[dim] == cat) & (judged["provider"] == prov)]
            n = len(sub)
            m = int(sub["is_match"].sum())
            counts[(cat, prov)] = (m, n)
            rate.loc[cat, prov] = (m / n) if n else np.nan
    return rate, counts


def _category_totals(problems: list[Problem], dim: str) -> dict[str, int]:
    """Total number of problems per category for a grouping dimension.

    Counts problem objects (each problem treated as unique), so the totals match
    the attempt counts the report is built from rather than deduping by id.
    """
    totals: dict[str, int] = {}
    for p in problems:
        cat = str(getattr(p, dim))
        totals[cat] = totals.get(cat, 0) + 1
    return totals


_MIN_WIDTH_INCHES = 12
_INCHES_PER_MODEL = 2
_BAR_GROUP_WIDTH = 0.8  # Fraction of one category's horizontal space.
_MODEL_LABEL_CHARS = 24
_FONT_SIZE = "large"
_LEGEND_FONT_SIZE = "xx-large"


@contextmanager
def _chart(path: Path, title: str, model_count: int):
    width = max(_MIN_WIDTH_INCHES, _INCHES_PER_MODEL * model_count)
    fig, ax = plt.subplots(figsize=(width, width / 2))
    try:
        ax.set_title(title, fontsize=_FONT_SIZE)
        ax.set_ylabel("Pass rate (%)", fontsize=_FONT_SIZE)
        ax.tick_params(labelsize=_FONT_SIZE)
        ax.set_ylim(0, 105)  # Headroom for count labels.
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        yield ax
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    finally:
        plt.close(fig)


def _label_counts(ax, bars, labels):
    ax.bar_label(bars, labels=labels, padding=2, fontsize=_FONT_SIZE)


def _category_charts(rate: pd.DataFrame, counts: dict, title: str, bar_path: Path, line_path: Path, model_names: dict[str, str]) -> None:
    """Plot each model's pass rates as grouped bars and as a line in the same color."""
    cats = list(rate.index)
    provs = list(rate.columns)
    x = np.arange(len(cats))
    width = _BAR_GROUP_WIDTH / len(provs)
    visible = (marker for marker, name in Line2D.markers.items() if name != "nothing")
    markers = cycle(sorted(visible, key=lambda marker: marker not in Line2D.filled_markers))
    lw = plt.rcParams["lines.linewidth"]
    with _chart(bar_path, title, len(provs)) as bar_ax, _chart(line_path, title, len(provs)) as line_ax:
        for i, prov in enumerate(provs):
            vals = rate[prov].to_numpy(dtype=float) * 100
            offset = (i - (len(provs) - 1) / 2) * width
            label = model_names[prov]
            bars = bar_ax.bar(x + offset, vals, width, label=label)
            _label_counts(bar_ax, bars, [str(counts[cat, prov][0]) if counts[cat, prov][1] else "" for cat in cats])
            line_ax.plot(x, vals, color=bars.patches[0].get_facecolor(), marker=next(markers), linewidth=lw * max(4 - i, 1), label=label)
        line_ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        line_ax.margins(x=0.075)  # Keep the last markers clear of the larger legend.
        for ax in (bar_ax, line_ax):
            ax.set_xticks(x, labels=cats)
            ax.legend(title="model", loc="upper right", fontsize=_LEGEND_FONT_SIZE, title_fontsize=_LEGEND_FONT_SIZE,
                      borderaxespad=0.2, borderpad=0.2, labelspacing=0.2)


def _overall_order(df: pd.DataFrame, providers: list[str]) -> list[str]:
    rates = df.loc[df["judged"].astype(bool)].groupby("provider")["is_match"].mean()
    return rates.reindex(providers).sort_values(ascending=False, kind="stable", na_position="last").index.tolist()


def _overall_chart(df: pd.DataFrame, providers: list[str], path: Path, model_names: dict[str, str] | None = None) -> None:
    """One bar per provider (height = overall pass rate %), labelled with the
    absolute number of problems solved; x-axis uses model names."""
    labels, rates, solved = [], [], []
    for prov in providers:
        sub = df[df["provider"] == prov]
        judged = int(sub["judged"].sum())
        correct = int(sub["is_match"].sum())
        labels.append(fill(_model_name(prov, model_names), _MODEL_LABEL_CHARS))
        rates.append((correct / judged * 100.0) if judged else 0.0)
        solved.append(str(correct) if judged else "N/A")
    x = np.arange(len(providers))
    with _chart(path, "Overall pass rate", len(providers)) as ax:
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        bars = ax.bar(x, rates, _BAR_GROUP_WIDTH, color=colors)
        _label_counts(ax, bars, solved)
        ax.set_xticks(x, labels=labels)


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def _rate_table(rate: pd.DataFrame, counts: dict, totals: dict, dim_label: str, providers: list[str], model_names: dict[str, str] | None = None) -> str:
    headers = [dim_label, "total"] + [_model_name(prov, model_names) for prov in providers]
    rows = []
    for cat in rate.index:
        cells = [str(cat), str(totals.get(cat, 0))]
        for prov in providers:
            m, n = counts.get((cat, prov), (0, 0))
            cells.append(f"{(m / n * 100):.0f}%" if n else "—")
        rows.append(cells)
    return _md_table(headers, rows)


def _overall_table(df: pd.DataFrame, providers: list[str], model_names: dict[str, str], dates: dict) -> str:
    headers = ["model", "pass rate", "data"]
    rows = []
    for prov in providers:
        sub = df[df["provider"] == prov]
        judged = int(sub["judged"].sum())
        correct = int(sub["is_match"].sum())
        rate = f"{correct / judged * 100:.1f}%" if judged else "—"
        rows.append([model_names[prov], rate, dates[prov] or "—"])
    return _md_table(headers, rows)


_DIMS = [
    ("year", "Year", "passrate_by_year.svg", "Pass rate by year"),
    ("stage", "Stage", "passrate_by_stage.svg", "Pass rate by stage"),
    ("grade", "Grade (class form)", "passrate_by_grade.svg", "Pass rate by grade"),
]


def build_report(
    problems: list[Problem],
    providers: list[str],
    solutions_dir: Path,
    out_path: Path,
    charts_dir: Path,
    *,
    model_names: dict[str, str] | None = None,
    source_root: Path = Path("."),
) -> pd.DataFrame:
    """Generate charts + eval.md. Returns the records DataFrame."""
    return _write_report(
        gather_records(problems, providers, solutions_dir),
        problems,
        providers,
        out_path,
        charts_dir,
        solutions_dir=solutions_dir,
        model_names=model_names,
        source_root=source_root,
    )


def _warn_unjudged(df, problems, providers, model_names):
    expected = {p.id for p in problems if p.answer}
    for run in providers:
        rows = df[(df["provider"] == run) & df["problem_id"].isin(expected)]
        saved = rows["problem_id"].nunique()
        if saved < len(expected):
            log.warning("%s [%s]: %d/%d solutions saved", model_names[run], run, saved, len(expected))
            continue
        unjudged = rows.loc[~rows["judged"].astype(bool), "problem_id"].nunique()
        if unjudged:
            log.warning("%s [%s]: %d/%d solutions unjudged", model_names[run], run, unjudged, saved)


def _hardest_section(df, problems, out_path, source_root):
    section = ["## Most complicated problems", ""]
    correct = df.loc[df["judged"].astype(bool)].groupby("problem_id")["is_match"].sum()
    minimum = correct.min()
    hardest = set(correct.index[correct == minimum])
    for p in sorted(problems, key=lambda p: p.id):
        if p.id in hardest:
            target = (Path(source_root) / p.relpath).resolve()
            url = quote(Path(os.path.relpath(target, out_path.parent)).as_posix())
            section.append(f"* [{p.id}]({url})")
    return section + [""]


def _write_report(
    df: pd.DataFrame,
    problems: list[Problem],
    providers: list[str],
    out_path: Path,
    charts_dir: Path,
    *,
    solutions_dir: Path,
    model_names: dict[str, str] | None = None,
    model_aliases: dict[str, str] | None = None,
    source_root: Path = Path("."),
) -> pd.DataFrame:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    charts_dir = Path(charts_dir)
    rel_charts = charts_dir.name if charts_dir.parent == out_path.parent else str(charts_dir)

    total_problems = len(problems)
    providers = _overall_order(df, providers)
    model_names = {prov: _model_name(prov, model_names) for prov in providers}
    for prov in providers:
        saved_models = df.loc[df["provider"] == prov, "model"]
        if not saved_models.empty:
            model_names[prov] = saved_models.iloc[0]
    aliases = model_aliases or {}
    dates = {prov: saved_model_date(solutions_dir / prov, model_names[prov]) for prov in providers}
    _warn_unjudged(df, problems, providers, model_names)
    model_names = {prov: aliases.get(name, aliases.get(name.rsplit("/", 1)[-1], name)) for prov, name in model_names.items()}
    duplicate_names = Counter(model_names.values())
    model_names = {prov: f"{name} [{prov}]" if duplicate_names[name] > 1 else name for prov, name in model_names.items()}
    hardest = _hardest_section(df, problems, out_path, source_root)

    parts = [
        "# LLM Benchmark — Ukrainian Math Olympiad",
        "",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M}._",
        "",
        f"* Total problems: {total_problems}.",
        "",
        "* Pass = the judge ruled the model's final answer equivalent to the reference answer. Pass rate = correct / judged attempts.",
        "",
        "## Overall",
        "",
    ]

    if df.empty or not df["judged"].any():
        parts += [_overall_table(df, providers, model_names, dates), ""]
        parts.append("\n_No judged solutions found. Run stage 1 (solve) and " "stage 2 (judge) first._\n")
        out_path.write_text("\n".join(parts + [""] + hardest), encoding="utf-8")
        return df

    _overall_chart(df, providers, charts_dir / "passrate_overall.svg", model_names)
    parts += [
        f"![Overall pass rate]({rel_charts}/passrate_overall.svg)",
        "",
        _overall_table(df, providers, model_names, dates),
        "",
    ]

    for dim, label, fname, title in _DIMS:
        rate, counts = _pass_pivot(df, dim, providers)
        if rate.empty:
            continue
        totals = _category_totals(problems, dim)
        line_fname = f"passrate_by_{dim}_line.svg"
        _category_charts(rate, counts, title, charts_dir / fname, charts_dir / line_fname, model_names)
        parts += [
            f"## {title}",
            "",
            f"![{title}]({rel_charts}/{fname})",
            "",
            f"![{title} (line chart)]({rel_charts}/{line_fname})",
            "",
            _rate_table(rate, counts, totals, label, providers, model_names),
            "",
        ]

    out_path.write_text("\n".join(parts + hardest), encoding="utf-8")
    return df
