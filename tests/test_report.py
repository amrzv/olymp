import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from matplotlib import colormaps, rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import evaluate
from benchmark.models import Problem, Solution, Verdict, model_directory, solution_path
from benchmark.report import build_aggregate_report, build_report


class AggregateReportTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("evaluate.refresh_model_date", return_value=None))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.solutions = self.root / "solutions"
        self.out = self.root / "eval.md"
        self.charts = self.root / "charts"
        self.first = Problem(
            id="2006-2007/IV/10.md#1",
            year="2006-2007",
            stage="IV",
            grade="10",
            number="1",
            statement="Compute 2+2.",
            answer="4",
            relpath="2006-2007/IV/10.md",
        )
        self.second = replace(
            self.first,
            id="2007-2008/II/8.md#1",
            year="2007-2008",
            stage="II",
            grade="8",
            relpath="2007-2008/II/8.md",
        )

    def save(self, problem, run, model, correct=None):
        solution = Solution(
            problem.id,
            model,
            "Computed.",
            "4",
            verdict=Verdict(correct, "Compared.") if correct is not None else None,
        )
        path = solution_path(self.solutions, run, problem)
        solution.save(path)
        return path

    def build(self, problems=None):
        return build_aggregate_report(
            problems if problems is not None else [self.first, self.second],
            self.solutions,
            self.out,
            self.charts,
        )

    def test_all_models_and_sections_use_saved_verdicts_without_changing_solutions(self):
        paths = [
            self.save(self.first, "alpha", "org/alpha", True),
            self.save(self.second, "alpha", "org/alpha", False),
            self.save(self.first, "beta", "org/beta", True),
            self.save(self.second, "pending", "org/pending"),
        ]
        before = {path: path.read_bytes() for path in paths}
        records = self.build()
        self.assertEqual(len(records), 4)
        self.assertEqual(int(records["judged"].sum()), 3)
        self.assertEqual(int(records["is_match"].sum()), 2)
        report = self.out.read_text(encoding="utf-8")
        self.assertIn("| org/alpha | 50.0% |", report)
        self.assertIn("| org/beta | 100.0% |", report)
        self.assertIn("org/pending", report)
        self.assertIn("Total problems: 2.", report)
        for title, filename in (
            ("Overall", "passrate_overall.svg"),
            ("Pass rate by year", "passrate_by_year.svg"),
            ("Pass rate by stage", "passrate_by_stage.svg"),
            ("Pass rate by grade", "passrate_by_grade.svg"),
        ):
            self.assertIn(f"## {title}", report)
            self.assertIn(f"charts/{filename}", report)
            path = self.charts / filename
            self.assertEqual(ET.parse(path).getroot().tag, "{http://www.w3.org/2000/svg}svg")
            svg = path.read_text(encoding="utf-8")
            self.assertIn("org/alpha", svg)
            self.assertIn("org/beta", svg)
            if title != "Overall":
                line_name = path.stem + "_line.svg"
                section = report.split(f"## {title}\n")[1].split("\n## ")[0]
                self.assertLess(section.index(filename), section.index(line_name))
                self.assertLess(section.index(line_name), section.index("| "))
                self.assertEqual(ET.parse(self.charts / line_name).getroot().tag, "{http://www.w3.org/2000/svg}svg")
        self.assertNotIn("passrate_overall_line", report)
        self.assertEqual({path: path.read_bytes() for path in paths}, before)
        self.assertIn("N/A", (self.charts / "passrate_overall.svg").read_text(encoding="utf-8"))

    def test_named_runs_of_the_same_model_remain_separate_series(self):
        self.save(self.first, "alpha--q4", "org/alpha", True)
        self.save(self.first, "alpha--q8", "org/alpha", False)
        records = self.build()
        self.assertEqual(set(records["provider"]), {"alpha--q4", "alpha--q8"})
        report = self.out.read_text(encoding="utf-8")
        self.assertIn("| org/alpha [alpha--q4] | 100.0% |", report)
        self.assertIn("| org/alpha [alpha--q8] | 0.0% |", report)
        self.assertIn("Total problems: 2.", report)

    def test_grok_and_gemini_variants_are_separate_runs(self):
        runs = {"grok-4.7": "grok/4.7", "gemini-3.8-flash": "gemini/3.8-flash", "gemini-3.5-flash-lite": "gemini/3.5-flash-lite"}
        for model, run in runs.items():
            self.assertEqual(model_directory(model), run)
            self.save(self.first, run, model, True)
        with patch.object(Figure, "savefig"):
            records = self.build([self.first])
        self.assertEqual(dict(zip(records["model"], records["provider"])), runs)

    def test_family_runs_and_tied_minimum_correct_counts(self):
        third = replace(self.second, id=self.second.relpath + "#2", number="2")
        for model in ("gpt-6.1-terra", "gpt-6.1-sol", "claude-sonnet-5-5", "phi-3.1-mini"):
            run = model_directory("org/" + model)
            self.assertEqual(run, model.replace("-", "/", 1))
            for p in (self.first, self.second, third):
                self.save(p, run, model, p == third or model != "phi-3.1-mini")
        with patch.object(Figure, "savefig"):
            df = build_aggregate_report([self.first, self.second, third], self.solutions, self.out, self.charts, source_root=self.root)
        self.assertEqual(len(df["provider"].unique()), 4)
        last = self.out.read_text(encoding="utf-8").split("## Most complicated problems\n")[1]
        self.assertIn("Fewest correct verdicts: 3.", last)
        self.assertEqual([line for line in last.splitlines() if line.startswith("* ")], [f"* [{p.id}]({p.relpath})" for p in (self.first, self.second)])

    def test_missing_and_null_warn_and_zero_is_a_valid_minimum(self):
        relpath = "2006-2007/II/Some city/7.md"
        missing = replace(self.first, relpath=relpath, id=relpath + "#2")
        run = model_directory("phi-4-mini")
        self.save(self.first, run, "phi-4-mini", False)
        self.save(self.second, run, "phi-4-mini")
        out = self.solutions / run / "eval.md"
        with self.assertLogs("benchmark.report", level="WARNING") as logs, patch.object(Figure, "savefig"):
            build_report([self.first, self.second, missing], [run], self.solutions, out, out.parent / "charts", source_root=self.root)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("phi-4-mini", logs.output[0])
        self.assertIn("2/3 solutions saved", logs.output[0])
        self.assertNotIn(missing.id, logs.output[0])
        self.assertNotIn(self.second.id, logs.output[0])
        last = out.read_text(encoding="utf-8").split("## Most complicated problems\n")[1]
        self.assertIn("Fewest correct verdicts: 0.", last)
        self.assertIn(f"* [{self.first.id}](../../../{self.first.relpath})", last)
        self.assertNotIn(self.second.id, last)
        self.assertNotIn(missing.id, last)

    def test_no_hardest_problem_until_at_least_one_judgment(self):
        self.save(self.first, "pending", "org/pending")
        self.build()
        last = self.out.read_text(encoding="utf-8").split("## Most complicated problems\n")[1]
        self.assertEqual(last.strip(), "No judged problems in scope.")

    def test_complete_run_warns_once_with_unjudged_count(self):
        third = replace(self.second, id=self.second.relpath + "#2", number="2")
        self.save(self.first, "alpha", "org/alpha", False)
        self.save(self.second, "alpha", "org/alpha")
        self.save(third, "alpha", "org/alpha")
        with self.assertLogs("benchmark.report", level="WARNING") as logs, patch.object(Figure, "savefig"):
            self.build([self.first, self.second, third])
        self.assertEqual([r.getMessage() for r in logs.records], ["org/alpha [alpha]: 2/3 solutions unjudged"])

    def test_all_tables_and_charts_share_overall_order_with_unjudged_last(self):
        self.save(self.first, "a_pending", "org/pending")
        self.save(self.first, "b_best", "org/best", True)
        for run in ("c_tie", "e_tie"):
            self.save(self.first, run, f"org/{run}", True)
            self.save(self.second, run, f"org/{run}", False)
        self.save(self.first, "d_zero", "org/zero", False)
        expected = ["org/best", "org/c_tie", "org/e_tie", "org/zero", "org/pending"]
        captured = []
        grouped = []
        line_markers = []

        def inspect(figure, path, *args, **kwargs):
            ax = figure.axes[0]
            if Path(path).stem != "passrate_overall":
                self.assertEqual([label.get_text() for label in ax.get_legend().get_texts()], expected)
                if Path(path).stem.endswith("_line"):
                    self.assertEqual([line.get_label() for line in ax.lines], expected)
                    markers = [line.get_marker() for line in ax.lines]
                    self.assertEqual(len(set(markers)), len(expected))
                    self.assertTrue(all(Line2D.markers[m] != "nothing" for m in markers))
                    line_markers.append(markers)
                    self.assertEqual([line.get_linewidth() for line in ax.lines], [10, 7.5, 5, 2.5, 2.5])
                    for i, line in enumerate(ax.lines):
                        self.assertEqual(line.get_color(), colormaps["tab10"](i))
                    if Path(path).stem == "passrate_by_year_line":
                        self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], [self.first.year, self.second.year])
                        self.assertEqual(list(ax.lines[1].get_ydata()), [100, 0])
                        self.assertTrue(math.isnan(ax.lines[0].get_ydata()[1]))
                    return
                grouped.append(Path(path).stem)
                if Path(path).stem == "passrate_by_year":
                    self.assertTrue(math.isnan(ax.containers[0].patches[1].get_height()))
                    self.assertEqual(ax.containers[1].patches[1].get_height(), 0)
                self.assertEqual([bars.get_label() for bars in ax.containers], expected)
                for index, bars in enumerate(ax.containers):
                    self.assertEqual(bars.patches[0].get_facecolor(), colormaps["tab10"](index))
                return
            captured.append([label.get_text() for label in ax.get_xticklabels()])
            self.assertEqual([bar.get_height() for bar in ax.patches], [100, 50, 50, 0, 0])
            self.assertEqual([label.get_text() for label in ax.texts], ["1", "1", "1", "0", "N/A"])
            for index, bar in enumerate(ax.patches):
                self.assertEqual(bar.get_facecolor(), colormaps["tab10"](index))

        with rc_context({"lines.linewidth": 2.5}), patch.object(Figure, "savefig", autospec=True, side_effect=inspect):
            self.build()
        self.assertEqual(captured, [expected])
        self.assertEqual(line_markers, [line_markers[0]] * 3)
        self.assertEqual(grouped, ["passrate_by_year", "passrate_by_stage", "passrate_by_grade"])
        report = self.out.read_text(encoding="utf-8")
        overall = report.split("## Overall\n", 1)[1].split("\n## ", 1)[0]
        rows = [line.split(" | ")[0][2:] for line in overall.splitlines() if line.startswith("| org/")]
        self.assertEqual(rows, expected * (len(rows) // len(expected)))
        self.assertGreaterEqual(len(rows), len(expected))
        for heading in ("Year", "Stage", "Grade (class form)"):
            self.assertIn("| " + " | ".join([heading, "total"] + expected) + " |", report)

    def test_models_and_source_dates_appear_in_overall_not_intro(self):
        self.save(self.first, "gemma", "google/gemma-4-12b-qat", True)
        evaluate.save_model_date(self.solutions / "gemma", "google/gemma-4-12b-qat", "2026-06-05")
        self.save(self.second, "beta", "org/beta", False)
        with patch.object(Figure, "savefig"):
            self.build()
        intro, overall = self.out.read_text(encoding="utf-8").split("## Overall", 1)
        self.assertIn("* Total problems: 2.", intro)
        self.assertNotIn("Models:", intro)
        self.assertIn("* Pass = ", intro)
        self.assertIn("| model | pass rate | data |", overall)
        self.assertIn("| Gemma 4 12B | 100.0% | 2026-06-05 |", overall)
        self.assertIn("| org/beta | 0.0% | — |", overall)

    def test_friendly_names_are_used_only_in_aggregate_report(self):
        models = {
            "gemma": ("google/gemma-4-12b-qat", "Gemma 4 12B"),
            "mathstral": ("mistralai/mathstral-7b-v0.1", "Math\u03a3tral"),
            "phi": ("phi-4-mini-reasoning", "Phi 4 mini"),
            "qwen": ("qwen/qwen3.8-27b", "Qwen 3.8 27B"),
            "inkling": ("thinkingmachines/inkling-2-mini", "Inkling 2 Mini"),
        }
        paths = [self.save(self.first, run, model, True) for run, (model, _) in models.items()]
        before = {path: path.read_bytes() for path in paths}
        records = self.build()
        self.assertEqual(set(records["model"]), {model for model, _ in models.values()})
        report = self.out.read_text(encoding="utf-8")
        for model, display in models.values():
            self.assertIn(f"| {display} | 100.0% |", report)
            self.assertNotIn(model, report)
            for svg in self.charts.glob("*.svg"):
                self.assertIn(display, svg.read_text(encoding="utf-8"))
        local_out = self.solutions / "gemma" / "eval.md"
        build_report([self.first], ["gemma"], self.solutions, local_out, local_out.parent / "charts")
        local_report = local_out.read_text(encoding="utf-8")
        self.assertIn("google/gemma-4-12b-qat", local_report)
        self.assertNotIn("Gemma 4 12B", local_report)
        self.assertEqual({path: path.read_bytes() for path in paths}, before)

    def test_friendly_names_still_distinguish_separate_runs(self):
        self.save(self.first, "gemma--q4", "google/gemma-4-12b-qat", True)
        self.save(self.first, "gemma--q8", "google/gemma-4-12b-qat", False)
        self.build()
        report = self.out.read_text(encoding="utf-8")
        self.assertIn("| Gemma 4 12B [gemma--q4] | 100.0% |", report)
        self.assertIn("| Gemma 4 12B [gemma--q8] | 0.0% |", report)

    def test_charts_are_wide_and_grouped_legends_are_inside_upper_right(self):
        self.save(self.first, "alpha", "org/alpha", True)
        self.save(self.second, "beta", "org/beta", False)
        captured = []

        def inspect(figure, path, *args, **kwargs):
            self.assertGreaterEqual(figure.get_size_inches()[0], 12)
            width, height = figure.get_size_inches()
            self.assertEqual(width, 2 * height)
            figure.canvas.draw()
            ax = figure.axes[0]
            legend = ax.get_legend()
            if Path(path).stem != "passrate_overall":
                self.assertIsNotNone(legend)
                self.assertGreater(legend.get_texts()[0].get_fontsize(), ax.get_xticklabels()[0].get_fontsize())
                axes_box = ax.get_window_extent()
                legend_box = legend.get_window_extent(figure.canvas.get_renderer())
                self.assertGreaterEqual(legend_box.x0, axes_box.x0)
                self.assertGreaterEqual(legend_box.y0, axes_box.y0)
                self.assertLessEqual(legend_box.x1, axes_box.x1)
                self.assertLessEqual(legend_box.y1, axes_box.y1)
                self.assertLess(axes_box.x1 - legend_box.x1, 15)
                self.assertLess(axes_box.y1 - legend_box.y1, 15)
            captured.append(Path(path).name)

        with patch.object(Figure, "savefig", autospec=True, side_effect=inspect):
            self.build()
        self.assertEqual(len(captured), 7)

    def test_historical_saved_results_outside_the_catalog_still_count(self):
        self.save(self.first, "alpha", "org/alpha", True)
        self.save(self.second, "alpha", "org/alpha", False)
        records = self.build([self.first])
        self.assertEqual(set(records["problem_id"]), {self.first.id, self.second.id})
        row = records.loc[records["problem_id"] == self.second.id].iloc[0]
        self.assertEqual((row["year"], row["stage"], row["grade"]), ("2007-2008", "II", "8"))
        self.assertIn("Total problems: 2.", self.out.read_text(encoding="utf-8"))

    def test_duplicate_catalog_entries_do_not_double_count_saved_results(self):
        self.save(self.first, "alpha", "org/alpha", True)
        records = self.build([self.first, self.first])
        self.assertEqual(len(records), 1)
        self.assertIn("Total problems: 1.", self.out.read_text(encoding="utf-8"))

    def test_historical_training_camp_readme_uses_grade_eleven(self):
        camp = "\u0412\u0456\u0434\u0431\u0456\u0440\u043a\u043e\u0432\u043e-" "\u0442\u0440\u0435\u043d\u0443\u0432\u0430\u043b\u044c\u043d\u0456 " "\u0437\u0431\u043e\u0440\u0438"
        relpath = f"2006-2007/IV/{camp}/README.md"
        problem = replace(self.first, id=relpath + "#1.4", relpath=relpath, grade="11")
        self.save(problem, "alpha", "org/alpha", True)
        records = self.build([])
        self.assertEqual(list(records["grade"]), ["11"])
        self.assertEqual(list(records["stage"]), ["IV"])

    def test_empty_directories_are_ignored_and_absent_solutions_are_supported(self):
        self.assertTrue(self.build().empty)
        self.assertNotIn("* Models:", self.out.read_text(encoding="utf-8"))
        self.assertIn("No judged solutions found", self.out.read_text(encoding="utf-8"))
        (self.solutions / "empty" / "charts").mkdir(parents=True)
        self.save(self.first, "pending", "org/pending")
        records = self.build()
        self.assertEqual(list(records["provider"]), ["pending"])
        self.assertIn("| org/pending | — | — |", self.out.read_text(encoding="utf-8"))
        self.assertIn("No judged solutions found", self.out.read_text(encoding="utf-8"))

    def test_mixed_models_or_duplicate_results_in_one_run_are_rejected(self):
        first = self.save(self.first, "mixed", "org/alpha", True)
        second = self.save(self.second, "mixed", "org/beta", True)
        with self.assertRaisesRegex(ValueError, "different models"):
            self.build()
        second.unlink()
        second.parent.mkdir(parents=True, exist_ok=True)
        second.write_bytes(first.read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate saved problem"):
            self.build()

    def test_limit_does_not_limit_aggregate_and_no_other_models_are_called(self):
        previous = self.save(self.second, "previous", "org/previous", True)
        before = previous.read_bytes()
        with patch("evaluate.ROOT", self.root), patch("evaluate.load_problems", return_value=[self.first, self.second]), patch.object(evaluate.LocalAgent, "validate_model"), patch.object(evaluate.LocalAgent, "_solve", return_value=evaluate.MathSolution(solution="Computed.", final_answer="4")) as solve, patch.object(evaluate.LocalAgent, "_judge", return_value=evaluate.JudgeVerdict(is_match=True, reasoning="Compared.")) as judge:
            evaluate.main(["--local", "org/current", "--limit", "1"])
        solve.assert_called_once_with(self.first)
        judge.assert_called_once_with("4", "4")
        aggregate = self.out.read_text(encoding="utf-8")
        self.assertIn("org/previous", aggregate)
        self.assertIn("org/current", aggregate)
        self.assertIn("2007-2008", aggregate)
        self.assertIn("Total problems: 2.", aggregate)
        current = (self.solutions / "current" / "eval.md").read_text(encoding="utf-8")
        self.assertIn("Total problems: 1.", current)
        self.assertNotIn("org/previous", current)
        self.assertEqual(previous.read_bytes(), before)

    def test_solve_only_and_judge_only_runs_refresh_aggregate(self):
        self.save(self.second, "previous", "org/previous", True)
        args = ["--local", "org/current", "--limit", "1"]
        with patch("evaluate.ROOT", self.root), patch("evaluate.load_problems", return_value=[self.first, self.second]), patch.object(evaluate.LocalAgent, "validate_model"), patch.object(evaluate.LocalAgent, "_solve", return_value=evaluate.MathSolution(solution="Computed.", final_answer="4")) as solve, patch.object(evaluate.LocalAgent, "_judge", return_value=evaluate.JudgeVerdict(is_match=True, reasoning="Compared.")) as judge:
            evaluate.main(args + ["--stage", "1"])
            solve.assert_called_once_with(self.first)
            judge.assert_not_called()
            report = self.out.read_text(encoding="utf-8")
            self.assertIn("org/current", report)
            self.assertIn("org/previous", report)
            self.assertNotIn("| org/current | 100.0% |", report)
            evaluate.main(args + ["--stage", "2"])
            self.assertEqual(solve.call_count, 1)
            judge.assert_called_once_with("4", "4")
            self.assertIn("| org/current | 100.0% |", self.out.read_text(encoding="utf-8"))

    def test_cloud_run_preserves_comparisons_with_other_saved_models(self):
        self.save(self.second, "previous", "org/previous", True)
        agent = evaluate.OpenAIAgent()
        agent.model = "test-cloud-model"
        self.save(self.first, agent.storage_name, agent.model)
        with patch("evaluate.ROOT", self.root), patch("evaluate.load_problems", return_value=[self.first, self.second]), patch("evaluate.build_agents", return_value={"openai": agent}), patch.object(agent, "client"), patch.object(agent, "_judge", return_value=evaluate.JudgeVerdict(is_match=False, reasoning="Compared.")) as judge:
            evaluate.main(["--providers", "openai", "--stage", "2"])
        judge.assert_called_once_with("4", "4")
        report = self.out.read_text(encoding="utf-8")
        self.assertIn(f"| {agent.model} | 0.0% |", report)
        self.assertIn("| org/previous | 100.0% |", report)


if __name__ == "__main__":
    unittest.main()
