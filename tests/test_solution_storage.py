import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import evaluate
from benchmark.models import Problem, Solution, Verdict, model_directory, solution_path
from benchmark.report import gather_records


class SolutionStorageTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("evaluate.refresh_model_date", return_value=None))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = "google/gemma-4-12b-qat"
        self.folder = model_directory(self.model)
        self.problem = Problem(
            id="2006-2007/IV/10.md#1",
            year="2006-2007",
            stage="IV",
            grade="10",
            number="1",
            statement="Compute 2+2.",
            answer="4",
            relpath="2006-2007/IV/10.md",
        )
        self.path = solution_path(self.root, self.folder, self.problem)
        self.enterContext(patch("evaluate.EVAL_OUT", self.root / "eval.md"))
        self.enterContext(patch("evaluate.CHARTS_DIR", self.root / "charts"))

    def solution(self, number="1", **kwargs):
        return Solution(f"2006-2007/IV/10.md#{number}", self.model, "Computed.", "4", **kwargs)

    def test_one_file_mirrors_the_original_source_path(self):
        self.assertEqual(self.path, self.root / "gemma-4-12b-qat/2006-2007/IV/10.json")
        other = replace(self.problem, id="2006-2007/IV/10.md#2", number="2")
        self.assertEqual(self.path, solution_path(self.root, self.folder, other))
        regional = replace(self.problem, relpath="2006-2007/II/Some city/10.md")
        self.assertEqual(
            solution_path(self.root, self.folder, regional),
            self.root / "gemma-4-12b-qat/2006-2007/II/Some city/10.json",
        )

    def test_model_is_stored_once_without_provider(self):
        self.solution().save(self.path)
        self.solution("2").save(self.path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(set(data), {"model", "solutions"})
        self.assertEqual(data["model"], self.model)
        self.assertEqual(len(data["solutions"]), 2)
        for item in data["solutions"]:
            self.assertEqual(set(item), {"problem_id", "solution", "answer", "error", "verdict"})

    def test_partial_solution_is_preferred_over_reasoning_in_saved_entry(self):
        for partial, expected in (("Partial proof", "Partial proof"), (" \n ", "Thinking")):
            with self.subTest(partial=partial):
                sol = Solution(
                    self.problem.id,
                    self.model,
                    partial,
                    "4",
                    error="Verbose truncation error",
                    truncated=True,
                    reasoning="Thinking",
                    raw_response="Raw JSON",
                    stop_reason="repetition",
                    verdict=Verdict(True, "Equivalent."),
                )
                sol.save(self.path)
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.assertEqual(
                    data["solutions"][0],
                    {
                        "problem_id": self.problem.id,
                        "solution": expected,
                        "answer": "4",
                        "error": "TruncatedGenerationError",
                        "verdict": {"is_match": True, "reasoning": "Equivalent."},
                    },
                )
                loaded = Solution.load(self.path, self.problem.id)
                self.assertTrue(loaded.truncated)
                self.assertFalse(evaluate._needs_solving(self.path, self.problem.id, self.model))

    def test_verbose_legacy_entries_are_compacted_without_losing_results(self):
        legacy = {
            "model": self.model,
            "solutions": [
                {
                    "problem_id": self.problem.id,
                    "solution": "Partial proof",
                    "answer": "4",
                    "error": "TruncatedGenerationError: verbose details",
                    "truncated": True,
                    "reasoning": "Thinking",
                    "raw_response": "Huge raw reply",
                    "stop_reason": "repetition",
                    "recovery": {"answer": "4", "reasoning": "Recovery thoughts"},
                    "verdict": {"is_match": True, "reasoning": "Equivalent.", "judge_model": self.model},
                },
                {
                    "problem_id": "2006-2007/IV/10.md#2",
                    "solution": "",
                    "answer": "",
                    "error": "TruncatedGenerationError",
                    "reasoning": "Only reasoning",
                    "recovery": {"answer": "5"},
                    "verdict": None,
                },
            ],
        }
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps(legacy), encoding="utf-8")
        loaded = Solution.load_all(self.path)
        loaded[self.problem.id].save(self.path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["model"], self.model)
        self.assertEqual(len(data["solutions"]), 2)
        for entry in data["solutions"]:
            self.assertEqual(set(entry), {"problem_id", "solution", "answer", "error", "verdict"})
            self.assertEqual(entry["error"], "TruncatedGenerationError")
        self.assertEqual(data["solutions"][0]["solution"], "Partial proof")
        self.assertEqual(data["solutions"][0]["answer"], "4")
        self.assertEqual(data["solutions"][0]["verdict"], {"is_match": True, "reasoning": "Equivalent."})
        self.assertEqual(data["solutions"][1]["solution"], "Only reasoning")
        self.assertEqual(data["solutions"][1]["answer"], "5")

    def test_verdict_uses_parent_model_without_duplicate_judge_identity(self):
        solution = self.solution(verdict=Verdict(False, "Different answers."))
        solution.save(self.path)
        entry = json.loads(self.path.read_text(encoding="utf-8"))["solutions"][0]
        self.assertEqual(entry["verdict"], {"is_match": False, "reasoning": "Different answers."})
        self.assertEqual(Solution.load(self.path, solution.problem_id), solution)
        records = gather_records([self.problem], [self.folder], self.root)
        self.assertEqual(records.iloc[0]["model"], self.model)
        self.assertNotIn("judge_model", records.columns)

    def test_legacy_cross_model_verdict_is_discarded_on_load_and_save(self):
        data = self.solution().to_dict()
        data["verdict"] = {"is_match": True, "reasoning": "Equivalent.", "judge_model": "another/judge"}
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps({"model": self.model, "solutions": [data]}), encoding="utf-8")
        solution = Solution.load(self.path, self.problem.id)
        self.assertIsNone(solution.verdict)
        self.assertEqual(solution.answer, "4")
        self.assertFalse(evaluate._needs_solving(self.path, self.problem.id, self.model))
        records = gather_records([self.problem], [self.folder], self.root)
        self.assertFalse(records.iloc[0]["judged"])
        solution.save(self.path)
        entry = json.loads(self.path.read_text(encoding="utf-8"))["solutions"][0]
        self.assertIsNone(entry["verdict"])

    def test_null_and_blank_answers_round_trip_and_remain_retryable(self):
        for answer in (None, "", "  "):
            for error in (None, "TruncatedGenerationError"):
                with self.subTest(answer=answer, error=error):
                    solution = self.solution(error=error)
                    solution.answer = answer
                    solution.save(self.path)
                    entry = json.loads(self.path.read_text(encoding="utf-8"))["solutions"][0]
                    self.assertEqual(entry["answer"], answer)
                    saved = Solution.load(self.path, solution.problem_id)
                    self.assertEqual(saved.answer, answer)
                    self.assertFalse(saved.has_answer)
                    self.assertTrue(evaluate._needs_solving(self.path, solution.problem_id, self.model))
                    records = gather_records([self.problem], [self.folder], self.root)
                    self.assertFalse(records.iloc[0]["partial_with_answer"])

    def test_legacy_recovered_answer_overrides_null_parent_answer(self):
        loaded = Solution.from_dict(
            {
                "problem_id": self.problem.id,
                "model": self.model,
                "solution": "Partial proof",
                "answer": None,
                "error": "TruncatedGenerationError",
                "recovery": {"answer": "4"},
            }
        )
        self.assertEqual(loaded.answer, "4")
        self.assertTrue(loaded.has_answer)

    def test_save_replaces_only_one_problem_and_preserves_its_siblings(self):
        failed = self.solution(error="Server error")
        failed.answer = ""
        failed.save(self.path)
        sibling = self.solution("2", verdict=Verdict(True, "Equivalent."))
        sibling.save(self.path)
        retry = self.solution()
        retry.save(self.path)
        self.assertEqual(Solution.load(self.path, retry.problem_id), retry)
        self.assertEqual(Solution.load(self.path, sibling.problem_id), sibling)
        self.assertEqual(len(Solution.load_all(self.path)), 2)

    def test_rounds_with_repeated_numbers_share_a_file_without_collision(self):
        for rnd in ("1", "2"):
            problem = replace(self.problem, id=f"2006-2007/IV/10.md#{rnd}.1", round=rnd)
            path = solution_path(self.root, self.folder, problem)
            self.assertEqual(path, self.path)
            self.solution(f"{rnd}.1").save(path)
        self.assertEqual(
            set(Solution.load_all(self.path)),
            {
                "2006-2007/IV/10.md#1.1",
                "2006-2007/IV/10.md#2.1",
            },
        )

    def test_natural_problem_order_is_independent_of_completion_order(self):
        for number in ("10", "2", "1"):
            self.solution(number).save(self.path)
        self.assertEqual(
            list(Solution.load_all(self.path)),
            [
                "2006-2007/IV/10.md#1",
                "2006-2007/IV/10.md#2",
                "2006-2007/IV/10.md#10",
            ],
        )

    def test_parallel_saves_do_not_lose_answers_or_verdicts(self):
        solutions = [self.solution(str(n)) for n in range(1, 21)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda sol: sol.save(self.path), solutions))
        self.assertEqual(len(Solution.load_all(self.path)), 20)
        for sol in solutions:
            sol.verdict = Verdict(True, "Equivalent.")
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda sol: sol.save(self.path), solutions))
        saved = Solution.load_all(self.path)
        self.assertEqual(len(saved), 20)
        self.assertTrue(all(sol.verdict.is_match for sol in saved.values()))

    def test_failed_atomic_replace_keeps_previous_file_and_cleans_temporary(self):
        self.solution().save(self.path)
        before = self.path.read_bytes()
        with patch("benchmark.models.os.replace", side_effect=OSError("disk error")):
            with self.assertRaisesRegex(OSError, "disk error"):
                self.solution("2").save(self.path)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_corrupt_file_is_not_overwritten(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("incomplete JSON", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            self.solution().save(self.path)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "incomplete JSON")

    def test_same_basename_from_another_organization_cannot_overwrite_answers(self):
        self.solution().save(self.path)
        before = self.path.read_bytes()
        other = replace(self.solution("2"), model="other/gemma-4-12b-qat")
        self.assertEqual(model_directory(other.model), self.folder)
        with self.assertRaisesRegex(ValueError, "different model"):
            other.save(self.path)
        with self.assertRaisesRegex(ValueError, "different model"):
            evaluate._needs_solving(self.path, other.problem_id, other.model)
        self.assertEqual(self.path.read_bytes(), before)

    def test_missing_file_or_missing_problem_has_no_solution(self):
        self.assertIsNone(Solution.load(self.path, self.problem.id))
        self.solution("2").save(self.path)
        self.assertIsNone(Solution.load(self.path, self.problem.id))
        self.assertTrue(evaluate._needs_solving(self.path, self.problem.id, self.model))

    def test_old_single_answer_can_be_imported_without_provider(self):
        legacy = self.solution().to_dict()
        legacy["provider"] = "local/old-run"
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps(legacy), encoding="utf-8")
        self.assertEqual(Solution.load(self.path, self.problem.id), self.solution())
        self.solution("2").save(self.path)
        self.assertNotIn('"provider"', self.path.read_text(encoding="utf-8"))
        self.assertEqual(len(Solution.load_all(self.path)), 2)

    def test_full_run_groups_answers_judges_them_and_resumes(self):
        problems = [replace(self.problem, id=f"2006-2007/IV/10.md#{n}", number=str(n)) for n in range(1, 4)]
        args = ["--local", self.model, "--workers", "3"]
        with patch("evaluate.SOLUTIONS_DIR", self.root), patch.object(evaluate.LocalAgent, "validate_model"), patch("evaluate.load_problems", return_value=problems), patch.object(evaluate.LocalAgent, "_solve", return_value=evaluate.MathSolution(solution="Computed.", final_answer="4")) as solve, patch.object(evaluate.LocalAgent, "_judge", return_value=evaluate.JudgeVerdict(is_match=True, reasoning="Equivalent.")) as judge:
            evaluate.main(args)
            self.assertEqual(list(self.root.rglob("*.json")), [self.path])
            self.assertEqual(solve.call_count, 3)
            self.assertEqual(judge.call_count, 3)
            self.assertTrue(all(sol.verdict.is_match for sol in Solution.load_all(self.path).values()))
            records = gather_records(problems, [self.folder], self.root)
            self.assertEqual(len(records), 3)
            self.assertEqual(int(records["is_match"].sum()), 3)
            report = (self.root / self.folder / "eval.md").read_text(encoding="utf-8")
            self.assertIn("Total problems: 3.", report)
            self.assertIn("100.0%", report)
            evaluate.main(args)
            self.assertEqual(solve.call_count, 3)
            self.assertEqual(judge.call_count, 3)

    def test_judging_and_reporting_skip_unsolved_siblings(self):
        self.solution("2").save(self.path)
        agent = evaluate.LocalAgent(self.model)
        with patch.object(agent, "_judge") as judge:
            evaluate.judge_stage([self.problem], {agent.name: agent}, self.root, 1)
            judge.assert_not_called()
        self.assertTrue(gather_records([self.problem], [self.folder], self.root).empty)

    def test_cloud_answers_also_use_model_directories(self):
        agent = evaluate.OpenAIAgent("gpt-6.1-terra")
        with patch.object(agent, "_solve", return_value=evaluate.MathSolution(solution="Computed.", final_answer="4")):
            evaluate.solve_stage([self.problem], {agent.name: agent}, self.root, 1)
        path = self.root / "gpt/6.1-terra/2006-2007/IV/10.json"
        self.assertEqual(Solution.load(path, self.problem.id).model, agent.model)
        self.assertFalse((self.root / "openai").exists())

    def test_invalid_group_or_duplicate_ids_cannot_be_overwritten(self):
        self.path.parent.mkdir(parents=True)
        entry = self.solution().to_dict()
        for payload in (None, [], {}, {"model": self.model, "solutions": [entry, entry]}):
            with self.subTest(payload=payload):
                original = json.dumps(payload)
                self.path.write_text(original, encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.solution("2").save(self.path)
                self.assertEqual(self.path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
