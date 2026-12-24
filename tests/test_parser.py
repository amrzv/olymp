import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate
from benchmark.models import Solution, solution_path
from benchmark.parser import load_problems
from benchmark.report import gather_records

CAMP = "\u0412\u0456\u0434\u0431\u0456\u0440\u043a\u043e\u0432\u043e-" "\u0442\u0440\u0435\u043d\u0443\u0432\u0430\u043b\u044c\u043d\u0456 " "\u0437\u0431\u043e\u0440\u0438"
ANSWER = "\u0412\u0456\u0434\u043f\u043e\u0432\u0456\u0434\u044c"


def problem(number="1", answer="4"):
    return f"## {number}\nCompute $2+2$.\n" f"<details><summary>{ANSWER}</summary>\n\n{answer}\n" "<details><summary>Solution</summary>\n\nOfficial proof.\n" "</details></details>\n\n"


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("evaluate.refresh_model_date", return_value=None))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_source(self, relpath, text):
        path = self.root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_stage_iv_camp_readme_is_grade_eleven(self):
        relpath = f"2006-2007/IV/{CAMP}/README.md"
        self.write_source(relpath, "# Round one\n" + problem("4"))
        loaded = load_problems(self.root)
        self.assertEqual(len(loaded), 1)
        p = loaded[0]
        self.assertEqual(p.id, relpath + "#4")
        self.assertEqual(p.relpath, relpath)
        self.assertEqual(p.grade, "11")
        self.assertEqual(p.stage, "IV")
        self.assertEqual(p.year, "2006-2007")
        self.assertEqual(p.location, CAMP)
        self.assertEqual(p.statement, "Compute $2+2$.")
        self.assertEqual(p.answer, "4")
        self.assertEqual(p.reference_solution, "Official proof.")

    def test_camp_name_spacing_case_suffix_and_nested_paths(self):
        relpaths = [
            f"2006-2007/IV/{CAMP}/readme.md",
            f"2007-2008/IV/{CAMP.upper()}/ReadMe.md",
            f"2008-2009/IV/{CAMP.replace('-', ' ')}/README.md",
            f"2009-2010/IV/{CAMP} 2010/Round one/README.md",
        ]
        for relpath in relpaths:
            self.write_source(relpath, problem())
        loaded = load_problems(self.root)
        self.assertEqual({p.relpath for p in loaded}, set(relpaths))
        self.assertTrue(all(p.grade == "11" and p.stage == "IV" for p in loaded))

    def test_other_readmes_and_invalid_years_or_stages_stay_excluded(self):
        for relpath in (
            "README.md",
            "2006-2007/README.md",
            "2006-2007/IV/README.md",
            "2006-2007/IV/Some city/README.md",
            f"other/IV/{CAMP}/README.md",
            f"2006-2007/V/{CAMP}/README.md",
            f"2006-2007/I/{CAMP}/README.md",
            f"2006-2007/II/{CAMP}/README.md",
            f"2006-2007/III/{CAMP}/README.md",
        ):
            self.write_source(relpath, problem())
        self.assertEqual(load_problems(self.root), [])

    def test_explicit_grade_filenames_keep_their_grade_and_ids(self):
        relpaths = [
            "2006-2007/IV/8.md",
            f"2006-2007/IV/{CAMP}/9.md",
            f"2008-2009/III/City/{CAMP}/10.md",
        ]
        for relpath in relpaths:
            self.write_source(relpath, "# Round one\n" + problem("2"))
        loaded = load_problems(self.root)
        self.assertEqual({p.id for p in loaded}, {path + "#2" for path in relpaths})
        for p in loaded:
            self.assertEqual(p.grade, Path(p.relpath).stem)

    def test_repeated_numbers_in_different_rounds_have_distinct_ids(self):
        relpath = f"2009-2010/IV/{CAMP}/README.md"
        self.write_source(relpath, "# 1 tour\n" + problem() + "# 2 tour\n" + problem(answer="5"))
        loaded = load_problems(self.root)
        self.assertEqual([p.id for p in loaded], [relpath + "#1.1", relpath + "#2.1"])
        self.assertEqual([p.round for p in loaded], ["1", "2"])
        self.assertEqual([p.answer for p in loaded], ["4", "5"])

    def test_proof_only_problems_remain_excluded_and_math_headings_are_not_problems(self):
        relpath = f"2006-2007/IV/{CAMP}/README.md"
        self.write_source(relpath, ("# 1 tour\n## 1\nProve a statement.\n" "<details><summary>Solution</summary>\n\nA proof.\n</details>\n\n" "## 2\nCompute an expression.\n```math\n# 42\n```\n" f"<details><summary>{ANSWER}</summary>\n\n4\n</details>\n"))
        loaded = load_problems(self.root)
        self.assertEqual([p.id for p in loaded], [relpath + "#2"])
        self.assertIn("# 42", loaded[0].statement)

    def test_camp_readme_is_discovered_solved_grouped_judged_and_resumed(self):
        relpath = f"2006-2007/IV/{CAMP}/README.md"
        self.write_source(relpath, "# Round one\n" + problem() + problem("2"))
        solutions = self.root / "solutions"
        args = ["--local", "test-model"]
        with patch("evaluate.ROOT", self.root), patch.object(evaluate.LocalAgent, "validate_model"), patch.object(evaluate.LocalAgent, "_solve", return_value=evaluate.MathSolution(solution="Computed.", final_answer="4")) as solve, patch.object(evaluate.LocalAgent, "_judge", return_value=evaluate.JudgeVerdict(is_match=True, reasoning="Equivalent.")) as judge:
            evaluate.main(args)
            self.assertEqual(solve.call_count, 2)
            self.assertEqual(judge.call_count, 2)
            loaded = load_problems(self.root)
            path = solution_path(solutions, "test-model", loaded[0])
            self.assertEqual(path, solutions / "test-model" / Path(relpath).with_suffix(".json"))
            self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))["solutions"]), 2)
            self.assertTrue(all(sol.verdict.is_match for sol in Solution.load_all(path).values()))
            records = gather_records(loaded, ["test-model"], solutions)
            self.assertEqual(list(records["grade"]), ["11", "11"])
            evaluate.main(args)
            self.assertEqual(solve.call_count, 2)
            self.assertEqual(judge.call_count, 2)


if __name__ == "__main__":
    unittest.main()
