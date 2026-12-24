import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_evaluate_streaming import sample_problem

import evaluate
from benchmark.models import Solution, Verdict, solution_path
from benchmark.report import gather_records


class SelfJudgingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("evaluate.refresh_model_date", return_value=None))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.problem = sample_problem()
        self.enterContext(patch("evaluate.tqdm"))

    def test_multiple_providers_each_judge_only_their_own_answers(self):
        for workers in (1, 3):
            with self.subTest(workers=workers):
                root = self.root / str(workers)
                agents = [evaluate.OpenAIAgent("solver-a"), evaluate.AnthropicAgent("solver-b"), evaluate.LocalAgent("solver-c")]
                requests = []
                for index, agent in enumerate(agents):
                    Solution(self.problem.id, agent.model, f"Work {index}", f"Answer {index}").save(
                        solution_path(root, agent.storage_name, self.problem),
                    )
                    requests.append(
                        self.enterContext(
                            patch.object(
                                agent,
                                "_judge",
                                return_value=evaluate.JudgeVerdict(is_match=index == 1, reasoning=f"Judge {index}"),
                            )
                        )
                    )
                active = {agent.name: agent for agent in agents}
                evaluate.judge_stage([self.problem], active, root, workers)
                for index, (agent, request) in enumerate(zip(agents, requests)):
                    request.assert_called_once_with(self.problem.answer, f"Answer {index}")
                    path = solution_path(root, agent.storage_name, self.problem)
                    saved = Solution.load(path, self.problem.id)
                    self.assertEqual(saved.verdict, Verdict(index == 1, f"Judge {index}"))
                    self.assertEqual(saved.solution, f"Work {index}")
                    self.assertEqual(saved.answer, f"Answer {index}")
                    self.assertEqual(set(json.loads(path.read_text())["solutions"][0]["verdict"]), {"is_match", "reasoning"})
                evaluate.judge_stage([self.problem], active, root, workers)
                self.assertTrue(all(request.call_count == 1 for request in requests))

    def test_legacy_cross_model_verdict_is_rejudged_without_solving(self):
        agent = evaluate.AnthropicAgent("claude-sonnet-5-5")
        path = solution_path(self.root, agent.storage_name, self.problem)
        Solution(self.problem.id, agent.model, "Original proof", "4").save(path)
        data = json.loads(path.read_text())
        data["solutions"][0]["verdict"] = {"is_match": False, "reasoning": "Old verdict", "judge_model": "gpt-6-luna"}
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIsNone(Solution.load(path, self.problem.id).verdict)
        self.assertFalse(evaluate._needs_solving(path, self.problem.id, agent.model))
        self.assertFalse(gather_records([self.problem], [agent.storage_name], self.root).iloc[0]["judged"])
        with patch.object(agent, "_solve") as solve, patch.object(agent, "_judge", return_value=evaluate.JudgeVerdict(is_match=True, reasoning="Same answer")) as judge:
            evaluate.solve_stage([self.problem], {agent.name: agent}, self.root, 1)
            evaluate.judge_stage([self.problem], {agent.name: agent}, self.root, 1)
            solve.assert_not_called()
            judge.assert_called_once_with(self.problem.answer, "4")
        saved = Solution.load(path, self.problem.id)
        self.assertTrue(saved.verdict.is_match)
        self.assertEqual(saved.solution, "Original proof")
        self.assertEqual(saved.answer, "4")
        self.assertNotIn("judge_model", json.loads(path.read_text())["solutions"][0]["verdict"])

    def test_same_model_legacy_and_compact_verdicts_stay_cached(self):
        agent = evaluate.OpenAIAgent("solver")
        path = solution_path(self.root, agent.storage_name, self.problem)
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                Solution(self.problem.id, agent.model, "Proof", "4", verdict=Verdict(True, "Same")).save(path)
                data = json.loads(path.read_text())
                if legacy:
                    data["solutions"][0]["verdict"]["judge_model"] = agent.model
                path.write_text(json.dumps(data), encoding="utf-8")
                with patch.object(agent, "_judge") as judge:
                    evaluate.judge_stage([self.problem], {agent.name: agent}, self.root, 1)
                    judge.assert_not_called()
                self.assertTrue(Solution.load(path, self.problem.id).verdict.is_match)

    def test_mismatched_saved_solver_cannot_be_judged_by_another_model(self):
        agent = evaluate.LocalAgent("wrong-model")
        path = solution_path(self.root, agent.storage_name, self.problem)
        for answer in ("4", ""):
            with self.subTest(answer=answer):
                Solution(self.problem.id, "actual-solver", "Proof", answer).save(path)
                with patch.object(agent, "_judge") as judge, patch.object(agent, "_judge_raw") as fallback:
                    with self.assertLogs("evaluate", level="ERROR"):
                        evaluate.judge_stage([self.problem], {agent.name: agent}, self.root, 1)
                    judge.assert_not_called()
                    fallback.assert_not_called()
                self.assertIsNone(Solution.load(path, self.problem.id).verdict)

    def test_failed_self_judgment_stays_unjudged_without_using_another_provider(self):
        agents = {"openai": evaluate.OpenAIAgent("a"), "anthropic": evaluate.AnthropicAgent("b")}
        for agent in agents.values():
            Solution(self.problem.id, agent.model, "Proof", "4").save(solution_path(self.root, agent.storage_name, self.problem))
        with patch.object(agents["openai"], "_judge", side_effect=RuntimeError("Unavailable")), patch.object(agents["openai"], "_judge_raw", side_effect=RuntimeError("Unavailable")), patch.object(agents["anthropic"], "_judge", return_value=evaluate.JudgeVerdict(is_match=True, reasoning="Same")) as other:
            evaluate.judge_stage([self.problem], agents, self.root, 2)
            other.assert_called_once_with(self.problem.answer, "4")
        self.assertIsNone(Solution.load(solution_path(self.root, "a", self.problem), self.problem.id).verdict)
        self.assertTrue(Solution.load(solution_path(self.root, "b", self.problem), self.problem.id).verdict.is_match)

    def test_cli_passes_the_same_agents_to_solving_and_judging(self):
        agents = {"openai": evaluate.OpenAIAgent("a"), "anthropic": evaluate.AnthropicAgent("b")}
        with patch("evaluate.build_agents", return_value=agents) as build, patch("evaluate.load_problems", return_value=[self.problem]), patch.object(evaluate.OpenAIAgent, "client"), patch.object(evaluate.AnthropicAgent, "client"), patch("evaluate.solve_stage") as solve, patch("evaluate.judge_stage") as judge, patch("evaluate.build_aggregate_report", return_value=SimpleNamespace(empty=True)):
            evaluate.main(["--providers", "openai", "anthropic"])
        build.assert_called_once_with(["openai", "anthropic"])
        self.assertEqual(solve.call_args.args[2], evaluate.ROOT / "solutions")
        self.assertIs(solve.call_args.args[1], agents)
        self.assertIs(judge.call_args.args[1], agents)
        self.assertEqual(solve.call_args.args, judge.call_args.args)


if __name__ == "__main__":
    unittest.main()
