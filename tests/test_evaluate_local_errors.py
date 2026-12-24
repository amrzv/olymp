import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import test_evaluate_streaming as streaming

import evaluate
from benchmark.models import Solution, solution_path


class LocalErrorPolicyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.problem = streaming.sample_problem()
        self.problem.answer = "OFFICIAL_ANSWER"
        self.harness = streaming.LocalStreamingTests()
        self.addCleanup(self.harness.doCleanups)
        self.enterContext(patch("evaluate.tqdm"))

    def agent(self, *streams):
        return self.harness.make_agent(*streams)

    def run_stage(self, agent, workers=1):
        evaluate.solve_stage([self.problem], {agent.name: agent}, self.root, workers)
        return Solution.load(solution_path(self.root, agent.storage_name, self.problem), self.problem.id)

    def test_all_local_exceptions_are_permanent_for_solving_and_recovery(self):
        agent = evaluate.LocalAgent("test")
        for error in (ConnectionError("offline"), TimeoutError("slow"), RuntimeError("bad output")):
            with self.subTest(error=error), patch.object(agent, "_solve", side_effect=error), patch.object(agent, "_recover_answer", side_effect=error):
                partial = agent.solve(self.problem)
                self.assertFalse(partial.retryable)
                agent.recover_answer(self.problem, partial)
                self.assertFalse(partial.retryable)
                self.assertTrue(partial.error.startswith("PermanentError:"))
        for status in (408, 429, 500, 503):
            error = RuntimeError("server error")
            error.status_code = status
            self.assertTrue(evaluate.OpenAIAgent()._is_retryable_error(error))
            self.assertFalse(agent._is_retryable_error(error))

    def test_interrupted_stream_recovers_answer_once_with_partial_work(self):
        for ending in (streaming.event(finish_reason="length"), b"data: [DONE]\n\n", httpx.ReadError("disconnected")):
            with self.subTest(ending=ending):
                content = '{"solution":"Useful proof","final_answer":"4'
                agent = self.agent(
                    streaming.TrackingStream([streaming.event({"content": content}), ending]),
                    streaming.TrackingStream(streaming.complete_frames("5")),
                )
                path = solution_path(self.root, agent.storage_name, self.problem)
                path.unlink(missing_ok=True)
                saved = self.run_stage(agent)
                self.assertEqual(saved.answer, "5")
                self.assertEqual(saved.solution, "Useful proof")
                self.assertEqual(len(self.harness.requests), 2)
                body = json.loads(self.harness.requests[-1].content)
                self.assertEqual(set(body), {"model", "messages", "stream"})
                self.assertEqual(body["messages"][0]["content"], evaluate.RECOVERY_SYSTEM)
                self.assertIn("Useful proof", body["messages"][1]["content"])
                self.assertNotIn("OFFICIAL_ANSWER", json.dumps(body))
                self.run_stage(agent)
                self.assertEqual(len(self.harness.requests), 2)

    def test_complete_streamed_answer_is_retained_after_every_stop(self):
        for ending in (
            streaming.event(finish_reason="length"),
            streaming.event(finish_reason="content_filter"),
            httpx.ReadError("disconnected"),
            streaming.event({"content": r"\blob " * 200}),
        ):
            with self.subTest(ending=ending):
                stream = streaming.TrackingStream(
                    [
                        streaming.event({"content": '{"final_answer":"4","solution":"Useful proof. '}),
                        ending,
                    ]
                )
                agent = self.agent(stream)
                path = solution_path(self.root, agent.storage_name, self.problem)
                path.unlink(missing_ok=True)
                saved = self.run_stage(agent)
                self.assertEqual(saved.answer, "4")
                self.assertIn("Useful proof", saved.solution)
                self.assertTrue(stream.closed)
                self.assertEqual(len(self.harness.requests), 1)
                self.run_stage(agent)
                self.assertEqual(len(self.harness.requests), 1)

    def test_unexpected_finish_keeps_partial_work_for_recovery(self):
        agent = self.agent(
            streaming.TrackingStream(
                [
                    streaming.event({"content": '{"solution":"Useful proof'}),
                    streaming.event(finish_reason="tool_calls"),
                ]
            ),
            streaming.TrackingStream(streaming.complete_frames("4")),
        )
        saved = self.run_stage(agent)
        self.assertEqual(saved.solution, "Useful proof")
        self.assertEqual(saved.answer, "4")
        self.assertIn("Useful proof", json.loads(self.harness.requests[-1].content)["messages"][1]["content"])

    def test_raw_partial_output_is_passed_when_solution_field_is_missing(self):
        content = '{"final_answer":"x = '
        agent = self.agent(
            streaming.TrackingStream([streaming.event({"content": content}), streaming.event(finish_reason="length")]),
            streaming.TrackingStream(streaming.complete_frames("x = 4")),
        )
        saved = self.run_stage(agent)
        self.assertEqual(saved.solution, content.strip())
        self.assertIn(content.strip(), json.loads(self.harness.requests[-1].content)["messages"][1]["content"])

    def test_empty_stream_error_still_gets_one_answer_only_request(self):
        agent = self.agent(
            streaming.TrackingStream([httpx.ReadError("offline")]),
            streaming.TrackingStream(streaming.complete_frames("4")),
        )
        self.assertEqual(self.run_stage(agent).answer, "4")
        self.assertEqual(len(self.harness.requests), 2)

    def test_failed_local_recovery_is_cached_even_for_connection_errors(self):
        for workers in (1, 2):
            for failure in (
                streaming.event(finish_reason="length"),
                httpx.ReadError("disconnected"),
                streaming.event({"content": r"\blob " * 200}),
            ):
                with self.subTest(workers=workers, failure=failure):
                    agent = self.agent(
                        streaming.TrackingStream(
                            [
                                streaming.event({"content": '{"solution":"Useful proof'}),
                                streaming.event(finish_reason="length"),
                            ]
                        ),
                        streaming.TrackingStream([failure]),
                    )
                    path = solution_path(self.root, agent.storage_name, self.problem)
                    path.unlink(missing_ok=True)
                    saved = self.run_stage(agent, workers)
                    self.assertEqual(saved.solution, "Useful proof")
                    self.assertFalse(saved.has_answer)
                    self.assertTrue(saved.error.startswith("PermanentError:"))
                    self.run_stage(agent, workers)
                    self.assertEqual(len(self.harness.requests), 2)

    def test_old_local_temporary_entries_resume_without_full_solving(self):
        for answer, work in (("", "Useful proof"), ("", ""), ("4", "Useful proof")):
            with self.subTest(answer=answer, work=work):
                agent = evaluate.LocalAgent("test")
                path = solution_path(self.root, agent.storage_name, self.problem)
                Solution(self.problem.id, agent.model, work, answer, error="TemporaryError: TruncatedGenerationError").save(path)
                with patch.object(agent, "_solve") as solve, patch.object(agent, "_recover_answer", return_value="4") as recovery:
                    saved = self.run_stage(agent)
                    solve.assert_not_called()
                    self.assertEqual(recovery.call_count, 0 if answer else 1)
                self.assertEqual(saved.answer, "4")
                self.assertEqual(saved.solution, work)
                self.assertFalse(evaluate._needs_solving(path, self.problem.id, agent.model))

    def test_grammar_failure_uses_raw_answer_not_another_structured_solve(self):
        agent = self.agent(
            streaming.TrackingStream([streaming.error_event()]),
            streaming.TrackingStream(streaming.complete_frames("4")),
        )
        self.assertEqual(self.run_stage(agent).answer, "4")
        self.assertFalse(agent._use_json_schema)
        first, retry = [json.loads(r.content) for r in self.harness.requests]
        self.assertIn("response_format", first)
        self.assertNotIn("response_format", retry)
        self.assertEqual(retry["messages"][0]["content"], evaluate.RECOVERY_SYSTEM)


if __name__ == "__main__":
    unittest.main()
