import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import test_evaluate_streaming as streaming

import evaluate
from benchmark.models import Solution, solution_path


class RetryClassificationTests(unittest.TestCase):
    def test_http_statuses_and_billing(self):
        for status in (400, 401, 403, 404, 408, 409, 413, 422, 429, 500, 503, 529):
            error = RuntimeError("API failure")
            error.status_code = status
            self.assertEqual(evaluate._retryable_error(error), status in (408, 409, 429) or status >= 500)
        error.body = {"error": {"code": "insufficient_quota"}}
        error.status_code = 429
        self.assertFalse(evaluate._retryable_error(error))

    def test_network_and_stream_errors(self):
        import anthropic
        import httpx
        import openai

        for error in (
            ConnectionError("offline"),
            TimeoutError("slow"),
            httpx.ReadError("connection lost"),
            openai.APIConnectionError(request=Mock()),
            anthropic.APITimeoutError(request=Mock()),
            evaluate.TruncatedGenerationError("partial", stop_reason=None),
            anthropic.APIError("overloaded", request=Mock(), body={"type": "overloaded_error"}),
            openai.APIError("server error", request=Mock(), body={"error": {"type": "server_error"}}),
        ):
            with self.subTest(error=error):
                self.assertTrue(evaluate._retryable_error(error))
        for reason in ("max_tokens", "max_output_tokens", "length", "model_context_window_exceeded", "repetition"):
            self.assertFalse(evaluate._retryable_error(evaluate.TruncatedGenerationError("", stop_reason=reason)))
        self.assertFalse(evaluate._retryable_error(ValueError("invalid output")))


class SolverQueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.problem = streaming.sample_problem()
        self.agent = evaluate.OpenAIAgent("test-model")
        self.path = solution_path(self.root, self.agent.storage_name, self.problem)
        progress = patch("evaluate.tqdm")
        self.progress = progress.start().return_value.__enter__.return_value
        self.addCleanup(progress.stop)

    def run_stage(self, problems=None, workers=1):
        evaluate.solve_stage(problems or [self.problem], {self.agent.name: self.agent}, self.root, workers)

    def test_temporary_failures_rejoin_tail_without_recovery_or_progress(self):
        other = replace(self.problem, id=self.problem.id + ".2")
        calls = []

        def solve(p):
            calls.append(p.id)
            if len(calls) == 1:
                raise ConnectionError("temporary service failure")
            return evaluate.MathSolution(solution="Proof", final_answer="4")

        with patch.object(self.agent, "_solve", side_effect=solve), patch.object(self.agent, "_recover_answer") as recovery:
            with self.assertLogs("evaluate", level="WARNING") as logs:
                self.run_stage([self.problem, other])
            recovery.assert_not_called()
        self.assertEqual(calls, [self.problem.id, other.id, self.problem.id])
        self.assertIn("requeued", "\n".join(logs.output))
        self.assertEqual(self.progress.update.call_count, 2)
        self.assertEqual(Solution.load(self.path, self.problem.id).answer, "4")

    def test_retries_have_no_attempt_limit_in_serial_or_parallel(self):
        for workers in (1, 2):
            with self.subTest(workers=workers):
                self.path.unlink(missing_ok=True)
                outcomes = [ConnectionError("busy") for _ in range(8)] + [evaluate.MathSolution(solution="Proof", final_answer="4")]
                with patch.object(self.agent, "_solve", side_effect=outcomes) as solve:
                    self.run_stage(workers=workers)
                    self.assertEqual(solve.call_count, 9)
                self.assertFalse(evaluate._needs_solving(self.path, self.problem.id, self.agent.model))

    def test_temporary_recovery_retries_only_answer_request(self):
        for workers in (1, 2):
            with self.subTest(workers=workers):
                self.path.unlink(missing_ok=True)
                error = evaluate.TruncatedGenerationError('{"solution":"Original work', stop_reason="max_tokens")
                with patch.object(self.agent, "_solve", side_effect=error) as solve, patch.object(self.agent, "_recover_answer", side_effect=[ConnectionError("busy"), TimeoutError("slow"), "4"]) as recovery:
                    self.run_stage(workers=workers)
                    solve.assert_called_once()
                    self.assertEqual(recovery.call_count, 3)
                saved = Solution.load(self.path, self.problem.id)
                self.assertEqual(saved.solution, "Original work")
                self.assertEqual(saved.answer, "4")
                self.assertEqual(saved.error, "TruncatedGenerationError")
                entry = json.loads(self.path.read_text())["solutions"][0]
                self.assertEqual(set(entry), {"problem_id", "solution", "answer", "error", "verdict"})

    def test_permanent_recovery_failure_is_cached_even_with_empty_answer(self):
        for original in (RuntimeError("refusal"), evaluate.TruncatedGenerationError('{"solution":"Partial')):
            with self.subTest(original=original):
                self.path.unlink(missing_ok=True)
                with patch.object(self.agent, "_solve", side_effect=original) as solve, patch.object(self.agent, "_recover_answer", side_effect=RuntimeError("refused again")) as recovery:
                    self.run_stage()
                    self.run_stage()
                    solve.assert_called_once()
                    recovery.assert_called_once()
                saved = Solution.load(self.path, self.problem.id)
                self.assertTrue(saved.error.startswith("PermanentError:"))
                self.assertFalse(saved.has_answer)
                self.assertFalse(evaluate._needs_solving(self.path, self.problem.id, self.agent.model))

    def test_checkpoint_resumes_answer_only_even_without_partial_work(self):
        with patch.object(self.agent, "_solve", side_effect=RuntimeError("no output")) as solve, patch.object(self.agent, "_recover_answer", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_stage()
            solve.assert_called_once()
        self.assertTrue(Solution.load(self.path, self.problem.id).error.startswith("AnswerRecoveryPending:"))
        with patch.object(self.agent, "_solve") as solve, patch.object(self.agent, "_recover_answer", return_value="4") as recovery:
            self.run_stage()
            solve.assert_not_called()
            recovery.assert_called_once()
        self.assertIsNone(Solution.load(self.path, self.problem.id).error)

    def test_interrupted_solve_stream_retries_solve_not_recovery(self):
        with patch.object(
            self.agent,
            "_solve",
            side_effect=[
                evaluate.TruncatedGenerationError('{"solution":"Partial', stop_reason=None),
                evaluate.MathSolution(solution="Complete", final_answer="4"),
            ],
        ) as solve, patch.object(self.agent, "_recover_answer") as recovery:
            self.run_stage()
            self.assertEqual(solve.call_count, 2)
            recovery.assert_not_called()

    def test_temporary_solve_checkpoint_resumes_full_solve_after_interrupt(self):
        with patch.object(
            self.agent,
            "_solve",
            side_effect=[
                evaluate.TruncatedGenerationError('{"solution":"Partial', stop_reason=None),
                KeyboardInterrupt,
            ],
        ), patch.object(self.agent, "_recover_answer") as recovery:
            with self.assertRaises(KeyboardInterrupt):
                self.run_stage()
            recovery.assert_not_called()
        saved = Solution.load(self.path, self.problem.id)
        self.assertEqual(saved.solution, "Partial")
        self.assertTrue(saved.error.startswith("TemporaryError:"))
        with patch.object(self.agent, "_solve", return_value=evaluate.MathSolution(solution="Complete", final_answer="4")) as solve, patch.object(self.agent, "_recover_answer") as recovery:
            self.run_stage()
            solve.assert_called_once()
            recovery.assert_not_called()

    def test_removing_permanently_failed_entry_allows_a_fresh_solve(self):
        Solution(self.problem.id, self.agent.model, "", "", error="PermanentError: failed").save(self.path)
        self.assertFalse(evaluate._needs_solving(self.path, self.problem.id, self.agent.model))
        self.path.unlink()
        with patch.object(self.agent, "_solve", return_value=evaluate.MathSolution(solution="Proof", final_answer="4")) as solve:
            self.run_stage()
            solve.assert_called_once()

    def test_empty_and_truncated_raw_recovery_are_terminal(self):
        for outcome in ("", evaluate.TruncatedGenerationError("4", parse_json=False)):
            with self.subTest(outcome=outcome):
                partial = Solution(self.problem.id, self.agent.model, "Proof", "")
                with patch.object(self.agent, "_recover_answer", side_effect=[outcome]):
                    self.agent.recover_answer(self.problem, partial)
                self.assertFalse(partial.has_answer)
                self.assertTrue(partial.error.startswith("PermanentError:"))

    def test_cloud_answer_recovery_uses_shared_raw_prompt(self):
        for agent in (evaluate.OpenAIAgent(), evaluate.GeminiAgent()):
            with self.subTest(provider=agent.name), patch.object(agent, "client", return_value=Mock()) as client:
                partial = Solution(self.problem.id, agent.model, "Work", "", error="RuntimeError: missing output")
                if agent.name == "openai":
                    request = client.return_value.responses.create
                    request.return_value = NS(status="completed", output=[], output_text="4")
                else:
                    request = client.return_value.models.generate_content
                    request.return_value = NS(candidates=[NS(finish_reason="STOP")], text="4")
                agent.recover_answer(self.problem, partial)
                request.assert_called_once()
                body = request.call_args.kwargs
                if agent.name == "openai":
                    self.assertEqual(body["instructions"], evaluate.RECOVERY_SYSTEM)
                    self.assertEqual(body["input"], evaluate._recovery_user(self.problem, partial))
                    self.assertNotIn("text_format", body)
                    self.assertNotIn("text", body)
                else:
                    self.assertEqual(body["config"]["system_instruction"], evaluate.RECOVERY_SYSTEM)
                    self.assertEqual(body["contents"], evaluate._recovery_user(self.problem, partial))
                    self.assertNotIn("response_json_schema", body["config"])
                self.assertEqual(partial.answer, "4")
                self.assertIsNone(partial.error)


if __name__ == "__main__":
    unittest.main()
