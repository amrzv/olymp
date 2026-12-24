import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import test_evaluate_anthropic as anthropic_tests
import test_evaluate_streaming as streaming

import evaluate
from benchmark.models import Solution, solution_path


class JudgeRecoveryTests(unittest.TestCase):
    def local(self, *replies):
        self.harness = streaming.LocalStreamingTests()
        self.addCleanup(self.harness.doCleanups)
        return self.harness.make_agent(*[streaming.TrackingStream(streaming.complete_frames(reply)) if isinstance(reply, str) else reply for reply in replies])

    def test_malformed_judgment_gets_one_raw_retry(self):
        for malformed in (
            "is_match: false\nreasoning: Different values.",
            '```json\n{"is_match":false,"reasoning":"Different"}\n```',
            '{"is_match":"false","reasoning":"Different"}',
            "",
        ):
            for answer in ("false", " TRUE\n"):
                with self.subTest(malformed=malformed, answer=answer):
                    agent = self.local(malformed, answer)
                    verdict = agent.judge("4", "5")
                    self.assertEqual(verdict.is_match, answer.strip().lower() == "true")
                    self.assertEqual(verdict.reasoning, "")
                    self.assertEqual(len(self.harness.requests), 2)
                    first, retry = [json.loads(r.content) for r in self.harness.requests]
                    self.assertEqual(set(retry), {"model", "messages", "stream"})
                    self.assertEqual(retry["messages"][0]["content"], evaluate.JUDGE_RECOVERY_SYSTEM)
                    self.assertEqual(first["messages"][1], retry["messages"][1])

    def test_failed_boolean_reply_does_not_guess_or_loop(self):
        for answer in ("", "yes", "false because they differ", "```false```", '{"is_match":false}'):
            with self.subTest(answer=answer):
                agent = self.local("bad JSON", answer)
                with self.assertRaisesRegex(ValueError, "exactly true or false"):
                    agent.judge("4", "5")
                self.assertEqual(len(self.harness.requests), 2)

    def test_truncated_boolean_reply_is_not_accepted(self):
        partial = streaming.TrackingStream(
            [
                streaming.event({"content": "true"}),
                streaming.event(finish_reason="length"),
            ]
        )
        agent = self.local("bad JSON", partial)
        with self.assertRaises(evaluate.TruncatedGenerationError):
            agent.judge("4", "4")
        self.assertTrue(partial.closed)
        self.assertEqual(len(self.harness.requests), 2)

    def test_failed_fallback_waits_for_manual_rerun_and_success_is_cached(self):
        agent = self.local("bad JSON", "perhaps", "bad JSON", "false")
        problem = streaming.sample_problem()
        with tempfile.TemporaryDirectory() as directory, patch("evaluate.tqdm"):
            root = Path(directory)
            path = solution_path(root, agent.storage_name, problem)
            Solution(problem.id, agent.model, "Original solution", "5").save(path)
            with self.assertLogs("evaluate", level="ERROR"):
                evaluate.judge_stage([problem], {agent.name: agent}, root, 1)
            self.assertIsNone(Solution.load(path, problem.id).verdict)
            self.assertEqual(len(self.harness.requests), 2)
            evaluate.judge_stage([problem], {agent.name: agent}, root, 1)
            saved = Solution.load(path, problem.id)
            self.assertFalse(saved.verdict.is_match)
            self.assertEqual(saved.verdict.reasoning, "")
            self.assertEqual(saved.solution, "Original solution")
            self.assertEqual(saved.answer, "5")
            evaluate.judge_stage([problem], {agent.name: agent}, root, 1)
            self.assertEqual(len(self.harness.requests), 4)

    def test_all_providers_retry_any_judge_exception_once(self):
        for agent in (evaluate.OpenAIAgent(), evaluate.AnthropicAgent(), evaluate.GeminiAgent(), evaluate.LocalAgent("test")):
            for error in (ValueError("invalid JSON"), ConnectionError("offline"), RuntimeError("refusal")):
                with self.subTest(provider=agent.name, error=error), patch.object(agent, "_judge", side_effect=error) as request, patch.object(agent, "_judge_raw", return_value="false") as recovery:
                    self.assertFalse(agent.judge("4", "5").is_match)
                    request.assert_called_once()
                    recovery.assert_called_once_with("4", "5")

    def test_anthropic_raw_retry_uses_same_criteria_without_schema(self):
        harness = anthropic_tests.AnthropicTests()
        self.addCleanup(harness.doCleanups)
        agent = harness.agent(anthropic_tests.frames("bad JSON"), anthropic_tests.frames("false"))
        self.assertFalse(agent.judge("4", "5").is_match)
        self.assertEqual(len(harness.requests), 2)
        body = json.loads(harness.requests[-1].content)
        self.assertNotIn("format", body["output_config"])
        self.assertEqual(body["system"], evaluate.JUDGE_RECOVERY_SYSTEM)
        self.assertEqual(body["messages"][0]["content"], evaluate._judge_user("4", "5"))

    def test_cloud_raw_retries_use_shared_prompt_without_schema(self):
        for agent in (evaluate.OpenAIAgent(), evaluate.GeminiAgent()):
            with self.subTest(provider=agent.name), patch.object(agent, "_judge", side_effect=ValueError("bad JSON")), patch.object(agent, "client", return_value=Mock()) as client:
                if agent.name == "openai":
                    call = client.return_value.responses.create
                    call.return_value = NS(status="completed", output=[], output_text="false")
                else:
                    call = client.return_value.models.generate_content
                    call.return_value = NS(candidates=[NS(finish_reason="STOP")], text="false")
                self.assertFalse(agent.judge("4", "5").is_match)
                call.assert_called_once()
                body = call.call_args.kwargs
                if agent.name == "openai":
                    self.assertEqual(body["instructions"], evaluate.JUDGE_RECOVERY_SYSTEM)
                    self.assertEqual(body["input"], evaluate._judge_user("4", "5"))
                    self.assertNotIn("text_format", body)
                    self.assertNotIn("text", body)
                else:
                    self.assertEqual(body["config"]["system_instruction"], evaluate.JUDGE_RECOVERY_SYSTEM)
                    self.assertNotIn("response_json_schema", body["config"])

    def test_cloud_clients_set_four_retries_only_at_construction(self):
        for agent, target in (
            (evaluate.OpenAIAgent(), "openai.OpenAI"),
            (evaluate.AnthropicAgent(), "anthropic.Anthropic"),
        ):
            with self.subTest(provider=agent.name), patch(target, return_value=Mock(max_retries=4)) as constructor:
                client = agent.client()
                self.assertEqual(constructor.call_args.kwargs["max_retries"], 4)
                self.assertIs(agent.client(), client)
                constructor.assert_called_once()
                client.max_retries = 1
                self.assertEqual(agent.client().max_retries, 1)

    def test_http_server_errors_allow_four_sdk_retries_for_each_judge_request(self):
        import anthropic
        import httpx
        import openai

        for agent, sdk, http in (
            (evaluate.OpenAIAgent(), openai.OpenAI, httpx),
            (evaluate.AnthropicAgent(), anthropic.Anthropic, anthropic_tests.httpx),
        ):
            with self.subTest(provider=agent.name):
                requests = []

                def handle(request):
                    requests.append(request)
                    return http.Response(503, json={"error": {"type": "api_error", "message": "Unavailable"}})

                agent._client = sdk(api_key="test", max_retries=4, http_client=http.Client(transport=http.MockTransport(handle)))
                self.addCleanup(agent._client.close)
                with patch("time.sleep"), self.assertRaises(Exception) as failure:
                    agent.judge("4", "4")
                self.assertTrue(evaluate._retryable_error(failure.exception))
                self.assertEqual(len(requests), 10)  # Initial + four retries, for both original and fallback.
                self.assertEqual(agent._client.max_retries, 4)


if __name__ == "__main__":
    unittest.main()
