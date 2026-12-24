import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx2
from google import genai
from google.genai import types

import evaluate


class GeminiTests(unittest.TestCase):
    @patch.dict("os.environ", {"GOOGLE_CLOUD_PROJECT": "test-project"}, clear=True)
    def test_http_retries_and_stateless_structured_output(self):
        requests = []
        replies = iter(['{"final_answer":"4","solution":"2 + 2 = 4"}', '{"is_match":true,"reasoning":"Equivalent."}', "4", "true"])

        def handle(request):
            requests.append(request)
            if len(requests) <= evaluate.MAX_RETRIES:
                return httpx2.Response(503, json={"error": {"code": 503, "message": "Unavailable"}})
            text = next(replies)
            return httpx2.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {"role": "model", "parts": [{"text": text}]},
                        }
                    ]
                },
            )

        real_client = genai.Client
        agent = evaluate.GeminiAgent()
        with httpx2.Client(transport=httpx2.MockTransport(handle)) as transport:

            def construct(*, http_options, **kwargs):
                http_options.httpx_client = transport
                self.assertEqual(http_options.retry_options.attempts, 1 + evaluate.MAX_RETRIES)
                return real_client(http_options=http_options, **kwargs)

            with patch.object(genai, "Client", side_effect=construct), patch.object(agent, "_api_key", return_value="test"), patch("time.sleep"):
                with agent.client():
                    problem = SimpleNamespace(statement="Compute 2+2")
                    answer = agent._solve(problem)
                    self.assertTrue(agent._judge("4", "four").is_match)
                    partial = evaluate.Solution("test", agent.model, "Partial proof", "")
                    self.assertEqual(agent._recover_answer(problem, partial), "4")
                    self.assertEqual(agent._judge_raw("4", "four"), "true")
        self.assertEqual(answer.final_answer, "4")
        schemas = [evaluate.MathSolution] * (1 + evaluate.MAX_RETRIES) + [evaluate.JudgeVerdict, None, None]
        for request, schema in zip(requests, schemas, strict=True):
            self.assertEqual(request.url.host, "aiplatform.googleapis.com")
            self.assertEqual(request.url.path, "/v1/projects/test-project/locations/global/" "publishers/google/models/gemini-4-neon:generateContent")
            self.assertEqual(request.headers["x-goog-api-key"], "test")
            self.assertNotIn("X-Vertex-AI-LLM-Request-Type", request.headers)
            self.assertNotIn("X-Vertex-AI-LLM-Shared-Request-Type", request.headers)
            body = json.loads(request.content)
            config = body["generationConfig"]
            self.assertEqual(types.ThinkingConfig.model_validate(config["thinkingConfig"]).thinking_level, "XHIGH")
            self.assertNotIn("tools", body)
            if schema:
                self.assertEqual(config["responseMimeType"], "application/json")
                self.assertEqual(config["responseJsonSchema"], schema.model_json_schema())
            else:
                self.assertNotIn("responseJsonSchema", config)
                self.assertNotIn("responseMimeType", config)

    def test_project_and_location_are_paired(self):
        for project, location in (("", None), ("test-project", "us")):
            with self.subTest(project=project), patch.dict(
                "os.environ",
                {
                    "GOOGLE_CLOUD_PROJECT": project,
                    "GOOGLE_CLOUD_LOCATION": "us",
                },
            ), patch.object(genai, "Client") as factory:
                evaluate.GeminiAgent().client()
                self.assertEqual(factory.call_args.kwargs["project"], project or None)
                self.assertEqual(factory.call_args.kwargs["location"], location)

    def test_client_exists_before_workers_and_closes_even_on_failure(self):
        agent = evaluate.GeminiAgent()
        client = Mock()

        def solve(*_):
            self.assertIs(agent._client, client)
            with ThreadPoolExecutor(2) as pool:
                self.assertEqual(list(pool.map(lambda _: agent.client(), range(3))), [client] * 3)
            client.close.assert_not_called()
            raise RuntimeError("stage interrupted")

        with patch.object(genai, "Client", return_value=client) as factory, patch("evaluate.build_agents", return_value={"gemini": agent}), patch("evaluate.load_problems", return_value=[]), patch("evaluate.refresh_model_date"), patch("evaluate.solve_stage", side_effect=solve), self.assertRaisesRegex(RuntimeError, "stage interrupted"):
            evaluate.main(["--providers", "gemini"])
        factory.assert_called_once()
        client.close.assert_called_once_with()

    def test_incomplete_preserves_partial_solve_but_failed_output_is_not_accepted(self):
        agent = evaluate.GeminiAgent()
        with patch.object(agent, "client") as client:
            response = types.GenerateContentResponse(candidates=[types.Candidate(finish_reason="MAX_TOKENS", content=types.Content(parts=[types.Part(text='{"solution":"Part of proof')]))])
            client.return_value.models.generate_content.return_value = response
            with self.assertRaises(evaluate.TruncatedGenerationError) as error:
                agent._solve(SimpleNamespace(statement="Compute 2+2"))
            self.assertEqual(error.exception.solution, "Part of proof")
            response.candidates[0].finish_reason = types.FinishReason.SAFETY
            with self.assertRaisesRegex(RuntimeError, "SAFETY"):
                agent._judge_raw("4", "4")

    def test_blocked_prompt_without_candidates_is_not_accepted(self):
        agent = evaluate.GeminiAgent()
        with patch.object(agent, "client") as client:
            client.return_value.models.generate_content.return_value = types.GenerateContentResponse()
            with self.assertRaisesRegex(RuntimeError, "no candidates"):
                agent._judge_raw("4", "4")

    def test_malformed_solver_json_preserves_work_for_answer_recovery(self):
        agent = evaluate.GeminiAgent()
        with patch.object(agent, "client") as client:
            client.return_value.models.generate_content.return_value = SimpleNamespace(candidates=[SimpleNamespace(finish_reason="STOP")], text="2 + 2 = 4")
            result = agent._solve(SimpleNamespace(statement="Compute 2+2"))
            self.assertEqual((result.solution, result.final_answer), ("2 + 2 = 4", ""))
