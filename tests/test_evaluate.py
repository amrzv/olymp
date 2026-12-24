import contextlib
import io
import json
import logging
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import OpenAI

import evaluate
from benchmark.models import Problem, RecoveryAttempt, Solution, Verdict, solution_path
from benchmark.report import build_report
from evaluate import JudgeVerdict, LocalAgent, MathSolution, OpenAIAgent


def sample_problem():
    return Problem(
        id="2009-2010/II/8.md#1",
        year="2009-2010",
        stage="II",
        grade="8",
        number="1",
        statement="Compute 2+2.",
        answer="4",
        relpath="2009-2010/II/8.md",
    )


class CloudPromptTests(unittest.TestCase):
    def test_openai_and_gemini_use_shared_prompts(self):
        problem = sample_problem()
        for agent in (evaluate.OpenAIAgent(), evaluate.GeminiAgent()):
            with self.subTest(provider=agent.name), patch.object(agent, "client", return_value=Mock()) as client:
                result = SimpleNamespace(status="completed", parsed=MathSolution(solution="Proof", final_answer="4"), output_parsed=MathSolution(solution="Proof", final_answer="4"))
                if agent.name == "openai":
                    call = client.return_value.responses.parse
                    call.return_value = result
                    agent._solve(problem)
                    self.assertEqual(call.call_args.kwargs["instructions"], evaluate.SOLVE_SYSTEM)
                    self.assertEqual(call.call_args.kwargs["input"], evaluate._solve_user(problem))
                    agent._judge("4", "four")
                    self.assertEqual(call.call_args.kwargs["instructions"], evaluate.JUDGE_SYSTEM)
                    self.assertEqual(call.call_args.kwargs["input"], evaluate._judge_user("4", "four"))
                else:
                    call = client.return_value.models.generate_content
                    for invoke, schema, result, system, prompt in (
                        (lambda: agent._solve(problem), MathSolution, '{"solution":"Proof","final_answer":"4"}', evaluate.SOLVE_SYSTEM, evaluate._solve_user(problem)),
                        (lambda: agent._judge("4", "four"), JudgeVerdict, '{"is_match":true,"reasoning":"Same"}', evaluate.JUDGE_SYSTEM, evaluate._judge_user("4", "four")),
                    ):
                        call.return_value = SimpleNamespace(candidates=[SimpleNamespace(finish_reason="STOP")], text=result)
                        self.assertIsInstance(invoke(), schema)
                        self.assertEqual(call.call_args.kwargs["config"]["system_instruction"], system)
                        self.assertEqual(call.call_args.kwargs["contents"], prompt)
                        self.assertEqual(call.call_args.kwargs["config"]["response_json_schema"], schema.model_json_schema())


class GrokAgentTests(unittest.TestCase):
    def grok_with_transport(self, handle):
        with patch.dict("os.environ", {"XAI_API_KEY": "grok-test", "OPENAI_BASE_URL": "http://unused.invalid"}):
            agent = evaluate.build_agents(["grok"])["grok"]
            transport = httpx.Client(transport=httpx.MockTransport(handle))
            with patch("openai.OpenAI", side_effect=lambda **kw: OpenAI(http_client=transport, **kw)):
                self.addCleanup(agent.client().close)
        return agent

    @staticmethod
    def stream_response(*events):
        data = "".join("data: " + json.dumps({"type": "response." + r["status"], "response": r, "sequence_number": i}) + "\n\n" for i, r in enumerate(events))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=data)

    def test_requires_xai_key_even_if_openai_is_configured(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "other", "XAI_API_KEY": ""}):
            self.assertEqual(evaluate.build_agents(["grok"]), {})

    def test_responses_api_schemas_prompts_and_raw_fallbacks(self):
        problem = sample_problem()
        partial = Solution(problem.id, "grok-4.7", "Partial proof", "")
        requests = []
        replies = iter(['{"solution":"Proof","final_answer":"4"}', '{"is_match":true,"reasoning":"Equivalent."}', "4", "true"])

        def handle(request):
            self.assertEqual(str(request.url), "https://api.x.ai/v1/responses")
            self.assertEqual(request.headers["Authorization"], "Bearer grok-test")
            requests.append(json.loads(request.content))
            return self.stream_response(
                {"id": "resp-test", "status": "created", "output": []},
                {
                    "id": "resp-test",
                    "object": "response",
                    "model": "grok-4.7",
                    "status": "completed",
                    "output": [{"type": "message", "role": "assistant", "status": "completed", "id": "msg-test", "content": [{"type": "output_text", "text": next(replies), "annotations": []}]}],
                },
            )

        agent = self.grok_with_transport(handle)
        self.assertEqual(agent.client().max_retries, evaluate.MAX_RETRIES)
        self.assertEqual(agent.solve(problem).answer, "4")
        self.assertTrue(agent.judge("4", "four").is_match)
        self.assertEqual(agent._recover_answer(problem, partial), "4")
        self.assertEqual(agent._judge_raw("4", "four"), "true")

        for body, (system, prompt, schema) in zip(
            requests,
            (
                (evaluate.SOLVE_SYSTEM, evaluate._solve_user(problem), MathSolution),
                (evaluate.JUDGE_SYSTEM, evaluate._judge_user("4", "four"), JudgeVerdict),
                (evaluate.RECOVERY_SYSTEM, evaluate._recovery_user(problem, partial), None),
                (evaluate.JUDGE_RECOVERY_SYSTEM, evaluate._judge_user("4", "four"), None),
            ),
            strict=True,
        ):
            self.assertEqual(body["model"], agent.model)
            self.assertEqual(body["input"], [{"role": "system", "content": system}, {"role": "user", "content": prompt}])
            self.assertEqual(body["reasoning"], agent.reasoning)
            self.assertTrue(body["stream"])
            self.assertFalse(body["store"])
            self.assertNotIn("service_tier", body)
            if schema:
                fmt = body["text"]["format"]
                self.assertEqual(fmt["type"], "json_schema")
                self.assertTrue(fmt["strict"])
                self.assertEqual(fmt["schema"]["properties"], schema.model_json_schema()["properties"])
            else:
                self.assertNotIn("text", body)

    def test_bad_request_uses_shared_answer_recovery(self):
        def handle(request):
            return httpx.Response(400, json={"error": {"message": "Unsupported option"}})

        agent = self.grok_with_transport(handle)
        problem = sample_problem()
        result = agent.recover_answer(problem, agent.solve(problem))
        self.assertTrue(result.error.startswith("PermanentError: BadRequestError:"))
        self.assertIn("answer-only: BadRequestError:", result.error)
        self.assertFalse(result.retryable)

    def test_dropped_stream_is_retryable(self):
        agent = self.grok_with_transport(lambda req: self.stream_response({"id": "resp-dropped", "status": "created", "output": []}))
        result = agent.solve(sample_problem())
        self.assertTrue(result.retryable)
        self.assertIn("resp-dropped", result.error)

    def test_incomplete_stream_preserves_partial_solution(self):
        agent = self.grok_with_transport(lambda req: self.stream_response({"id": "resp-1", "status": "created", "output": []}, {"id": "resp-1", "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": [{"type": "message", "role": "assistant", "status": "incomplete", "id": "msg-1", "content": [{"type": "output_text", "text": '{"solution":"Partial', "annotations": []}]}]}))
        result = agent.solve(sample_problem())
        self.assertEqual(result.solution, "Partial")
        self.assertTrue(result.truncated)


class LocalAgentTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.content = json.dumps({"solution": "2+2=4", "final_answer": "4"})
        self.finish_reason = "stop"
        self.reasoning_content = "Separate reasoning is not the final JSON."
        self.model_list = {
            "data": [
                {"id": "qwen3.8-27b", "object": "model", "owned_by": "local"},
            ],
            "object": "list",
        }

        def handle(request):
            self.requests.append(request)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json=self.model_list)
            events = []

            def add(delta, finish_reason=None):
                events.append(
                    "data: "
                    + json.dumps(
                        {
                            "id": "chatcmpl-test",
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": "qwen3.8-27b",
                            "choices": [
                                {
                                    "index": 0,
                                    "finish_reason": finish_reason,
                                    "delta": delta,
                                }
                            ],
                        }
                    )
                    + "\n\n"
                )

            add({"role": "assistant"})
            for field, value in (("reasoning_content", self.reasoning_content), ("content", self.content)):
                for offset in range(0, len(value or ""), 7):
                    add({field: value[offset : offset + 7]})
            add({}, self.finish_reason)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(events) + "data: [DONE]\n\n",
            )

        self.agent = LocalAgent("qwen3.8-27b", base_url="http://localhost:1235/v1")
        real_client = OpenAI(
            api_key="local-test",
            base_url=self.agent.base_url,
            timeout=None,
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        )
        with patch("openai.OpenAI", return_value=real_client) as constructor:
            self.agent.client()
            self.assertIsNone(constructor.call_args.kwargs["timeout"])
        self.addCleanup(real_client.close)

    def test_solve_uses_chat_schema_and_exact_model_id(self):
        self.agent.validate_model()
        result = self.agent.solve(sample_problem())
        self.assertIsNone(result.error)
        self.assertEqual(result.answer, "4")
        self.assertEqual(result.model, "qwen3.8-27b")
        request = self.requests[-1]
        self.assertEqual(request.url.path, "/v1/chat/completions")
        body = json.loads(request.content)
        self.assertEqual(body["model"], "qwen3.8-27b")
        self.assertEqual(set(body), {"model", "messages", "response_format", "stream"})
        self.assertTrue(body["stream"])
        self.assertTrue(all(value is None for value in request.extensions["timeout"].values()))
        self.assertEqual(body["response_format"]["type"], "json_schema")
        schema = body["response_format"]["json_schema"]
        self.assertIs(schema["strict"], True)
        self.assertEqual(schema["schema"]["required"], ["solution", "final_answer"])
        self.assertNotIn("reasoning", body)
        self.assertNotIn("temperature", body)
        self.assertNotIn("Reference answer", body["messages"][1]["content"])
        self.assertEqual(body["messages"][0]["content"], evaluate.SOLVE_SYSTEM)
        self.assertEqual(body["messages"][1]["content"], evaluate._solve_user(sample_problem()))

    def test_judge_uses_verdict_schema(self):
        self.content = json.dumps({"is_match": True, "reasoning": "Equivalent."})
        result = self.agent.judge("4", "2+2")
        self.assertTrue(result.is_match)
        self.assertEqual(set(asdict(result)), {"is_match", "reasoning"})
        body = json.loads(self.requests[-1].content)
        self.assertEqual(set(body), {"model", "messages", "response_format", "stream"})
        self.assertTrue(all(value is None for value in self.requests[-1].extensions["timeout"].values()))
        self.assertEqual(body["response_format"]["json_schema"]["name"], "JudgeVerdict")

    def test_judge_prompt_compares_meaning_across_languages(self):
        self.content = json.dumps({"is_match": True, "reasoning": "Equivalent translations."})
        self.agent.judge("Розв'язків немає", "No solutions")
        body = json.loads(self.requests[-1].content)
        self.assertEqual(body["messages"][0]["content"], evaluate.JUDGE_SYSTEM)
        self.assertIn("Compare their meaning across languages", evaluate.JUDGE_SYSTEM)
        self.assertIn('"Yes" and "Ні" are not', evaluate.JUDGE_SYSTEM)
        self.assertIn("regardless of language", body["messages"][1]["content"])
        self.assertIn("Розв'язків немає", body["messages"][1]["content"])
        self.assertIn("No solutions", body["messages"][1]["content"])

    def test_base_url_accepts_server_root_or_api_prefix(self):
        cases = {
            "http://localhost:1235": "http://localhost:1235/v1",
            "http://localhost:1235/": "http://localhost:1235/v1",
            "http://localhost:1235/v1": "http://localhost:1235/v1",
            "http://localhost:1235/v1/": "http://localhost:1235/v1",
            " http://localhost:1235/ ": "http://localhost:1235/v1",
            "http://[::1]:1235": "http://[::1]:1235/v1",
            "https://example.test/proxy/v1/": "https://example.test/proxy/v1",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(LocalAgent("model", base_url=value).base_url, expected)

    def test_invalid_base_url_has_actionable_error(self):
        for value in ("localhost:1235", "file:///tmp/models", "http://", "http://localhost/?x=1"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "--base-url"):
                LocalAgent("model", base_url=value)

    def test_unexpected_model_list_has_actionable_error(self):
        for payload in ({}, {"data": None}, {"data": [{"id": None}]}, {"data": [{"id": ""}]}):
            with self.subTest(payload=payload):
                self.model_list = payload
                with self.assertRaisesRegex(RuntimeError, "OpenAI-compatible API URL"):
                    self.agent.list_models()

    def test_empty_model_list_is_valid(self):
        self.model_list = {"data": [], "object": "list"}
        self.assertEqual(self.agent.list_models(), [])

    def test_missing_model_is_not_silently_replaced(self):
        self.agent.model = "missing"
        with self.assertRaisesRegex(ValueError, "Available IDs: qwen3.8-27b"):
            self.agent.validate_model()

    def test_truncated_output_preserves_a_complete_answer_and_marks_it_partial(self):
        self.finish_reason = "length"
        result = self.agent.solve(sample_problem())
        self.assertEqual(result.error, "TruncatedGenerationError")
        self.assertTrue(result.truncated)
        self.assertEqual(result.answer, "4")
        self.assertEqual(result.solution, "2+2=4")
        self.assertEqual(result.raw_response, self.content)
        self.assertEqual(result.reasoning, self.reasoning_content)

    def test_truncated_solution_string_is_recovered_with_json_escapes(self):
        self.finish_reason = "length"
        partial = "First line\nThen \\frac{1}{2}"
        self.content = '{"solution":' + json.dumps(partial)[:-1]
        result = self.agent.solve(sample_problem())
        self.assertTrue(result.truncated)
        self.assertEqual(result.solution, partial)
        self.assertEqual(result.answer, "")
        self.assertEqual(result.raw_response, self.content)

    def test_cut_off_answer_is_not_used_as_a_final_answer(self):
        self.finish_reason = "length"
        self.content = '{"solution":"Computed.","final_answer":"1, 2, '
        result = self.agent.solve(sample_problem())
        self.assertEqual(result.solution, "Computed.")
        self.assertEqual(result.answer, "")
        self.assertEqual(result.raw_response, self.content)

    def test_answer_before_truncated_solution_is_kept(self):
        self.finish_reason = "length"
        self.content = '{"final_answer":"4","solution":"Working on the proof'
        result = self.agent.solve(sample_problem())
        self.assertEqual(result.answer, "4")
        self.assertEqual(result.solution, "Working on the proof")

    def test_unparseable_partial_reply_is_preserved_without_inventing_fields(self):
        self.finish_reason = "length"
        for content in (None, "", "Working on it", '{"solution":"bad\\escape'):
            with self.subTest(content=content):
                self.content = content
                result = self.agent.solve(sample_problem())
                self.assertTrue(result.truncated)
                self.assertEqual(result.solution, content or self.reasoning_content)
                self.assertEqual(result.answer, "")
                self.assertEqual(result.raw_response, content or None)
                self.assertEqual(result.reasoning, self.reasoning_content)

    def test_truncated_judge_reply_is_not_accepted_as_a_verdict(self):
        self.finish_reason = "length"
        self.content = json.dumps({"is_match": True, "reasoning": "Equivalent."})
        with self.assertRaisesRegex(RuntimeError, "truncated"):
            self.agent.judge("4", "4")

    def test_recovery_uses_one_fresh_answer_only_request_and_preserves_original(self):
        problem = sample_problem()
        problem.answer = "OFFICIAL_ANSWER_NOT_FOR_SOLVER"
        problem.reference_solution = "OFFICIAL_PROOF_NOT_FOR_SOLVER"
        self.finish_reason = "length"
        self.content = '{"solution":"Partial proof'
        partial = self.agent.solve(problem)
        original = asdict(partial)
        self.finish_reason = "stop"
        self.content = "4"
        recovered = self.agent.recover_answer(problem, partial)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(recovered.answer, "4")
        self.assertEqual(recovered.recovery.answer, "4")
        self.assertIsNone(recovered.recovery.error)
        for key in ("solution", "raw_response", "reasoning", "error", "truncated"):
            self.assertEqual(asdict(recovered)[key], original[key])
        body = json.loads(self.requests[-1].content)
        self.assertEqual(set(body), {"model", "messages", "stream"})
        self.assertEqual(body["model"], self.agent.model)
        self.assertEqual([msg["role"] for msg in body["messages"]], ["system", "user"])
        self.assertIn("previous attempt", body["messages"][0]["content"])
        self.assertEqual(body["messages"][0]["content"], evaluate.RECOVERY_SYSTEM)
        self.assertEqual(body["messages"][1]["content"], evaluate._recovery_user(problem, partial))
        user = body["messages"][1]["content"]
        self.assertTrue(user.startswith("Problem:\n" + problem.statement))
        self.assertIn("Partial proof", user)
        self.assertNotIn(self.reasoning_content, user)
        self.assertNotIn(problem.answer, json.dumps(body))
        self.assertNotIn(problem.reference_solution, json.dumps(body))
        self.assertTrue(all(value is None for value in self.requests[-1].extensions["timeout"].values()))
        self.agent.recover_answer(problem, recovered)
        self.assertEqual(len(self.requests), 2)

    def test_recovery_skips_available_answers_and_pending_temporary_errors(self):
        for partial in (
            Solution("id", self.agent.model, "Partial", "4", truncated=True),
            Solution("id", self.agent.model, "", "", error="Network error", retryable=True),
        ):
            with self.subTest(partial=partial):
                self.assertIs(self.agent.recover_answer(sample_problem(), partial), partial)
                self.assertIsNone(partial.recovery)
        self.assertEqual(self.requests, [])

    def test_recovery_shortens_notes_but_keeps_the_original_problem(self):
        work = "BEGIN " + "; ".join(f"Step {n}: x={n*n}" for n in range(1000)) + " LATEST_WORK"
        partial = Solution(
            "id",
            self.agent.model,
            work,
            "",
            truncated=True,
        )
        self.content = "4"
        self.agent.recover_answer(sample_problem(), partial)
        user = json.loads(self.requests[-1].content)["messages"][1]["content"]
        self.assertTrue(user.startswith("Problem:\n" + sample_problem().statement))
        notes = user.split("Previous work (may be incorrect):\n", 1)[1].rsplit(
            "\n\n" + evaluate._RECOVERY_FINAL_INSTRUCTION,
            1,
        )[0]
        self.assertLessEqual(len(notes), 4000)
        self.assertTrue(notes.startswith("BEGIN"))
        self.assertTrue(notes.endswith("LATEST_WORK"))
        self.assertIn("middle omitted", notes)
        self.assertTrue(user.endswith(evaluate._RECOVERY_FINAL_INSTRUCTION))
        self.assertEqual(partial.solution, work)

    def test_failed_recovery_does_not_repeat_or_discard_the_original(self):
        for content in (None, "", "  ", "\n"):
            with self.subTest(content=content):
                partial = Solution(
                    "id",
                    self.agent.model,
                    "Original partial proof",
                    "",
                    error="original truncation",
                    truncated=True,
                    raw_response="original reply",
                    reasoning="original reasoning",
                )
                self.content = content
                before = len(self.requests)
                self.agent.recover_answer(sample_problem(), partial)
                self.assertEqual(partial.answer, "")
                self.assertTrue(partial.recovery.error)
                self.assertEqual(partial.solution, "Original partial proof")
                self.assertEqual(partial.raw_response, "original reply")
                self.assertEqual(partial.reasoning, "original reasoning")
                self.assertTrue(partial.error.startswith("PermanentError: TruncatedGenerationError"))
                self.agent.recover_answer(sample_problem(), partial)
                self.assertEqual(len(self.requests), before + 1)

    def test_truncated_recovery_keeps_its_own_output_and_never_makes_a_third_request(self):
        partial = Solution("id", self.agent.model, "Original proof", "", truncated=True, raw_response="original")
        self.finish_reason = "length"
        self.content = '{"final_answer":"4'
        self.agent.recover_answer(sample_problem(), partial)
        self.assertEqual(partial.answer, "")
        self.assertTrue(partial.recovery.truncated)
        self.assertEqual(partial.recovery.raw_response, self.content)
        self.assertEqual(partial.recovery.reasoning, self.reasoning_content)
        self.assertEqual(partial.raw_response, "original")
        self.agent.recover_answer(sample_problem(), partial)
        self.assertEqual(len(self.requests), 1)

    def test_truncated_raw_recovery_does_not_extract_answer_from_json(self):
        partial = Solution("id", self.agent.model, "Partial proof", "", truncated=True)
        self.finish_reason = "length"
        self.content = '{"final_answer":"4"'
        self.agent.recover_answer(sample_problem(), partial)
        self.assertEqual(partial.answer, "")
        self.assertEqual(partial.recovery.answer, "")
        self.assertTrue(partial.recovery.truncated)
        self.assertTrue(partial.recovery.error)
        self.assertEqual(len(self.requests), 1)

    def test_invalid_or_empty_final_json_is_kept_for_answer_recovery(self):
        for content in (None, "", "not json", '{"solution":"No answer"}'):
            with self.subTest(content=content):
                self.content = content
                result = self.agent.solve(sample_problem())
                self.assertIsNone(result.error)
                self.assertTrue(self.agent.can_recover_answer(result))
                self.assertEqual(result.solution, content or self.reasoning_content)
                self.assertEqual(result.answer, "")

    def test_unexpected_finish_reason_is_an_error(self):
        self.finish_reason = "content_filter"
        result = self.agent.solve(sample_problem())
        self.assertEqual(result.error, "TruncatedGenerationError")
        self.assertEqual(result.stop_reason, "content_filter")
        self.assertFalse(result.retryable)

    def test_local_authentication_does_not_use_cloud_keys(self):
        for token, expected in (("", "lm-studio"), ("local-secret", "local-secret")):
            with self.subTest(token=token), patch.dict(
                "os.environ",
                {
                    "OPENAI_API_KEY": "cloud-secret",
                    "LM_STUDIO_API_KEY": token,
                },
            ), patch("openai.OpenAI") as client:
                agent = LocalAgent("test", base_url="http://localhost:1235/")
                self.assertTrue(agent.available)
                agent.client()
                client.assert_called_once_with(
                    base_url="http://localhost:1235/v1",
                    api_key=expected,
                    timeout=None,
                    max_retries=0,
                )

    def test_run_paths_are_safe_and_stable(self):
        ids = ["org/model", "org:model", "ORG/MODEL", "../../CON", "NUL", "x" * 200]
        names = [LocalAgent(model).storage_name for model in ids]
        for model, name in zip(ids, names):
            self.assertEqual(name, LocalAgent(model).storage_name)
            self.assertEqual(len(Path(name).parts), 1)
            self.assertRegex(name, r"^[a-zA-Z0-9._-]+$")
            self.assertLessEqual(len(name), 121)

    def test_model_folder_has_no_provider_prefix_or_hash(self):
        agent = LocalAgent("google/gemma-4-12b-qat")
        self.assertEqual(agent.storage_name, "gemma-4-12b-qat")
        self.assertEqual(OpenAIAgent("gpt-5").storage_name, "gpt/5")

    def test_only_model_identifies_the_cache(self):
        default = LocalAgent("model").storage_name
        self.assertEqual(default, LocalAgent("model", base_url="http://localhost:1235").storage_name)
        self.assertFalse(hasattr(self.agent, "max_tokens"))
        self.assertFalse(hasattr(self.agent, "timeout"))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.refresh_date = self.enterContext(patch("evaluate.refresh_model_date", return_value=None))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.problem = sample_problem()
        self.enterContext(patch("evaluate.EVAL_OUT", self.root / "eval.md"))
        self.enterContext(patch("evaluate.CHARTS_DIR", self.root / "charts"))
        self.enterContext(patch("evaluate.SOLUTIONS_DIR", self.root))

    def local_args(self, *models):
        return [
            "--local",
            *(models or ("qwen3.8-27b",)),
            "--base-url",
            "http://localhost:1235/v1",
            "--limit",
            "1",
        ]

    def test_local_run_resume_and_model_switch_end_to_end(self):
        with patch("evaluate.build_agents") as cloud, patch("evaluate.load_problems", return_value=[self.problem]), patch.object(LocalAgent, "validate_model"), patch.object(LocalAgent, "_solve", return_value=MathSolution(solution="Computed.", final_answer="4")) as solve, patch.object(LocalAgent, "_judge", return_value=JudgeVerdict(is_match=True, reasoning="Equivalent.")) as judge:
            evaluate.main(self.local_args())
            first_agent = LocalAgent("qwen3.8-27b")
            first_path = solution_path(self.root, first_agent.storage_name, self.problem)
            first_saved = first_path.read_text(encoding="utf-8")
            self.assertTrue(Solution.load(first_path, self.problem.id).verdict.is_match)
            report_path = self.root / first_agent.storage_name / "eval.md"
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("qwen3.8-27b", report)
            self.assertIn("100.0%", report)
            self.assertTrue((report_path.parent / "charts" / "passrate_overall.svg").exists())
            self.assertTrue((self.root / "eval.md").exists())
            self.assertFalse((report_path.parent / "run.json").exists())
            self.assertNotIn("max_tokens", first_saved)
            self.assertNotIn("timeout", first_saved)
            self.assertNotIn('"provider"', first_saved)
            evaluate.main(self.local_args())
            self.assertEqual(solve.call_count, 1)
            self.assertEqual(judge.call_count, 1)
            evaluate.main(self.local_args("qwen3.8-27b", "other/model"))
            self.assertEqual(solve.call_count, 2)
            self.assertEqual(judge.call_count, 2)
            self.assertEqual(first_path.read_text(encoding="utf-8"), first_saved)
            second_path = solution_path(self.root, LocalAgent("other/model").storage_name, self.problem)
            self.assertEqual(Solution.load(second_path, self.problem.id).model, "other/model")
            aggregate = (self.root / "eval.md").read_text(encoding="utf-8")
            self.assertIn("qwen3.8-27b", aggregate)
            self.assertIn("other/model", aggregate)
            self.assertNotIn("other/model", report_path.read_text(encoding="utf-8"))
            cloud.assert_not_called()

    def test_local_models_finish_in_order_before_aggregate_report(self):
        events = []
        self.refresh_date.side_effect = lambda agent: events.append(("date", agent.model))

        def stage(name):
            def record(problems, agents, directory, workers):
                self.assertEqual(list(agents), ["local"])
                self.assertEqual((problems, directory, workers), ([self.problem], self.root, 1))
                events.append((name, agents["local"].model))

            return record

        def report(problems, runs, directory, out, charts, *, model_names, source_root):
            (run,) = runs
            self.assertEqual((out, charts), (directory / run / "eval.md", directory / run / "charts"))
            events.append(("report", model_names[run]))
            return SimpleNamespace(empty=True)

        with patch.object(LocalAgent, "validate_model"), patch("evaluate.build_agents") as cloud, patch("evaluate.load_problems", return_value=[self.problem]), patch("evaluate.solve_stage", side_effect=stage("solve")), patch("evaluate.judge_stage", side_effect=stage("judge")), patch("evaluate.build_report", side_effect=report), patch("evaluate.build_aggregate_report", return_value=SimpleNamespace(empty=True)) as aggregate:
            evaluate.main(["--local", "org/first", "org/second", "org/first"])
        self.assertEqual(events, [(s, m) for m in ("org/first", "org/second") for s in ("date", "solve", "judge", "report")])
        aggregate.assert_called_once()
        cloud.assert_not_called()

    def test_local_models_checked_before_first_solve(self):
        for ids in (["one/a", "missing"], ["one/a", "two/a"]):
            with self.subTest(ids=ids), patch.object(LocalAgent, "list_models", return_value=["one/a", "two/a"]), patch("evaluate.solve_stage") as solve, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluate.main(["--local", *ids])
            solve.assert_not_called()

    def test_local_all_uses_one_inventory_and_evaluates_each_model(self):
        with patch.object(LocalAgent, "list_models", return_value=["org/a", "org/b"]) as inventory, patch("evaluate.build_agents") as cloud, patch("evaluate.load_problems", return_value=[self.problem]), patch("evaluate.solve_stage") as solve, patch("evaluate.build_aggregate_report"):
            evaluate.main(["--local", "all", "--stage", "1"])
        inventory.assert_called_once_with()
        cloud.assert_not_called()
        self.assertEqual([call.args[1]["local"].model for call in solve.call_args_list], ["org/a", "org/b"])

    def test_local_all_empty_inventory_does_not_evaluate(self):
        with patch.object(LocalAgent, "list_models", return_value=[]), patch("evaluate.load_problems") as load:
            with self.assertRaisesRegex(SystemExit, "No local models available"):
                evaluate.main(["--local", "all"])
            load.assert_not_called()

    def test_local_model_listing_does_not_solve_or_initialize_cloud(self):
        with patch("evaluate.build_agents") as cloud, patch("evaluate.load_problems") as load, patch.object(LocalAgent, "list_models", return_value=["qwen3.8-27b"]), contextlib.redirect_stdout(io.StringIO()) as output:
            evaluate.main(["--local", "--list-models"])
            self.refresh_date.assert_not_called()
            self.assertIn("qwen3.8-27b", output.getvalue())
            cloud.assert_not_called()
            load.assert_not_called()
            for name in ("httpx", "httpcore", "httpx2", "httpcore2"):
                self.assertEqual(logging.getLogger(name).level, logging.WARNING)
                self.assertFalse(logging.getLogger(name).isEnabledFor(logging.INFO))

    def test_anthropic_judging_runs_after_solve_stage(self):
        agent = evaluate.AnthropicAgent()
        stages = []
        with patch("evaluate.build_agents", return_value={"anthropic": agent}), patch.object(agent, "client"), patch("evaluate.load_problems", return_value=[self.problem]), patch("evaluate.solve_stage", side_effect=lambda *args: stages.append("solve")), patch("evaluate.judge_stage", side_effect=lambda *args: stages.append("judge")) as judge, patch("evaluate.build_aggregate_report", return_value=SimpleNamespace(empty=True)):
            evaluate.main(["--providers", "anthropic"])
        self.assertEqual(stages, ["solve", "judge"])
        self.assertIs(judge.call_args.args[1][agent.name], agent)

    def test_invalid_cli_combinations_fail_before_provider_calls(self):
        combinations = [
            ["--local", "--providers", "openai"],
            ["--local"],
            ["--model", "x"],
            ["--list-models"],
            ["--workers", "0"],
            ["--limit", "0"],
            ["--local", "x", "--max-tokens", "8192"],
            ["--local", "x", "--timeout", "1800"],
            ["--local", "--model", "x"],
            ["--local", "x", "--run-name", "test"],
            ["--solutions-dir", "elsewhere"],
            ["--providers"],
            ["--providers", "openai,anthropic"],
            ["--local", "a,b"],
            ["--local", "all", "other"],
        ]
        with patch("evaluate.build_agents") as cloud, patch.object(LocalAgent, "client") as local:
            for args in combinations:
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        evaluate.main(args)
                    self.assertEqual(error.exception.code, 2)
            cloud.assert_not_called()
            local.assert_not_called()

    def test_default_workers_and_self_judge_in_local_mode(self):
        with patch.object(LocalAgent, "validate_model"), patch("evaluate.load_problems", return_value=[]), patch("evaluate.solve_stage") as solve, patch("evaluate.judge_stage") as judge, patch("evaluate.build_report", return_value=SimpleNamespace(empty=True)):
            evaluate.main(self.local_args())
            self.assertEqual(solve.call_args.args[3], 1)
            self.assertEqual(solve.call_args.kwargs, {})
            agent = next(iter(solve.call_args.args[1].values()))
            self.assertIs(judge.call_args.args[1][agent.name], agent)

    def test_cloud_mode_keeps_existing_defaults(self):
        with patch("evaluate.build_agents", return_value={"openai": OpenAIAgent()}) as cloud, patch.object(OpenAIAgent, "client"), patch("evaluate.LocalAgent") as local, patch("evaluate.load_problems", return_value=[]), patch("evaluate.solve_stage") as solve:
            evaluate.main(["--stage", "1"])
            cloud.assert_called_once_with(None)
            local.assert_not_called()
            self.assertEqual(solve.call_args.args[3], 4)
            self.assertEqual(solve.call_args.kwargs, {})

    def test_local_load_failure_is_saved_without_stopping_the_run(self):
        with patch.object(LocalAgent, "validate_model"), patch("evaluate.load_problems", return_value=[self.problem]), patch.object(LocalAgent, "_solve", side_effect=RuntimeError("Failed to load model")), patch.object(LocalAgent, "_recover_answer", side_effect=RuntimeError("Failed to load model")), patch("evaluate.judge_stage") as judge:
            evaluate.main(self.local_args())
            path = solution_path(self.root, LocalAgent("qwen3.8-27b").storage_name, self.problem)
            self.assertIn("Failed to load model", Solution.load(path, self.problem.id).error)
            judge.assert_called_once()
            self.assertTrue((path.parents[2] / "eval.md").exists())

    def test_solve_continues_after_permanent_failure_and_caches_it(self):
        agent = LocalAgent("qwen3.8-27b")
        second = sample_problem()
        second.id = "2009-2010/II/8.md#2"
        second.number = "2"
        for workers in (1, 2):
            with self.subTest(workers=workers):
                root = self.root / str(workers)

                def respond(problem):
                    if problem.id == self.problem.id:
                        raise RuntimeError("truncated by the server")
                    return MathSolution(solution="Computed.", final_answer="4")

                with patch.object(agent, "_solve", side_effect=respond) as solve, patch.object(agent, "_recover_answer", side_effect=RuntimeError("Recovery failed")):
                    evaluate.solve_stage([self.problem, second], {agent.name: agent}, root, workers)
                    self.assertEqual(solve.call_count, 2)
                first_path = solution_path(root, agent.storage_name, self.problem)
                second_path = solution_path(root, agent.storage_name, second)
                self.assertEqual(first_path, second_path)
                self.assertIn("truncated", Solution.load(first_path, self.problem.id).error)
                self.assertEqual(Solution.load(second_path, second.id).answer, "4")
                cached = Solution.load(second_path, second.id).to_dict()
                with patch.object(agent, "_solve", return_value=MathSolution(solution="Computed.", final_answer="4")) as solve:
                    evaluate.solve_stage([self.problem, second], {agent.name: agent}, root, workers)
                    solve.assert_not_called()
                self.assertTrue(Solution.load(first_path, self.problem.id).error.startswith("PermanentError:"))
                self.assertEqual(Solution.load(second_path, second.id).to_dict(), cached)

    def test_failed_judge_remains_unjudged_and_can_be_retried(self):
        agent = LocalAgent("qwen3.8-27b")
        path = solution_path(self.root, agent.storage_name, self.problem)
        Solution(self.problem.id, agent.model, "Computed.", "4").save(path)
        with patch.object(agent, "_judge", side_effect=RuntimeError("truncated")), patch.object(agent, "_judge_raw", side_effect=RuntimeError("truncated")):
            evaluate.judge_stage([self.problem], {agent.name: agent}, self.root, 1)
        self.assertIsNone(Solution.load(path, self.problem.id).verdict)
        with patch.object(agent, "_judge", return_value=JudgeVerdict(is_match=True, reasoning="Equivalent.")):
            evaluate.judge_stage([self.problem], {agent.name: agent}, self.root, 1)
        self.assertTrue(Solution.load(path, self.problem.id).verdict.is_match)

    def test_cache_checks_the_saved_model(self):
        path = self.root / "solution.json"
        Solution(self.problem.id, "old-model", "Computed.", "4").save(path)
        self.assertFalse(evaluate._needs_solving(path, self.problem.id, "old-model"))
        self.assertTrue(evaluate._needs_solving(path, "missing#1", "old-model"))
        with self.assertRaisesRegex(ValueError, "different model"):
            evaluate._needs_solving(path, self.problem.id, "new-model")

    def test_partial_answer_is_cached_and_can_be_judged(self):
        agent = LocalAgent("qwen3.8-27b")
        path = solution_path(self.root, agent.storage_name, self.problem)
        solution = Solution(
            self.problem.id,
            agent.model,
            "Partial proof",
            "4",
            error="truncated",
            truncated=True,
            raw_response='{"final_answer":"4","solution":"Partial proof',
            reasoning="Intermediate reasoning",
        )
        solution.save(path)
        self.assertEqual(Solution.load(path, self.problem.id).to_dict(), solution.to_dict())
        self.assertFalse(evaluate._needs_solving(path, self.problem.id, agent.model))
        with patch.object(agent, "_judge", return_value=JudgeVerdict(is_match=True, reasoning="Equivalent.")) as judge:
            evaluate.judge_stage([self.problem], {agent.name: agent}, self.root, 1)
            judge.assert_called_once_with("4", "4")
        saved = Solution.load(path, self.problem.id)
        self.assertTrue(saved.verdict.is_match)
        self.assertTrue(saved.truncated)
        self.assertIsNone(saved.raw_response)
        self.assertEqual(saved.error, "TruncatedGenerationError")
        report = self.root / agent.storage_name / "eval.md"
        records = build_report([self.problem], [agent.storage_name], self.root, report, report.parent / "charts")
        self.assertTrue(records.iloc[0]["truncated"])
        self.assertIn("Truncated replies: 1.", report.read_text(encoding="utf-8"))

    def test_partial_without_answer_stays_retryable(self):
        path = self.root / "partial.json"
        solution = Solution(self.problem.id, "model", "Partial proof", "", error="truncated", truncated=True)
        solution.save(path)
        self.assertTrue(evaluate._needs_solving(path, self.problem.id, "model"))

    def test_null_and_blank_partial_answers_use_recovery_then_can_be_rejudged(self):
        agent = LocalAgent("model")
        path = solution_path(self.root, agent.storage_name, self.problem)
        for answer in (None, "", "  "):
            with self.subTest(answer=answer):
                Solution(
                    self.problem.id,
                    agent.model,
                    "Partial proof",
                    answer,
                    error="TruncatedGenerationError",
                    verdict=Verdict(False, "No answer"),
                ).save(path)
                with patch.object(agent, "_solve") as solve, patch.object(
                    agent,
                    "_complete",
                    return_value="4",
                ) as recovery:
                    evaluate.solve_stage([self.problem], {agent.name: agent}, self.root, 1)
                    solve.assert_not_called()
                    recovery.assert_called_once()
                saved = Solution.load(path, self.problem.id)
                self.assertEqual(saved.answer, "4")
                self.assertIsNone(saved.verdict)
                self.assertFalse(evaluate._needs_solving(path, self.problem.id, agent.model))
                with patch.object(agent, "_judge", return_value=JudgeVerdict(is_match=True, reasoning="Equivalent.")) as judge:
                    evaluate.judge_stage([self.problem], {agent.name: agent}, self.root, 1)
                    judge.assert_called_once_with("4", "4")

    def test_empty_answers_without_work_solve_unless_a_local_error_was_saved(self):
        agent = LocalAgent("model")
        path = solution_path(self.root, agent.storage_name, self.problem)
        for answer in (None, "", "  "):
            for error in (None, "TruncatedGenerationError"):
                with self.subTest(answer=answer, error=error):
                    Solution(self.problem.id, agent.model, "", answer, error=error).save(path)
                    with patch.object(agent, "_solve", return_value=MathSolution(solution="Computed.", final_answer="4")) as solve, patch.object(agent, "_complete", return_value="4") as recovery:
                        evaluate.solve_stage([self.problem], {agent.name: agent}, self.root, 1)
                        if error:
                            solve.assert_not_called()
                            recovery.assert_called_once()
                        else:
                            solve.assert_called_once_with(self.problem)
                            recovery.assert_not_called()
                    saved = Solution.load(path, self.problem.id)
                    self.assertEqual(saved.answer, "4")
                    self.assertEqual(saved.error, error)

    def test_permanently_failed_recovery_with_null_answer_is_cached(self):
        agent = LocalAgent("model")
        path = solution_path(self.root, agent.storage_name, self.problem)
        Solution(
            self.problem.id,
            agent.model,
            "Partial proof",
            None,
            error="TruncatedGenerationError",
        ).save(path)
        with patch.object(agent, "_solve") as solve, patch.object(
            agent,
            "_complete",
            side_effect=RuntimeError("Recovery failed"),
        ) as recovery:
            evaluate.solve_stage([self.problem], {agent.name: agent}, self.root, 1)
            solve.assert_not_called()
            recovery.assert_called_once()
        saved = Solution.load(path, self.problem.id)
        self.assertIsNone(saved.answer)
        self.assertTrue(saved.error.startswith("PermanentError: TruncatedGenerationError"))
        self.assertFalse(evaluate._needs_solving(path, self.problem.id, agent.model))

    def test_null_and_blank_answers_are_not_sent_to_the_judge(self):
        agent = LocalAgent("model")
        for answer in (None, "", "  "):
            with self.subTest(answer=answer), patch.object(agent, "_judge") as judge:
                sol = Solution(self.problem.id, agent.model, "Partial proof", answer)
                verdict = evaluate._judge_one(agent, self.problem, sol)
                self.assertFalse(verdict.is_match)
                judge.assert_not_called()

    def test_solve_progress_updates_once_per_task_without_success_log_lines(self):
        agent = LocalAgent("model")
        second = sample_problem()
        second.id = "2009-2010/II/8.md#2"
        second.number = "2"
        with patch.object(agent, "_solve", return_value=MathSolution(solution="Computed.", final_answer="4")), patch("evaluate.tqdm") as bar, patch.object(evaluate.log, "info") as info:
            evaluate.solve_stage([self.problem, second], {agent.name: agent}, self.root, 1)
        progress = bar.return_value.__enter__.return_value
        self.assertEqual(bar.call_args.kwargs["total"], 2)
        self.assertEqual(bar.call_args.kwargs["desc"], "Stage 1: solving")
        self.assertEqual(progress.update.call_count, 2)
        self.assertTrue(all(call.args == (1,) for call in progress.update.call_args_list))
        self.assertEqual(info.call_count, 1)  # Only the stage summary, not each success.

    def test_truncated_task_is_saved_and_does_not_stop_progress(self):
        agent = LocalAgent("model")
        second = sample_problem()
        second.id = "2009-2010/II/8.md#2"
        second.number = "2"
        partial = evaluate.TruncatedGenerationError('{"solution":"Partial proof', "Thinking")
        with patch.object(agent, "_solve", side_effect=[partial, MathSolution(solution="Computed.", final_answer="4")]), patch.object(agent, "_complete", side_effect=RuntimeError("Recovery unavailable")), patch("evaluate.tqdm") as bar:
            evaluate.solve_stage([self.problem, second], {agent.name: agent}, self.root, 1)
        self.assertEqual(bar.return_value.__enter__.return_value.update.call_count, 2)
        path = solution_path(self.root, agent.storage_name, self.problem)
        saved = Solution.load(path, self.problem.id)
        self.assertTrue(saved.truncated)
        self.assertEqual(saved.solution, "Partial proof")
        self.assertIsNone(saved.reasoning)
        self.assertIsNone(saved.raw_response)
        self.assertTrue(saved.error.startswith("PermanentError: TruncatedGenerationError"))
        self.assertEqual(Solution.load(path, second.id).answer, "4")

    def test_partial_is_checkpointed_before_the_recovery_request(self):
        agent = LocalAgent("model")
        path = solution_path(self.root, agent.storage_name, self.problem)

        def recover(*args):
            saved = Solution.load(path, self.problem.id)
            self.assertTrue(saved.truncated)
            self.assertEqual(saved.solution, "Partial proof")
            self.assertIsNone(saved.raw_response)
            self.assertIsNone(saved.recovery)
            return "4"

        with patch.object(agent, "_solve", side_effect=evaluate.TruncatedGenerationError('{"solution":"Partial proof')), patch.object(agent, "_complete", side_effect=recover) as recovery:
            evaluate.solve_stage([self.problem], {agent.name: agent}, self.root, 1)
        recovery.assert_called_once()
        saved = Solution.load(path, self.problem.id)
        self.assertEqual(saved.answer, "4")
        self.assertIsNone(saved.recovery)
        self.assertEqual(saved.error, "TruncatedGenerationError")
        self.assertFalse(evaluate._needs_solving(path, self.problem.id, agent.model))

    def test_saved_partial_is_recovered_without_resolving_and_then_rejudged(self):
        agent = LocalAgent("model")
        path = solution_path(self.root, agent.storage_name, self.problem)
        Solution(
            self.problem.id,
            agent.model,
            "Partial proof",
            "",
            error="truncated",
            truncated=True,
            verdict=Verdict(False, "No answer produced"),
        ).save(path)
        with patch.object(agent, "_solve") as solve, patch.object(agent, "_complete", return_value="4") as recovery:
            evaluate.solve_stage([self.problem], {agent.name: agent}, self.root, 1)
            solve.assert_not_called()
            recovery.assert_called_once()
        saved = Solution.load(path, self.problem.id)
        self.assertEqual(saved.answer, "4")
        self.assertIsNone(saved.verdict)
        with patch.object(agent, "_judge", return_value=JudgeVerdict(is_match=True, reasoning="Equivalent.")):
            evaluate.judge_stage([self.problem], {agent.name: agent}, self.root, 1)
        out = self.root / "eval.md"
        records = build_report([self.problem], [agent.storage_name], self.root, out, self.root / "charts")
        self.assertTrue(records.iloc[0]["partial_with_answer"])
        self.assertIn("Final answers available: 1", out.read_text(encoding="utf-8"))
        self.assertIn("retry history is not stored", out.read_text(encoding="utf-8"))
        with patch.object(agent, "_solve") as solve, patch.object(agent, "_complete") as recovery:
            evaluate.solve_stage([self.problem], {agent.name: agent}, self.root, 1)
            solve.assert_not_called()
            recovery.assert_not_called()

    def test_recovery_exception_is_saved_without_stopping_remaining_tasks(self):
        agent = LocalAgent("model")
        second = sample_problem()
        second.id = "2009-2010/II/8.md#2"
        second.number = "2"

        def solve(problem):
            if problem.id == self.problem.id:
                raise evaluate.TruncatedGenerationError('{"solution":"Partial proof')
            return MathSolution(solution="Computed.", final_answer="4")

        for workers in (1, 2):
            with self.subTest(workers=workers), patch.object(agent, "_solve", side_effect=solve), patch.object(agent, "_complete", side_effect=RuntimeError("Recovery network error")) as recovery:
                root = self.root / str(workers)
                evaluate.solve_stage([self.problem, second], {agent.name: agent}, root, workers)
                recovery.assert_called_once()
                path = solution_path(root, agent.storage_name, self.problem)
                failed = Solution.load(path, self.problem.id)
                self.assertEqual(failed.solution, "Partial proof")
                self.assertIsNone(failed.recovery)
                self.assertTrue(failed.error.startswith("PermanentError: TruncatedGenerationError"))
                self.assertFalse(evaluate._needs_solving(path, self.problem.id, agent.model))
                self.assertEqual(Solution.load(path, second.id).answer, "4")

    def test_interrupted_recovery_leaves_the_original_partial_on_disk(self):
        agent = LocalAgent("model")
        with patch.object(agent, "_solve", side_effect=evaluate.TruncatedGenerationError('{"solution":"Partial proof')), patch.object(agent, "_complete", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                evaluate.solve_stage([self.problem], {agent.name: agent}, self.root, 1)
        path = solution_path(self.root, agent.storage_name, self.problem)
        saved = Solution.load(path, self.problem.id)
        self.assertEqual(saved.solution, "Partial proof")
        self.assertTrue(saved.truncated)

    def test_recovery_failure_saves_only_the_compact_entry(self):
        path = self.root / "partial.json"
        sol = Solution(
            self.problem.id,
            "model",
            "Partial proof",
            "",
            truncated=True,
            recovery=RecoveryAttempt(error="truncated", truncated=True, raw_response="reply", reasoning="notes"),
        )
        sol.save(path)
        entry = json.loads(path.read_text(encoding="utf-8"))["solutions"][0]
        self.assertEqual(
            entry,
            {
                "problem_id": self.problem.id,
                "solution": "Partial proof",
                "answer": "",
                "error": "TruncatedGenerationError",
                "verdict": None,
            },
        )
        self.assertTrue(Solution.load(path, self.problem.id).truncated)

    def test_temporary_recovery_is_requeued_without_resolving(self):
        agent = OpenAIAgent("model")
        problem = self.problem
        with patch.object(
            agent,
            "_solve",
            side_effect=evaluate.TruncatedGenerationError(
                '{"solution":"Partial proof',
                stop_reason="repetition",
            ),
        ) as solve, patch.object(
            agent,
            "_recover_answer",
            side_effect=[
                ConnectionError("Recovery failed"),
                "4",
            ],
        ) as recovery:
            evaluate.solve_stage([problem], {agent.name: agent}, self.root, 1)
            self.assertEqual(recovery.call_count, 2)
            evaluate.solve_stage([problem], {agent.name: agent}, self.root, 1)
            self.assertEqual(recovery.call_count, 2)
            solve.assert_called_once_with(problem)
            evaluate.solve_stage([problem], {agent.name: agent}, self.root, 1)
            self.assertEqual(recovery.call_count, 2)
        saved = Solution.load(solution_path(self.root, agent.storage_name, problem), problem.id)
        self.assertEqual(saved.answer, "4")
        self.assertEqual(saved.solution, "Partial proof")

    def test_judge_progress_updates_once_per_task(self):
        agent = LocalAgent("model")
        path = solution_path(self.root, agent.storage_name, self.problem)
        Solution(self.problem.id, agent.model, "Computed.", "4").save(path)
        with patch.object(agent, "_judge", return_value=JudgeVerdict(is_match=True, reasoning="Equivalent.")), patch("evaluate.tqdm") as bar, patch.object(evaluate.log, "info") as info:
            evaluate.judge_stage([self.problem], {agent.name: agent}, self.root, 1)
        progress = bar.return_value.__enter__.return_value
        self.assertEqual(bar.call_args.kwargs["desc"], "Stage 2: judging")
        progress.update.assert_called_once_with(1)
        self.assertEqual(info.call_count, 1)

    def test_empty_local_report_is_created_without_key_error(self):
        out = self.root / "empty" / "eval.md"
        records = build_report([], ["test"], self.root, out, out.parent / "charts")
        self.assertTrue(records.empty)
        self.assertIn("No judged solutions", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
