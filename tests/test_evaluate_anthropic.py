import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import httpx2 as httpx
except ImportError:
    import httpx
from anthropic import Anthropic

import evaluate
from benchmark.models import Problem, Solution, solution_path


def problem():
    return Problem(
        id="2006-2007/IV/8.md#2",
        year="2006-2007",
        stage="IV",
        grade="8",
        number="2",
        statement="Compute 2+2.",
        answer="OFFICIAL_ANSWER",
        reference_solution="OFFICIAL_PROOF",
        relpath="2006-2007/IV/8.md",
    )


def event(kind, **data):
    return (f"event: {kind}\ndata: " + json.dumps({"type": kind, **data}) + "\n\n").encode()


def frames(text="", *, reason="end_turn", thinking=None, refusal=None, output_tokens=20):
    result = [
        event(
            "message_start",
            message={
                "id": "msg-test",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 0},
            },
        )
    ]
    index = 0
    if thinking:
        result.extend(
            [
                event("content_block_start", index=index, content_block={"type": "thinking", "thinking": "", "signature": ""}),
                event("content_block_delta", index=index, delta={"type": "thinking_delta", "thinking": thinking}),
                event("content_block_stop", index=index),
            ]
        )
        index += 1
    if text:
        result.extend(
            [
                event("content_block_start", index=index, content_block={"type": "text", "text": ""}),
                event("content_block_delta", index=index, delta={"type": "text_delta", "text": text}),
                event("content_block_stop", index=index),
            ]
        )
    result.extend(
        [
            event("message_delta", delta={"stop_reason": reason, "stop_sequence": None, "stop_details": refusal}, usage={"output_tokens": output_tokens}),
            event("message_stop"),
        ]
    )
    return result


class TrackingStream(httpx.SyncByteStream):
    def __init__(self, data):
        self.data = data
        self.closed = False

    def __iter__(self):
        yield from self.data

    def close(self):
        self.closed = True


class AnthropicTests(unittest.TestCase):
    def agent(self, *responses):
        self.requests = []
        streams = [TrackingStream(response) for response in responses]

        def handle(request):
            index = len(self.requests)
            self.assertLess(index, len(streams), "Unexpected extra request")
            if index:
                self.assertTrue(streams[index - 1].closed)
            self.requests.append(request)
            return httpx.Response(
                200,
                headers={
                    "content-type": "text/event-stream",
                    "request-id": "req-test",
                },
                stream=streams[index],
            )

        agent = evaluate.AnthropicAgent()

        def client(**kwargs):
            return Anthropic(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)))

        with patch.object(agent, "_api_key", return_value="test"), patch("anthropic.Anthropic", side_effect=client):
            agent.client()
        self.addCleanup(agent.client().close)
        return agent

    def test_current_api_and_answer_first_schema_with_adaptive_thinking(self):
        agent = self.agent(frames('{"final_answer":"4","solution":"2+2=4."}', thinking="Thinking summary"))
        result = agent.solve(problem())
        self.assertEqual(result.answer, "4")
        self.assertEqual(result.solution, "2+2=4.")
        self.assertIsNone(result.error)
        request = self.requests[0]
        self.assertEqual(request.url.path, "/v1/messages")
        self.assertEqual(request.headers["anthropic-version"], "2026-10-21")
        self.assertNotIn("anthropic-beta", request.headers)
        body = json.loads(request.content)
        self.assertTrue(body["stream"])
        self.assertEqual(body["model"], agent.model)
        self.assertEqual(body["thinking"], {"type": "adaptive"})
        self.assertEqual(body["output_config"]["effort"], "high")
        schema = body["output_config"]["format"]["schema"]
        from anthropic import transform_schema

        self.assertEqual(schema, transform_schema(evaluate.MathSolution))
        self.assertEqual(list(schema["properties"]), ["final_answer", "solution"])
        self.assertIn("concise mathematical explanation", schema["properties"]["solution"]["description"])
        self.assertNotIn("step by step", body["system"])
        self.assertEqual(body["system"], evaluate.SOLVE_SYSTEM)
        self.assertEqual(body["messages"], [{"role": "user", "content": evaluate._solve_user(problem())}])
        self.assertNotIn("Full step-by-step", json.dumps(schema))
        self.assertNotIn("OFFICIAL_ANSWER", json.dumps(body))
        self.assertNotIn("OFFICIAL_PROOF", json.dumps(body))
        for removed in ("temperature", "top_p", "top_k", "output_format"):
            self.assertNotIn(removed, body)

    def test_limit_stops_preserve_partial_text_and_complete_answer(self):
        for reason in ("max_tokens", "model_context_window_exceeded", None):
            for text, expected_answer in (
                ('{"final_answer":"4","solution":"Partial explanation', "4"),
                ('{"solution":"Partial explanation","final_answer":"4', ""),
            ):
                with self.subTest(reason=reason, text=text):
                    agent = self.agent(frames(text, reason=reason, output_tokens=16384))
                    result = agent.solve(problem())
                    self.assertEqual(result.error, "TruncatedGenerationError")
                    self.assertEqual(result.solution, "Partial explanation")
                    self.assertEqual(result.answer, expected_answer)
                    self.assertTrue(result.truncated)
                    self.assertEqual(len(self.requests), 1)

    def test_thinking_only_token_limit_is_not_a_json_error(self):
        agent = self.agent(frames(reason="max_tokens", thinking="Available summary", output_tokens=16384))
        result = agent.solve(problem())
        self.assertEqual(result.error, "TruncatedGenerationError")
        self.assertEqual(result.solution, "Available summary")
        self.assertEqual(result.answer, "")

    def test_refusal_discards_valid_json_and_attempts_answer_only_once(self):
        for text in ("", '{"final_answer":"4","solution":"Discard this."}'):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                agent = self.agent(
                    frames(
                        text,
                        reason="refusal",
                        refusal={
                            "type": "refusal",
                            "category": "reasoning_extraction",
                            "explanation": "Request a short explanation.",
                        },
                    ),
                    frames("Declined", reason="refusal"),
                )
                root = Path(directory)
                evaluate.solve_stage([problem()], {agent.name: agent}, root, workers=1)
                saved = Solution.load(solution_path(root, agent.storage_name, problem()), problem().id)
                self.assertEqual(saved.answer, "")
                self.assertEqual(saved.solution, "")
                self.assertIn("Anthropic refusal", saved.error)
                self.assertIn("reasoning_extraction", saved.error)
                self.assertIn("req-test", saved.error)
                self.assertEqual(len(self.requests), 2)
                self.assertTrue(saved.error.startswith("PermanentError:"))

    def test_unexpected_stop_is_not_parsed_as_success(self):
        for reason in ("tool_use", "pause_turn", "stop_sequence"):
            with self.subTest(reason=reason):
                agent = self.agent(frames('{"solution":"Proof","final_answer":"4"}', reason=reason))
                result = agent.solve(problem())
                self.assertEqual(result.answer, "")
                self.assertIn(f"stop_reason={reason}", result.error)
                self.assertIn("req-test", result.error)

    def test_truncated_solve_is_checkpointed_and_recovered_once_in_raw_text(self):
        agent = self.agent(
            frames('{"solution":"Partial explanation', reason="max_tokens"),
            frames(r"\frac{1}{2}", thinking="Separate thinking"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = solution_path(root, agent.storage_name, problem())
            original = agent._recover_answer

            def recover(p, partial):
                saved = Solution.load(path, p.id)
                self.assertEqual(saved.solution, "Partial explanation")
                self.assertEqual(saved.error, "AnswerRecoveryPending: TruncatedGenerationError")
                return original(p, partial)

            with patch.object(agent, "_recover_answer", side_effect=recover):
                evaluate.solve_stage([problem()], {agent.name: agent}, root, workers=1)
            saved = Solution.load(path, problem().id)
            self.assertEqual(saved.answer, r"\frac{1}{2}")
            self.assertEqual(saved.solution, "Partial explanation")
            self.assertFalse(evaluate._needs_solving(path, problem().id, agent.model))
            entry = json.loads(path.read_text(encoding="utf-8"))["solutions"][0]
            self.assertEqual(set(entry), {"problem_id", "solution", "answer", "error", "verdict"})
        body = json.loads(self.requests[-1].content)
        self.assertNotIn("format", body["output_config"])
        self.assertGreater(body["max_tokens"], 0)
        self.assertEqual(body["system"], evaluate.RECOVERY_SYSTEM)
        self.assertNotIn("OFFICIAL_ANSWER", json.dumps(body))
        self.assertNotIn("OFFICIAL_PROOF", json.dumps(body))
        self.assertEqual(len(self.requests), 2)

    def test_token_limited_recovery_is_permanent_on_rerun(self):
        agent = self.agent(
            frames('{"solution":"Partial explanation', reason="max_tokens"),
            frames("4", reason="max_tokens"),
            frames("4"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = solution_path(root, agent.storage_name, problem())
            evaluate.solve_stage([problem()], {agent.name: agent}, root, workers=1)
            self.assertEqual(len(self.requests), 2)
            self.assertFalse(evaluate._needs_solving(path, problem().id, agent.model))
            with patch.object(agent, "_solve") as solve:
                evaluate.solve_stage([problem()], {agent.name: agent}, root, workers=1)
                solve.assert_not_called()
            self.assertEqual(Solution.load(path, problem().id).answer, "")
            self.assertEqual(len(self.requests), 2)

    def test_malformed_or_empty_end_turn_uses_raw_recovery(self):
        for text in ("", "not JSON", '{"solution":"Proof","final_answer":[4]}'):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                agent = self.agent(frames(text), frames("4"))
                root = Path(directory)
                evaluate.solve_stage([problem()], {agent.name: agent}, root, workers=1)
                saved = Solution.load(solution_path(root, agent.storage_name, problem()), problem().id)
                self.assertEqual(saved.answer, "4")
                self.assertEqual(saved.solution, text)
                self.assertIsNone(saved.error)
                self.assertEqual(len(self.requests), 2)

    def test_judge_streams_and_checks_status_and_types(self):
        agent = self.agent(frames('{"is_match":false,"reasoning":"Different values."}'))
        self.assertFalse(agent.judge("4", "5").is_match)
        body = json.loads(self.requests[0].content)
        self.assertTrue(body["stream"])
        self.assertGreater(body["max_tokens"], 0)
        self.assertEqual(body["system"], evaluate.JUDGE_SYSTEM)
        from anthropic import transform_schema

        self.assertEqual(body["output_config"]["format"]["schema"], transform_schema(evaluate.JudgeVerdict))
        self.assertEqual(body["messages"], [{"role": "user", "content": evaluate._judge_user("4", "5")}])
        for text, reason in (
            ('{"is_match":true,"reasoning":"Same"}', "max_tokens"),
            ('{"is_match":"false","reasoning":"Different"}', "end_turn"),
            ("", "end_turn"),
        ):
            with self.subTest(text=text, reason=reason):
                agent = self.agent(frames(text, reason=reason))
                with self.assertRaises(RuntimeError if reason == "max_tokens" else ValueError):
                    agent._judge("4", "5")
                self.assertEqual(len(self.requests), 1)


if __name__ == "__main__":
    unittest.main()
