import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import APIError, OpenAI
from pydantic import ValidationError

import evaluate
from benchmark.models import Problem, Solution, solution_path

GRAMMAR_ERROR = 'Engine protocol predict request returned 400: {"error":{"code":400,"message":' '"Failed to initialize samplers: Unexpected empty grammar stack after accepting piece: | (29989)",' '"type":"invalid_request_error"}}'


def sample_problem():
    return Problem(
        id="2009-2010/II/8.md#1",
        year="2009-2010",
        stage="II",
        grade="8",
        number="1",
        statement="Compute 2+2.",
        answer="OFFICIAL_ANSWER",
        relpath="2009-2010/II/8.md",
    )


class RepetitionGuardTests(unittest.TestCase):
    def test_detects_short_loops_across_chunk_boundaries(self):
        for unit in (r"\blob ", r"\n", "\n", "\t ", "again ", "x"):
            for chunk_size in (1, 7, 64, 16384):
                with self.subTest(unit=unit, chunk_size=chunk_size):
                    prefix = "Useful calculation: x=4. "
                    text = prefix + unit * 3000
                    guard = evaluate.RepetitionGuard()
                    detected = None
                    for offset in range(0, len(text), chunk_size):
                        detected = guard.feed(text[offset : offset + chunk_size])
                        if detected is not None:
                            break
                    self.assertIsNotNone(detected)
                    self.assertTrue(text[:detected].startswith("Useful calculation: x=4."))
                    self.assertLessEqual(detected, len(prefix))
                    self.assertLess(guard.seen, 600)
                    self.assertEqual(guard.feed("more text"), detected)

    def test_detects_repeated_paragraphs(self):
        paragraph = "We should reconsider the previous calculation and try to derive the same result again. "
        self.assertIsNotNone(evaluate.RepetitionGuard().feed(paragraph * 30))

    def test_does_not_reject_normal_math_or_two_repetitions(self):
        examples = (
            r"$\frac{1}{2}+\frac{1}{2}=1$. Thus $\blob \blob$.",
            "\n\n".join(f"Step {n}: x={n*n}." for n in range(1000)),
            "0." + "3" * 3000,
            r"\begin{pmatrix}1 & 0 \\ 0 & 1\end{pmatrix}",
        )
        for text in examples:
            with self.subTest(prefix=text[:80]):
                self.assertIsNone(evaluate.RepetitionGuard().feed(text))

    def test_window_is_bounded_and_start_index_is_global(self):
        prefix = "; ".join(f"Step {n}: x={n*n}" for n in range(1000)) + ". "
        guard = evaluate.RepetitionGuard()
        self.assertIsNone(guard.feed(prefix))
        self.assertLessEqual(len(guard.window), 4096)
        start = guard.feed(r"\blob " * 1000)
        self.assertIsNotNone(start)
        self.assertEqual(prefix[:start].rstrip(), prefix.rstrip())
        self.assertLessEqual(len(guard.window), 4096)

    def test_recovery_excerpt_removes_loop_without_mutating_original(self):
        partial = Solution(
            "id",
            "model",
            "Useful proof. " + r"\blob " * 10000,
            "",
            reasoning="Useful reasoning. " + "\n" * 10000,
            truncated=True,
        )
        original = partial.to_dict()
        user = evaluate._recovery_user(sample_problem(), partial)
        self.assertIn("Previous work (may be incorrect):\nUseful proof.\n\nEnd of previous work.", user)
        self.assertTrue(user.endswith(evaluate._RECOVERY_FINAL_INSTRUCTION))
        self.assertEqual(partial.to_dict(), original)
        self.assertNotIn("OFFICIAL_ANSWER", json.dumps(user))

    def test_complete_but_repetitive_answer_is_not_accepted(self):
        error = evaluate.TruncatedGenerationError(
            json.dumps({"solution": "Proof", "final_answer": r"\blob " * 1000}),
            stop_reason="repetition",
        )
        self.assertEqual(error.answer, "")


def event(delta=None, finish_reason=None, *, usage=False):
    choices = (
        []
        if usage
        else [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "delta": delta or {},
            }
        ]
    )
    return (
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": choices,
            }
        )
        + "\n\n"
    ).encode()


def error_event(message=GRAMMAR_ERROR):
    return ("data: " + json.dumps({"error": {"message": message, "type": "invalid_request_error"}}) + "\n\n").encode()


class TrackingStream(httpx.SyncByteStream):
    def __init__(self, frames):
        self.frames = frames
        self.sent = 0
        self.closed = False

    def __iter__(self):
        for frame in self.frames:
            if isinstance(frame, Exception):
                raise frame
            self.sent += 1
            yield frame

    def close(self):
        self.closed = True


def complete_frames(content):
    return [
        event({"role": "assistant"}),
        event({"content": content}),
        event(finish_reason="stop"),
        event(usage=True),
        b"data: [DONE]\n\n",
    ]


class LocalStreamingTests(unittest.TestCase):
    def make_agent(self, *streams):
        self.requests = []

        def handle(request):
            index = len(self.requests)
            self.assertLess(index, len(streams), "Unexpected extra model request")
            if index:
                previous = streams[index - 1]
                closed = previous.is_closed if isinstance(previous, httpx.Response) else previous.closed
                self.assertTrue(closed, "Retry began before closing the previous response")
            self.requests.append(request)
            if isinstance(streams[index], httpx.Response):
                return streams[index]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=streams[index],
            )

        agent = evaluate.LocalAgent("test-model")
        agent._client = OpenAI(
            api_key="test",
            base_url=agent.base_url,
            timeout=None,
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        )
        self.addCleanup(agent._client.close)
        return agent

    def looping_stream(self, field="content", unit=r"\\blob "):
        prefix = '{"solution":"Useful proof. ' if field == "content" else "Useful reasoning. "
        return TrackingStream(
            [
                event({field: prefix}),
                *[event({field: unit}) for _ in range(10000)],
                event(finish_reason="length"),
                b"data: [DONE]\n\n",
            ]
        )

    def test_content_loop_is_closed_early_and_one_answer_recovery_is_saved(self):
        first = self.looping_stream()
        recovery = TrackingStream(complete_frames("4"))
        agent = self.make_agent(first, recovery)
        problem = sample_problem()
        with tempfile.TemporaryDirectory() as directory, patch("evaluate.tqdm"):
            root = Path(directory)
            evaluate.solve_stage([problem], {"local": agent}, root, workers=1)
            saved = Solution.load(solution_path(root, agent.storage_name, problem), problem.id)
        self.assertTrue(first.closed)
        self.assertLess(first.sent, 50)
        self.assertTrue(recovery.closed)
        self.assertEqual(len(self.requests), 2)
        self.assertIsNone(saved.stop_reason)
        self.assertEqual(saved.error, "TruncatedGenerationError")
        self.assertTrue(saved.truncated)
        self.assertEqual(saved.answer, "4")
        self.assertIsNone(saved.recovery)
        self.assertIn("Useful proof", saved.solution)
        self.assertIn(r"\blob", saved.solution)
        self.assertIsNone(saved.raw_response)
        body = json.loads(self.requests[-1].content)
        notes = body["messages"][1]["content"]
        self.assertIn("Previous work (may be incorrect):\nUseful proof.\n\nEnd of previous work.", notes)
        self.assertTrue(notes.endswith(evaluate._RECOVERY_FINAL_INSTRUCTION))
        self.assertNotIn("OFFICIAL_ANSWER", json.dumps(body))
        self.assertEqual(set(body), {"model", "messages", "stream"})
        self.assertTrue(all(value is None for value in self.requests[-1].extensions["timeout"].values()))

    def test_reasoning_loops_are_also_closed_and_preserved(self):
        for field in ("reasoning_content", "reasoning"):
            with self.subTest(field=field):
                stream = self.looping_stream(field, unit="\n")
                agent = self.make_agent(stream)
                partial = agent.solve(sample_problem())
                self.assertTrue(stream.closed)
                self.assertLess(stream.sent, 50)
                self.assertEqual(partial.stop_reason, "repetition")
                self.assertIn("Useful reasoning.", partial.reasoning)
                self.assertEqual(partial.solution, partial.reasoning)
                self.assertEqual(partial.answer, "")

    def test_looping_recovery_is_not_retried_forever(self):
        first = self.looping_stream()
        recovery = self.looping_stream("reasoning_content")
        agent = self.make_agent(first, recovery)
        problem = sample_problem()
        with tempfile.TemporaryDirectory() as directory, patch("evaluate.tqdm"), patch.object(agent, "recover_answer", wraps=agent.recover_answer) as recover:
            root = Path(directory)
            evaluate.solve_stage([problem], {"local": agent}, root, workers=1)
            live_partial = recover.call_args.args[1]
            saved = Solution.load(solution_path(root, agent.storage_name, problem), problem.id)
            self.assertFalse(evaluate._needs_solving(solution_path(root, agent.storage_name, problem), problem.id, agent.model))
        self.assertTrue(first.closed)
        self.assertTrue(recovery.closed)
        self.assertEqual(saved.answer, "")
        self.assertTrue(saved.error.startswith("PermanentError: TruncatedGenerationError"))
        self.assertIsNone(saved.recovery)
        self.assertEqual(live_partial.stop_reason, "repetition")
        self.assertEqual(live_partial.recovery.stop_reason, "repetition")
        self.assertTrue(live_partial.recovery.truncated)
        self.assertTrue(live_partial.recovery.error)
        agent.recover_answer(problem, live_partial)
        self.assertEqual(len(self.requests), 2)

    def test_missing_finish_and_broken_connection_keep_partial_output(self):
        for ending in (b"data: [DONE]\n\n", httpx.ReadError("Connection lost")):
            with self.subTest(ending=type(ending).__name__):
                content = '{"solution":"Useful proof","final_answer":"4'
                stream = TrackingStream([event({"content": content}), ending])
                agent = self.make_agent(stream)
                partial = agent.solve(sample_problem())
                self.assertTrue(stream.closed)
                self.assertIsNone(partial.stop_reason)
                self.assertEqual(partial.error, "TruncatedGenerationError")
                self.assertEqual(partial.solution, "Useful proof")
                self.assertEqual(partial.raw_response, content)
                self.assertEqual(partial.answer, "")

    def test_no_output_connection_failure_remains_a_regular_error(self):
        stream = TrackingStream([httpx.ReadError("Connection lost")])
        partial = self.make_agent(stream).solve(sample_problem())
        self.assertTrue(stream.closed)
        self.assertFalse(partial.truncated)
        self.assertIsNone(partial.stop_reason)
        self.assertIn("Connection lost", partial.error)

    def test_normal_stream_and_empty_usage_frames_succeed(self):
        stream = TrackingStream(
            complete_frames(
                json.dumps(
                    {
                        "solution": r"$\frac{1}{2}+\frac{1}{2}=1$",
                        "final_answer": "1",
                    }
                )
            )
        )
        result = self.make_agent(stream).solve(sample_problem())
        self.assertTrue(stream.closed)
        self.assertEqual(stream.sent, len(stream.frames))
        self.assertFalse(result.truncated)
        self.assertIsNone(result.error)
        self.assertEqual(result.answer, "1")

    def test_grammar_init_failure_recovers_raw_and_remembers_mode_for_subsequent_tasks(self):
        for failure in (
            httpx.Response(400, json={"error": {"message": GRAMMAR_ERROR}}),
            TrackingStream([event({"role": "assistant"}), error_event()]),
        ):
            with self.subTest(failure=type(failure).__name__):
                content = '{"solution":"2+2=4","final_answer":"4"}'
                agent = self.make_agent(
                    failure,
                    TrackingStream(complete_frames("4")),
                    TrackingStream(complete_frames(content)),
                    TrackingStream(complete_frames('{"is_match":true,"reasoning":"Equivalent."}')),
                )
                first = agent.solve(sample_problem())
                self.assertIsNotNone(first.error)
                agent.recover_answer(sample_problem(), first)
                self.assertEqual(first.answer, "4")
                self.assertEqual(agent.solve(sample_problem()).answer, "4")
                self.assertTrue(agent.judge("4", "4").is_match)
                self.assertFalse(agent._use_json_schema)
                self.assertEqual(len(self.requests), 4)
                bodies = [json.loads(request.content) for request in self.requests]
                self.assertEqual(bodies[0]["response_format"]["type"], "json_schema")
                for body, expected_prompt in zip(
                    bodies[1:],
                    (
                        evaluate.RECOVERY_SYSTEM,
                        evaluate.SOLVE_SYSTEM,
                        evaluate.JUDGE_SYSTEM,
                    ),
                ):
                    self.assertEqual(set(body), {"model", "messages", "stream"})
                    self.assertTrue(body["stream"])
                    self.assertEqual(body["model"], agent.model)
                    prompt = body["messages"][0]["content"]
                    self.assertEqual(prompt, expected_prompt)
                self.assertNotIn("OFFICIAL_ANSWER", json.dumps(bodies[:3]))
                self.assertTrue(all(value is None for request in self.requests for value in request.extensions["timeout"].values()))
                self.assertTrue(evaluate.LocalAgent(agent.model)._use_json_schema)

    def test_unrelated_server_errors_do_not_disable_json_schema_or_retry(self):
        for message in (
            "Model not found",
            "Out of memory",
            "Failed to initialize samplers: invalid configuration",
            "Unexpected empty grammar stack after accepting piece: x",
        ):
            with self.subTest(message=message):
                stream = TrackingStream([error_event(message)])
                agent = self.make_agent(stream)
                result = agent.solve(sample_problem())
                self.assertIn(message, result.error)
                self.assertFalse(result.truncated)
                self.assertTrue(stream.closed)
                self.assertTrue(agent._use_json_schema)
                self.assertEqual(len(self.requests), 1)

    def test_grammar_failure_does_not_repeat_structured_request(self):
        agent = self.make_agent(TrackingStream([error_event()]), TrackingStream([error_event()]))
        result = agent.solve(sample_problem())
        self.assertIn("Failed to initialize samplers", result.error)
        self.assertEqual(result.answer, "")
        self.assertFalse(result.truncated)
        self.assertFalse(agent._use_json_schema)
        self.assertEqual(len(self.requests), 1)

    def test_compatibility_output_requires_valid_json_types_and_fields(self):
        for content in (
            "not JSON",
            '```json\n{"solution":"Proof","final_answer":"4\n```',
            '{"solution":"Proof"}',
            '{"solution":"Proof","final_answer":4}',
            '{"solution":"Proof","final_answer":"4","extra":"unexpected"}',
            '{"solution":"Proof","final_answer":"4"}\n{}',
            '{"type":"object","properties":{"solution":"Proof","final_answer":"4"}}',
        ):
            with self.subTest(content=content):
                agent = self.make_agent(
                    TrackingStream(complete_frames(content)),
                )
                agent._use_json_schema = False
                result = agent.solve(sample_problem())
                self.assertIsNone(result.error)
                self.assertEqual(result.solution, content)
                self.assertTrue(agent.can_recover_answer(result))
                self.assertEqual(result.answer, "")
                self.assertEqual(len(self.requests), 1)

    def test_raw_recovery_does_not_parse_or_rewrite_returned_text(self):
        for structured_mode in (True, False):
            for answer in (
                r"\frac{1}{2}",
                "0",
                "UNKNOWN",
                "null",
                "[2]",
                '"4"',
                '{"final_answer":"4"}',
                '{"final_answer":[2]}',
                '```json\n{"final_answer":"4"}\n```',
                "A paragraph.\n\nAnother paragraph.",
            ):
                with self.subTest(structured_mode=structured_mode, answer=answer):
                    agent = self.make_agent(TrackingStream(complete_frames("  " + answer + "\n")))
                    agent._use_json_schema = structured_mode
                    partial = Solution("id", agent.model, "Original work", "")
                    recovered = agent.recover_answer(sample_problem(), partial)
                    self.assertEqual(recovered.answer, answer)
                    self.assertIsNone(recovered.error)
                    self.assertEqual(recovered.solution, "Original work")
                    self.assertEqual(len(self.requests), 1)
                    body = json.loads(self.requests[0].content)
                    self.assertEqual(set(body), {"model", "messages", "stream"})
                    self.assertEqual(body["messages"][0]["content"], evaluate.RECOVERY_SYSTEM)
                    self.assertEqual(agent._use_json_schema, structured_mode)

    def test_recovery_instructions_extract_existing_conclusion_after_bounded_draft(self):
        conclusion = "Final answer: x = -2 or x = 3. Both roots satisfy the equation."
        work = "; ".join(f"Step {n}: consider x={n}" for n in range(1000)) + "\n" + conclusion
        partial = Solution("id", "test-model", work, "")
        problem = sample_problem()
        problem.reference_solution = "OFFICIAL_PROOF"
        agent = self.make_agent(TrackingStream(complete_frames("x = -2 or x = 3")))
        recovered = agent.recover_answer(problem, partial)
        body = json.loads(self.requests[0].content)
        system, user = (message["content"] for message in body["messages"])
        self.assertIn("not the\nsolution writer", system)
        self.assertIn("Do not re-solve, verify, correct, or discuss it", system)
        self.assertIn("No reasoning, intermediate equations", system)
        self.assertIn("Only if no complete conclusion exists", system)
        self.assertIn("Example output: 15 cm^2", system)
        self.assertIn("middle omitted", user)
        self.assertIn(conclusion, user)
        self.assertTrue(user.endswith(evaluate._RECOVERY_FINAL_INSTRUCTION))
        self.assertGreater(user.rfind("Now output ONLY the final answer"), user.index(conclusion))
        self.assertNotIn("OFFICIAL_ANSWER", json.dumps(body))
        self.assertNotIn("OFFICIAL_PROOF", json.dumps(body))
        self.assertEqual(set(body), {"model", "messages", "stream"})
        self.assertEqual(recovered.solution, work)
        self.assertEqual(recovered.answer, "x = -2 or x = 3")
        self.assertEqual(len(self.requests), 1)

    def test_raw_recovery_does_not_mix_separate_reasoning_into_answer(self):
        for field in ("reasoning", "reasoning_content"):
            with self.subTest(field=field):
                stream = TrackingStream(
                    [
                        event({field: "Let us solve it. The calculation gives 15."}),
                        *complete_frames("15 cm^2"),
                    ]
                )
                agent = self.make_agent(stream)
                partial = Solution("id", agent.model, "Original work", "")
                result = agent.recover_answer(sample_problem(), partial)
                self.assertEqual(result.answer, "15 cm^2")
                self.assertEqual(result.solution, "Original work")
                self.assertIsNone(result.error)

    def test_compatibility_truncation_and_stream_failure_retain_fenced_work(self):
        content = "```json\n" + r'{"solution":"Use \frac{1}{2}","final_answer":"\sqrt{'
        for ending in (event(finish_reason="length"), b"data: [DONE]\n\n", httpx.ReadError("Connection lost")):
            with self.subTest(ending=ending):
                agent = self.make_agent(
                    TrackingStream([event({"content": content}), ending]),
                    TrackingStream(complete_frames(r"\sqrt{2}")),
                )
                agent._use_json_schema = False
                problem = sample_problem()
                partial = agent.solve(problem)
                self.assertEqual(partial.error, "TruncatedGenerationError")
                self.assertEqual(partial.solution, content)
                self.assertEqual(partial.answer, "")
                recovered = agent.recover_answer(problem, partial)
                self.assertEqual(recovered.solution, partial.solution)
                self.assertFalse(partial.retryable)
                self.assertEqual(recovered.answer, r"\sqrt{2}")
                self.assertEqual(len(self.requests), 2)

    def test_malformed_solve_gets_one_plain_answer_recovery_without_saving_diagnostics(self):
        replies = (
            r"\[final_answer = 0\]",
            r"\[\text{No solutions for this problem.}\]",
            "Solution:\nWe find " + r"$x=\frac{1}{3}$.",
            r"$x=\frac{1}{3}$, $y=-\frac{5}{3}$",
            '{"solution":null, // unknown\n"final_answer":"0"}',
            '{"solution":"Proof","final_answer":[2]}',
            '{"solution":"Proof","final_answer":"0"}\n{"final_answer":"1"}',
        )
        for content in replies:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as directory:
                agent = self.make_agent(
                    TrackingStream(complete_frames(content)),
                    TrackingStream(complete_frames("0")),
                )
                agent._use_json_schema = False
                root, problem = Path(directory), sample_problem()
                problem.reference_solution = "OFFICIAL_PROOF"
                path = solution_path(root, agent.storage_name, problem)
                evaluate.solve_stage([problem], {"local": agent}, root, workers=1)
                saved = Solution.load(path, problem.id)
                self.assertEqual(saved.answer, "0")
                self.assertEqual(saved.solution, content)
                self.assertIsNone(saved.error)
                self.assertFalse(saved.truncated)
                self.assertFalse(evaluate._needs_solving(path, problem.id, agent.model))
                self.assertEqual(len(self.requests), 2)
                entry = json.loads(path.read_text(encoding="utf-8"))["solutions"][0]
                self.assertEqual(set(entry), {"problem_id", "solution", "answer", "error", "verdict"})
                body = json.loads(self.requests[-1].content)
                self.assertEqual(set(body), {"model", "messages", "stream"})
                self.assertEqual(body["messages"][0]["content"], evaluate.RECOVERY_SYSTEM)
                notes = body["messages"][1]["content"]
                self.assertIn("Previous work (may be incorrect):\n" + saved.solution, notes)
                self.assertTrue(notes.endswith(evaluate._RECOVERY_FINAL_INSTRUCTION))
                self.assertNotIn("OFFICIAL_ANSWER", json.dumps(body))
                self.assertNotIn("OFFICIAL_PROOF", json.dumps(body))
                self.assertTrue(all(value is None for value in self.requests[-1].extensions["timeout"].values()))
                with patch.object(agent, "judge", return_value="judged") as judge:
                    self.assertEqual(evaluate._judge_one(agent, problem, saved), "judged")
                    judge.assert_called_once_with(problem.answer, "0")

    def test_empty_format_recovery_is_permanent_and_not_retried(self):
        for recovery in ("", "  ", "\n"):
            with self.subTest(recovery=recovery), tempfile.TemporaryDirectory() as directory:
                work = "Solution:\nUseful work. Final answer: 4."
                agent = self.make_agent(
                    TrackingStream(complete_frames(work)),
                    TrackingStream(complete_frames(recovery)),
                    TrackingStream(complete_frames("4")),
                )
                agent._use_json_schema = False
                root, problem = Path(directory), sample_problem()
                path = solution_path(root, agent.storage_name, problem)
                evaluate.solve_stage([problem], {"local": agent}, root, workers=1)
                saved = Solution.load(path, problem.id)
                self.assertIn("no final answer", saved.error)
                self.assertEqual(saved.solution, work)
                self.assertEqual(saved.answer, "")
                self.assertFalse(evaluate._needs_solving(path, problem.id, agent.model))
                self.assertEqual(len(self.requests), 2)
                evaluate.solve_stage([problem], {"local": agent}, root, workers=1)
                saved = Solution.load(path, problem.id)
                self.assertEqual(saved.solution, work)
                self.assertEqual(saved.answer, "")
                self.assertTrue(saved.error.startswith("PermanentError:"))
                self.assertFalse(evaluate._needs_solving(path, problem.id, agent.model))
                self.assertEqual(len(self.requests), 2)
                self.assertEqual(json.loads(self.requests[-1].content)["messages"][0]["content"], evaluate.RECOVERY_SYSTEM)

    def test_plain_recovery_truncation_or_repetition_is_not_accepted_or_retried_forever(self):
        for recovery in (
            TrackingStream([event({"content": "4"}), event(finish_reason="length")]),
            self.looping_stream("reasoning_content"),
        ):
            with self.subTest(recovery=recovery), tempfile.TemporaryDirectory() as directory:
                agent = self.make_agent(TrackingStream(complete_frames("Solution: useful work.")), recovery)
                agent._use_json_schema = False
                root, problem = Path(directory), sample_problem()
                evaluate.solve_stage([problem], {"local": agent}, root, workers=1)
                saved = Solution.load(solution_path(root, agent.storage_name, problem), problem.id)
                self.assertEqual(saved.solution, "Solution: useful work.")
                self.assertEqual(saved.answer, "")
                self.assertIn("TruncatedGenerationError", saved.error)
                self.assertEqual(len(self.requests), 2)
                self.assertTrue(recovery.closed)

    def test_invalid_solution_field_keeps_original_reply_for_raw_recovery(self):
        agent = self.make_agent(
            TrackingStream(
                [
                    event({"reasoning_content": "Useful reasoning."}),
                    *complete_frames('{"solution":null,"final_answer":[2]}'),
                ]
            )
        )
        agent._use_json_schema = False
        partial = agent.solve(sample_problem())
        self.assertEqual(partial.solution, '{"solution":null,"final_answer":[2]}')
        self.assertIsNone(partial.error)
        self.assertTrue(agent.can_recover_answer(partial))
        self.assertEqual(partial.answer, "")

    def test_saved_format_failure_recovers_without_requesting_grammar_in_new_run(self):
        agent = self.make_agent(TrackingStream(complete_frames("4")))
        partial = Solution("id", agent.model, "Useful proof.", "", error="InvalidModelOutputError")
        result = agent.recover_answer(sample_problem(), partial)
        self.assertEqual(result.answer, "4")
        self.assertIsNone(result.error)
        self.assertEqual(result.solution, "Useful proof.")
        self.assertEqual(len(self.requests), 1)
        self.assertNotIn("response_format", json.loads(self.requests[0].content))
        self.assertEqual(json.loads(self.requests[0].content)["messages"][0]["content"], evaluate.RECOVERY_SYSTEM)
        agent.recover_answer(sample_problem(), result)
        self.assertEqual(len(self.requests), 1)

    def test_prompt_only_truncated_prose_keeps_partial_work(self):
        content = "Solution:\nStart with " + r"\frac{1}{2}"
        agent = self.make_agent(TrackingStream([event({"content": content}), event(finish_reason="length")]))
        agent._use_json_schema = False
        partial = agent.solve(sample_problem())
        self.assertEqual(partial.solution, content)
        self.assertEqual(partial.answer, "")
        self.assertEqual(partial.error, "TruncatedGenerationError")

    def test_strict_server_mode_does_not_repair_invalid_json(self):
        for content in (
            '```json\n{"solution":"Proof","final_answer":"4"}\n```',
            r'{"solution":"Use \sqrt{2}","final_answer":"4"}',
        ):
            with self.subTest(content=content):
                agent = self.make_agent(TrackingStream(complete_frames(content)))
                result = agent.solve(sample_problem())
                self.assertIsNone(result.error)
                self.assertEqual(result.solution, content)
                self.assertTrue(agent.can_recover_answer(result))
                self.assertTrue(agent._use_json_schema)
                self.assertEqual(len(self.requests), 1)

    def test_compatibility_judge_does_not_coerce_string_booleans(self):
        agent = self.make_agent(
            TrackingStream([error_event()]),
            TrackingStream(complete_frames('{"is_match":"false","reasoning":"Not equivalent."}')),
        )
        with self.assertRaisesRegex(ValueError, "exactly true or false"):
            agent.judge("4", "5")
        self.assertEqual(len(self.requests), 2)
        self.assertNotIn("response_format", json.loads(self.requests[-1].content))

    def test_compatibility_mode_keeps_repetition_guard_and_one_answer_recovery(self):
        loop = self.looping_stream(unit=r"\blob ")
        loop.frames[0] = event({"content": '```json\n{"solution":"Useful proof. '})
        agent = self.make_agent(
            loop,
            TrackingStream(complete_frames("4")),
        )
        agent._use_json_schema = False
        problem = sample_problem()
        with tempfile.TemporaryDirectory() as directory, patch("evaluate.tqdm"):
            root = Path(directory)
            evaluate.solve_stage([problem], {"local": agent}, root, workers=1)
            saved = Solution.load(solution_path(root, agent.storage_name, problem), problem.id)
        self.assertTrue(loop.closed)
        self.assertLess(loop.sent, 50)
        self.assertEqual(saved.answer, "4")
        self.assertEqual(saved.error, "TruncatedGenerationError")
        self.assertIn("Useful proof.", saved.solution)
        self.assertEqual(len(self.requests), 2)
        recovery = json.loads(self.requests[-1].content)
        self.assertNotIn("response_format", recovery)
        self.assertEqual(recovery["messages"][0]["content"], evaluate.RECOVERY_SYSTEM)
        self.assertIn("Useful proof.", recovery["messages"][1]["content"])
        self.assertNotIn(r"\blob", recovery["messages"][1]["content"])

    def test_engine_error_after_partial_output_does_not_discard_it_for_fallback(self):
        for field, text in (
            ("content", '{"solution":"Useful partial proof'),
            ("reasoning_content", "Useful reasoning"),
        ):
            with self.subTest(field=field):
                stream = TrackingStream([event({field: text}), error_event()])
                agent = self.make_agent(stream)
                result = agent.solve(sample_problem())
                self.assertTrue(result.truncated)
                self.assertIn("Useful", result.solution)
                self.assertTrue(stream.closed)
                self.assertTrue(agent._use_json_schema)
                self.assertEqual(len(self.requests), 1)

    def test_inflight_grammar_failure_does_not_repeat_after_another_worker_changes_mode(self):
        agent = evaluate.LocalAgent("test-model")

        def complete(*args, use_json_schema):
            if use_json_schema:
                agent._use_json_schema = False
                raise APIError(GRAMMAR_ERROR, httpx.Request("POST", "http://localhost/v1/chat/completions"), body=None)
            return evaluate.MathSolution(solution="2+2=4", final_answer="4")

        with patch.object(agent, "_stream_completion", side_effect=complete) as stream:
            result = agent.solve(sample_problem())
        self.assertEqual(result.answer, "")
        self.assertFalse(result.retryable)
        self.assertEqual([call.kwargs["use_json_schema"] for call in stream.call_args_list], [True])


if __name__ == "__main__":
    unittest.main()
