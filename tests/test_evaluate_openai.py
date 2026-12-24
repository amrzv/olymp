import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import evaluate


class OpenAIResponseTests(unittest.TestCase):
    def response(self, **kwargs):
        values = dict(status="completed", id="resp-test", _request_id="req-test", output=[], output_parsed=None, incomplete_details=None, usage=None, error=None)
        values.update(kwargs)
        return NS(**values)

    def test_completed_parsed_output_is_returned(self):
        parsed = evaluate.MathSolution(solution="Proof", final_answer="4")
        self.assertIs(evaluate.OpenAIAgent()._parsed_response(self.response(output_parsed=parsed)), parsed)

    def test_refusal_is_identified_not_guessed(self):
        response = self.response(output=[NS(type="message", content=[NS(type="refusal", refusal="Declined")])])
        with self.assertRaisesRegex(RuntimeError, "openai refusal: Declined.*req-test"):
            evaluate.OpenAIAgent()._parsed_response(response)

    def test_incomplete_output_preserves_partial_solution(self):
        response = self.response(status="incomplete", incomplete_details=NS(reason="max_output_tokens"), output=[NS(type="message", content=[NS(type="output_text", text='{"solution":"Partial proof')])])
        agent = evaluate.OpenAIAgent()
        with patch.object(agent, "client", return_value=Mock()) as client:
            client.return_value.responses.parse.return_value = response
            problem = NS(id="test", statement="Compute 2+2")
            saved = agent.solve(problem)
        self.assertEqual(saved.solution, "Partial proof")
        self.assertEqual(saved.error, "TruncatedGenerationError")
        self.assertFalse(saved.has_answer)

    def test_reasoning_only_completed_response_has_diagnostics(self):
        response = self.response(output=[NS(type="reasoning")], usage=NS(output_tokens=100, output_tokens_details=NS(reasoning_tokens=100)))
        with self.assertRaises(RuntimeError) as error:
            evaluate.OpenAIAgent()._parsed_response(response)
        for detail in ("status=completed", "response_id=resp-test", "request_id=req-test", "reasoning_tokens=100", "output_types=['reasoning']"):
            self.assertIn(detail, str(error.exception))
        self.assertNotIn("refusal", str(error.exception))

    def test_failed_response_is_not_accepted_even_with_parsed_output(self):
        response = self.response(status="failed", error=NS(code="server_error"), output_parsed=evaluate.JudgeVerdict(is_match=True, reasoning="Same"))
        with self.assertRaisesRegex(ConnectionError, "status=failed.*server_error"):
            evaluate.OpenAIAgent()._parsed_response(response)


if __name__ == "__main__":
    unittest.main()
