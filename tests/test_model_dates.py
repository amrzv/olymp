import tempfile
import unittest
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from benchmark import model_dates
from benchmark.models import Solution, save_model_date, saved_model_date


class ModelDateTests(unittest.TestCase):
    def test_gemini_uses_published_release_for_exact_model_only(self):
        table = b"""<table>
            <tr><th>Model ID</th><th>Replacement model ID</th><th>Release date</th></tr>
            <tr><td>gemini-older</td><td>gemini-test</td><td>March 1, 2025</td></tr>
            <tr><td><a><code>gemini-test</code></a></td><td></td><td>July 21, 2026</td></tr>
            </table>"""
        agent = Mock(model="models/gemini-test")
        agent.name = "gemini"
        with patch.object(model_dates, "urlopen", side_effect=lambda *a, **kw: BytesIO(table)) as lookup:
            self.assertEqual(model_dates.fetch_date(agent), "2026-07-21")
            lookup.assert_called_once_with(model_dates.GEMINI_MODEL_VERSIONS, timeout=10)
            agent.model = "gemini-test-preview"
            with self.assertLogs("benchmark.model_dates", level="WARNING"):
                self.assertIsNone(model_dates.refresh_model_date(agent))
        agent.client.assert_not_called()

    def test_cloud_refresh_overwrites_only_active_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            path = run / "8.json"
            solution = Solution("8.md#1", "active", "Worked", "5")
            solution.save(path)
            for provider in ("openai", "anthropic", "grok"):
                with self.subTest(provider=provider):
                    agent = Mock(model="active")
                    agent.name = provider
                    result = agent.client.return_value.models.retrieve.return_value
                    result.created = 1704067200
                    result.created_at = datetime(2025, 1, 2, tzinfo=timezone.utc)
                    save_model_date(run, agent.model, model_dates.refresh_model_date(agent))
                    agent.client.return_value.models.retrieve.assert_called_once_with("active", timeout=10)
                    solution.save(path)
                    self.assertEqual(saved_model_date(run, "active"), "2025-01-02" if provider == "anthropic" else "2024-01-01")
                    self.assertIsNone(saved_model_date(run, "other"))
                    before = path.read_bytes()
                    agent.client.return_value.models.retrieve.side_effect = TimeoutError()
                    with self.assertLogs("benchmark.model_dates", level="WARNING"):
                        save_model_date(run, agent.model, model_dates.refresh_model_date(agent))
                    self.assertEqual(path.read_bytes(), before)

    def test_local_prefers_created_then_last_modified(self):
        agent = Mock(model="phi-4-mini-reasoning")
        agent.name = "local"
        with patch("huggingface_hub.model_info") as lookup:
            lookup.return_value.created_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
            lookup.return_value.last_modified = datetime(2025, 7, 1, tzinfo=timezone.utc)
            info = model_dates.fetch_date(agent)
            lookup.assert_called_once_with("microsoft/Phi-4-mini-reasoning", timeout=10)
            self.assertEqual(info, "2024-01-01")
            lookup.return_value.created_at = None
            info = model_dates.fetch_date(agent)
            self.assertEqual(info, "2025-07-01")
            agent.client.assert_not_called()
