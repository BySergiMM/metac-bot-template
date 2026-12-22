"""Alerts leave the forecast job through a file that gl65 collects.

CallMeBot has answered 403 since 2026-11-02, from GitHub's runners and from
gl65, so every alert of the bot was lost. With ALERT_OUTBOX set, notify.py
writes the message to that file and never touches the network.
"""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from scripts import notify

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class OutboxTests(unittest.TestCase):
    def send(self, path, text):
        with mock.patch.dict(os.environ, {"ALERT_OUTBOX": path}), \
                mock.patch("scripts.notify.urllib.request.urlopen") as urlopen, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = notify.main(["whatsapp", "--message", text])
        urlopen.assert_not_called()
        return code

    def test_messages_are_appended_one_json_line_each_and_nothing_is_sent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "out.jsonl")
            self.assertEqual(self.send(path, "⚠️ uno\n• dos"), 0)
            self.assertEqual(self.send(path, "tres"), 0)
            with open(path, encoding="utf-8") as handle:
                self.assertEqual([json.loads(line)["text"] for line in handle],
                                 ["⚠️ uno\n• dos", "tres"])

    def test_an_unwritable_outbox_is_a_failed_send(self):
        """The callers keep their marker unsaved on failure and retry."""
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.send(os.path.join(folder, "no", "out.jsonl"), "x"), 1)

    def test_an_empty_message_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "out.jsonl")
            self.assertEqual(self.send(path, "  "), 1)
            self.assertFalse(os.path.exists(path))


class WiringTests(unittest.TestCase):
    def setUp(self):
        import yaml

        with open(os.path.join(ROOT, ".github", "workflows", "run_bot_on_tournament.yaml"),
                  encoding="utf-8") as handle:
            self.job = yaml.safe_load(handle)["jobs"]["forecast_job"]

    def test_the_outbox_is_uploaded_last_even_when_the_job_failed(self):
        last = self.job["steps"][-1]
        path = self.job["env"]["ALERT_OUTBOX"]
        self.assertEqual(last["with"]["path"], path)
        self.assertEqual(last["with"]["name"], "bot-alerts")
        self.assertIn("always()", last["if"])
        self.assertIn(path, last["if"])
        self.assertTrue(last["continue-on-error"])

    def test_no_forecasting_code_can_write_to_the_public_outbox(self):
        """Only the spend and health checks and the failure step send alerts;
        main.py, which knows the forecasts, must not."""
        with open(os.path.join(ROOT, "main.py"), encoding="utf-8") as handle:
            source = handle.read()
        self.assertIsNone(re.search(r"ALERT_OUTBOX|NOTIFY_SCRIPT|notify\.py|_send_whatsapp", source))


if __name__ == "__main__":
    unittest.main()
