import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from assistant import remind
from assistant.connectors.store import JsonList


class RemindTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.home = Path(self.dir.name)
        self.store = JsonList(self.home / "reminders.json")
        self.store.save([{"id": 1, "when": "2026-12-10T17:00", "text": "Call mom", "done": False},
                         {"id": 2, "when": "2026-12-10T17:30", "text": "Feed cat", "done": False},
                         {"id": 3, "when": "2026-12-11T09:00", "text": "Pay rent", "done": False}])
        self.sent = []

    def tearDown(self):
        self.dir.cleanup()

    def notify(self, rid, text):
        self.sent.append((rid, text))

    def test_fires_each_due_reminder_once(self):  # e.g. the phone was off at 17:00 and 17:30
        now = datetime(2026, 12, 10, 18, 0)
        self.assertEqual(remind.fire_due(self.home, now, self.notify), [1, 2])
        self.assertEqual(remind.fire_due(self.home, now, self.notify), [])
        self.assertEqual(self.sent, [(1, "Call mom"), (2, "Feed cat")])

    def test_future_not_fired(self):
        remind.fire_due(self.home, datetime(2026, 12, 10, 16, 59), self.notify)
        self.assertEqual(self.sent, [])

    def test_notify_failure_keeps_done(self):  # no repeat storm if the notification tool fails
        def broken(rid, text):
            raise OSError("termux-notification missing")
        now = datetime(2026, 12, 10, 18, 0)
        self.assertEqual(remind.fire_due(self.home, now, broken), [1, 2])
        self.assertEqual([r["done"] for r in json.loads((self.home / "reminders.json").read_text())], [True, True, False])

    def test_old_done_ones_cleaned_up(self):  # the file does not grow forever
        self.store.save([{"id": 1, "when": "2026-11-01T17:00", "text": "old", "done": True}])
        remind.fire_due(self.home, datetime(2026, 12, 10, 18, 0), self.notify)
        self.assertEqual(self.store.load(), [])

    def test_termux_notify_command(self):
        calls = []
        remind.termux_notify(7, "Call mom", run=lambda cmd, **k: calls.append(cmd))
        self.assertEqual(calls, [["termux-notification", "--id", "chad-7", "--title", "Chad reminder",
                                  "--content", "Call mom", "--priority", "high"]])


if __name__ == "__main__":
    unittest.main()
