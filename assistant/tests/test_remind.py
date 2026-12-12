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

    def test_notify_failure_retried_then_given_up(self):  # a failed notification is tried again, 3 times at most
        def broken(rid, text):
            raise OSError("termux-notification missing")
        now = datetime(2026, 12, 10, 18, 0)
        for _ in range(3):
            self.assertEqual(remind.fire_due(self.home, now, broken), [1, 2])
        self.assertEqual(remind.fire_due(self.home, now, broken), [])  # no repeat storm
        self.assertEqual([r["done"] for r in json.loads((self.home / "reminders.json").read_text())], [True, True, False])

    def test_notify_failure_then_success(self):
        def broken(rid, text):
            raise OSError("Termux:API asleep")
        now = datetime(2026, 12, 10, 18, 0)
        remind.fire_due(self.home, now, broken)
        self.assertEqual(remind.fire_due(self.home, now, self.notify), [1, 2])
        self.assertEqual(remind.fire_due(self.home, now, self.notify), [])

    def test_malformed_entry_does_not_block_others(self):
        self.store.save([{"id": 9, "text": "no time"}, {"id": 8, "when": "soon", "done": False}, "junk",
                         {"id": 1, "when": "2026-12-10T17:00", "text": "Call mom", "done": False}])
        self.assertEqual(remind.fire_due(self.home, datetime(2026, 12, 10, 18, 0), self.notify), [1])
        self.assertEqual(len(self.store.load()), 4)  # bad entries kept, not deleted

    def test_termux_notify_raises_on_failure(self):  # so fire_due sees it and retries
        import subprocess
        def run(cmd, **k):  # like subprocess.run when the command exits 1
            if k.get("check"):
                raise subprocess.CalledProcessError(1, cmd)
        with self.assertRaises(subprocess.CalledProcessError):
            remind.termux_notify(7, "x", run=run)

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
