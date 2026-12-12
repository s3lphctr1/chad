import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from assistant.connectors import reminders

NOW = datetime(2026, 12, 10, 18, 0)  # a Thursday, 6 pm


class RemindersTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.home = Path(self.dir.name)
        self.t = {t.name: t for t in reminders.tools(self.home, now=lambda: NOW)}

    def tearDown(self):
        self.dir.cleanup()

    def add(self, when, text="Call mom"):
        return self.t["reminder_add"].run({"when": when, "text": text})

    def test_add_answer_repeats_time(self):  # Chad must say the exact time back
        r = self.add("2026-12-11T17:00")
        self.assertEqual(r, {"id": 1, "when": "Friday 11 Dec 2026, 17:00"})

    def test_cancel_id_as_string(self):  # the model sometimes sends "1"
        self.add("2026-12-11T17:00")
        self.assertIn("Call mom", self.t["reminder_cancel"].preview({"id": "1"}))
        self.assertEqual(self.t["reminder_cancel"].run({"id": "1"}), {"cancelled": 1})

    def test_past_time_refused(self):
        self.assertIn("error", self.add("2026-12-10T17:00"))  # "at 5" when it is already 6 pm
        self.assertEqual(self.t["reminder_list"].run({}), {"reminders": []})

    def test_bad_time_refused(self):
        for bad in ("tomorrow at 5", "", "2026-13-40T10:00"):
            self.assertIn("error", self.add(bad))
        self.assertIn("error", self.add("2026-12-11T17:00", text="  "))

    def test_date_without_time_refused(self):  # "tomorrow" alone must not become a midnight reminder
        for bad in ("2026-12-11", "20261211T17", "2026-12-11T17"):
            self.assertIn("error", self.add(bad))

    def test_list_soonest_first_pending_only(self):
        self.add("2026-12-12T09:00", "Pay rent")
        self.add("2026-12-11T17:00", "Call mom")
        items = self.t["reminder_list"].run({})["reminders"]
        self.assertEqual([i["text"] for i in items], ["Call mom", "Pay rent"])
        self.assertEqual(items[0]["when"], "Friday 11 Dec 2026, 17:00")

    def test_cancel_needs_confirmation(self):
        rid = self.add("2026-12-11T17:00")["id"]
        c = self.t["reminder_cancel"]
        self.assertTrue(c.needs_confirmation)
        self.assertIn("Call mom", c.preview({"id": rid}))
        self.assertIn("Friday 11 Dec 2026, 17:00", c.preview({"id": rid}))
        self.assertEqual(c.run({"id": rid}), {"cancelled": rid})
        self.assertEqual(self.t["reminder_list"].run({})["reminders"], [])
        self.assertIn("error", c.run({"id": 42}))


if __name__ == "__main__":
    unittest.main()


class AlarmTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.calls = []
        tools = reminders.tools(Path(self.dir.name), now=lambda: NOW, run=lambda args, **kw: self.calls.append(args))
        self.alarm = {t.name: t for t in tools}["alarm_set"]

    def tearDown(self):
        self.dir.cleanup()

    def test_alarm_intent_args(self):
        r = self.alarm.run({"time": "19:05", "text": "Pick up son"})
        self.assertEqual(r, {"alarm": "19:05 today"})
        self.assertEqual(self.calls, [[
            "am", "start", "-a", "android.intent.action.SET_ALARM",
            "--ei", "android.intent.extra.alarm.HOUR", "19",
            "--ei", "android.intent.extra.alarm.MINUTES", "5",
            "--es", "android.intent.extra.alarm.MESSAGE", "Pick up son",
            "--ez", "android.intent.extra.alarm.SKIP_UI", "true"]])

    def test_alarm_blank_text_gets_default(self):
        self.alarm.run({"time": "19:05", "text": "   "})
        self.assertIn("Chad alarm", self.calls[0])

    def test_alarm_bad_time_refused(self):
        for bad in ("25:00", "7pm", "", "12:60"):
            self.assertIn("error", self.alarm.run({"time": bad, "text": "x"}))
        self.assertEqual(self.calls, [])

    def test_alarm_tomorrow_when_time_passed(self):  # it is 18:00 now
        self.assertEqual(self.alarm.run({"time": "07:30", "text": "Wake up"}), {"alarm": "07:30 tomorrow"})
