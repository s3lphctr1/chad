import unittest

from assistant.agent import Agent
from assistant.connectors import gcal
from assistant.tools import SigninNeeded

BASE = "https://www.googleapis.com/calendar/v3/calendars/primary/events"


class FakeAuth:
    def __init__(self, answers=None, fail=None):
        self.answers, self.fail, self.calls = answers or {}, fail, []

    def request(self, method, url, params=None, body=None):
        self.calls.append((method, url, params, body))
        if self.fail:
            raise self.fail
        return self.answers.get((method, url), {})


def tool(auth, name):
    return {t.name: t for t in gcal.tools(auth)}[name]


EVENT = {"id": "ev1", "summary": "Dentist", "start": {"dateTime": "2026-12-11T09:00:00+01:00"},
         "end": {"dateTime": "2026-12-11T10:00:00+01:00"}, "location": "Main St 3", "htmlLink": "https://x"}


class GcalTest(unittest.TestCase):
    def test_confirmation_flags(self):
        flags = {t.name: t.needs_confirmation for t in gcal.tools(FakeAuth())}
        self.assertEqual(flags, {"calendar_list_events": False, "calendar_create_event": True,
                                 "calendar_update_event": True, "calendar_delete_event": True})

    def test_list_lines(self):
        allday = {"id": "ev2", "summary": "Holiday", "start": {"date": "2026-12-24"}, "end": {"date": "2026-12-25"}}
        a = FakeAuth({("GET", BASE): {"items": [EVENT, allday]}})
        out = tool(a, "calendar_list_events").run({"start": "2026-12-11", "end": "2026-12-31T00:00", "query": "x"})
        self.assertEqual(out["events"], ["ev1 | 2026-12-11T09:00:00+01:00 | 2026-12-11T10:00:00+01:00 | Dentist | Main St 3",
                                         "ev2 | 2026-12-24 | 2026-12-25 | Holiday | "])
        p = a.calls[0][2]
        self.assertEqual((p["singleEvents"], p["orderBy"], p["q"]), ("true", "startTime", "x"))
        self.assertRegex(p["timeMin"], r"^2026-12-11T00:00:00([+-]\d\d:\d\d|Z)$")

    def test_naive_time_gets_local_offset(self):
        self.assertRegex(gcal.to_rfc3339("2026-12-11T09:00"), r"^2026-12-11T09:00:00([+-]\d\d:\d\d|Z)$")
        self.assertEqual(gcal.to_rfc3339("2026-12-11T09:00:00+02:00"), "2026-12-11T09:00:00+02:00")

    def test_create_body(self):
        a = FakeAuth({("POST", BASE): {"id": "new1", "htmlLink": "https://l"}})
        out = tool(a, "calendar_create_event").run({"title": "Lunch", "start": "2026-12-12T12:00:00+01:00",
                                                    "end": "2026-12-12T13:00:00+01:00", "location": "Cafe"})
        self.assertEqual(out, {"created": "new1", "link": "https://l"})
        self.assertEqual(a.calls[0][3], {"summary": "Lunch", "start": {"dateTime": "2026-12-12T12:00:00+01:00"},
                                         "end": {"dateTime": "2026-12-12T13:00:00+01:00"}, "location": "Cafe"})
        tool(a, "calendar_create_event").run({"title": "Trip", "start": "2026-12-20", "end": "2026-12-22"})
        self.assertEqual(a.calls[1][3]["start"], {"date": "2026-12-20"})

    def test_update_patches_only_changed(self):
        a = FakeAuth({("PATCH", BASE + "/ev1"): {"id": "ev1"}})
        tool(a, "calendar_update_event").run({"id": "ev1", "title": "Dentist (moved)"})
        self.assertEqual(a.calls[0][:2], ("PATCH", BASE + "/ev1"))
        self.assertEqual(a.calls[0][3], {"summary": "Dentist (moved)"})

    def test_delete_uses_delete(self):
        a = FakeAuth()
        self.assertEqual(tool(a, "calendar_delete_event").run({"id": "ev1"}), {"deleted": "ev1"})
        self.assertEqual(a.calls[0][:2], ("DELETE", BASE + "/ev1"))

    def test_previews_show_the_event(self):
        a = FakeAuth({("GET", BASE + "/ev1"): EVENT})
        create = tool(a, "calendar_create_event").preview({"title": "Lunch", "start": "2026-12-12T12:00",
                                                           "end": "2026-12-12T13:00"})
        self.assertIn("Create event", create)
        self.assertIn("Lunch", create)
        delete = tool(a, "calendar_delete_event").preview({"id": "ev1"})
        self.assertIn("Delete event", delete)
        self.assertIn("Dentist", delete)
        update = tool(a, "calendar_update_event").preview({"id": "ev1", "title": "Dentist (moved)"})
        self.assertIn("Dentist -> Dentist (moved)", update)

    def test_update_preview_skips_empty_values(self):  # empty values are not sent, so they are not changes
        a = FakeAuth({("GET", BASE + "/ev1"): EVENT})
        update = tool(a, "calendar_update_event").preview({"id": "ev1", "title": "Dentist (moved)", "location": ""})
        self.assertNotIn("location", update)

    def test_signin_needed_maps_to_error(self):
        t = tool(FakeAuth(fail=SigninNeeded("x")), "calendar_list_events")
        self.assertEqual(Agent._call(t, {"start": "2026-12-11", "end": "2026-12-12"}),
                         {"error": "google_signin_needed", "hint": "open Connections in Chad"})


if __name__ == "__main__":
    unittest.main()
