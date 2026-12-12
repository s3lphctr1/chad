"""Reminders: stored on the phone in ~/.galaxy/reminders.json; assistant/remind.py posts the due ones as phone
notifications (every 15 minutes by a Termux job, and every 30 s while Chad runs)."""
import re
import subprocess
from datetime import datetime

from assistant.connectors.store import JsonList, int_id
from assistant.tools import Tool

SKILL = ("reminders", "list or cancel reminders")


def pretty(iso):
    return datetime.fromisoformat(iso).strftime("%A %d %b %Y, %H:%M")


def valid(iso):
    """True if iso is a time remind.py can read (one broken entry must not stop the others)."""
    try:
        datetime.fromisoformat(iso)
        return True
    except (TypeError, ValueError):
        return False


def tools(home, now=datetime.now, run=subprocess.run):
    store = JsonList(home / "reminders.json")

    def add(a):
        text = (a.get("text") or "").strip()
        if not text:
            return {"error": "a reminder needs a text"}
        try:  # date AND hh:mm required: a bare date would quietly mean midnight
            if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d)?([+-]\d\d:\d\d|Z)?", (a.get("when") or "").strip()):
                raise ValueError
            when = datetime.fromisoformat(a["when"].strip())
        except ValueError:
            return {"error": "when must be a local time like 2026-12-11T17:00"}
        if when.tzinfo:
            when = when.astimezone().replace(tzinfo=None)  # local wall time, as the phone shows it
        if when <= now():
            return {"error": f"{when:%Y-%m-%d %H:%M} has already passed; ask the user for the exact time"}
        iso, out = when.isoformat(timespec="minutes"), {}

        def change(items):
            out["id"] = max((r["id"] for r in items), default=0) + 1
            return items + [{"id": out["id"], "when": iso, "text": text, "done": False}]

        store.update(change)
        return {"id": out["id"], "when": pretty(iso)}

    def pending():
        ok = [r for r in store.load() if isinstance(r, dict) and r.get("done") is False and valid(r.get("when"))]
        return sorted(ok, key=lambda r: r["when"])

    def list_(a):
        return {"reminders": [{"id": r["id"], "when": pretty(r["when"]), "text": r["text"]} for r in pending()]}

    def cancel(a):
        rid = int_id(a)

        def change(items):
            keep = [r for r in items if not (isinstance(r, dict) and r.get("id") == rid and r.get("done") is False)]
            return keep if len(keep) != len(items) else None

        return {"cancelled": rid} if store.update(change) is not None else {"error": f"no pending reminder {a.get('id')}"}

    def preview_cancel(a):
        r = next((r for r in pending() if r.get("id") == int_id(a)), None)
        return (f"Cancel this reminder?\n{pretty(r['when'])}: {r.get('text', '')}" if r
                else f"Cancel reminder {a.get('id')} (not found)")

    def alarm(a):
        m = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", (a.get("time") or "").strip())
        if not m:
            return {"error": "time must be 24-hour HH:MM like 07:30"}
        h, mi = int(m[1]), int(m[2])
        text = (a.get("text") or "").strip()[:100] or "Chad alarm"
        x = "android.intent.extra.alarm."
        try:  # SKIP_UI: the Clock app sets it without opening (checked on the phone 2026-12-10)
            run(["am", "start", "-a", "android.intent.action.SET_ALARM", "--ei", x + "HOUR", str(h),
                 "--ei", x + "MINUTES", str(mi), "--es", x + "MESSAGE", text, "--ez", x + "SKIP_UI", "true"],
                check=True, capture_output=True, timeout=15)
        except (OSError, subprocess.SubprocessError) as e:
            return {"error": f"could not set the alarm: {e}"}
        n = now()
        day = "today" if (h, mi) > (n.hour, n.minute) else "tomorrow"
        return {"alarm": f"{h:02d}:{mi:02d} {day}"}

    return [
        Tool("alarm_set", "Clock-app alarm at 24-hour HH:MM (next time it comes). Tell the user the time.",
             {"type": "object", "properties": {"time": {"type": "string"}, "text": {"type": "string"}},
              "required": ["time"]}, False, alarm),
        Tool("reminder_add", "Phone reminder at a local time like 2026-12-11T17:00. Tell the user the exact time.",
             {"type": "object", "properties": {"when": {"type": "string"}, "text": {"type": "string"}},
              "required": ["when", "text"]}, False, add),
        Tool("reminder_list", "Upcoming reminders.", {"type": "object", "properties": {}}, False, list_,
             skill=SKILL[0]),
        Tool("reminder_cancel", "Cancel a reminder (user confirms).",
             {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}, True, cancel,
             preview_cancel, skill=SKILL[0]),
    ]
