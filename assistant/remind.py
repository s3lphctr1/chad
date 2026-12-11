"""Posts due reminders as phone notifications. Run by a Termux job every 15 minutes (python -m assistant.remind) and
by the Chad server every 30 s, so they also fire while Chad is stopped."""
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

from assistant.connectors.store import JsonList

KEEP_DONE = timedelta(days=7)


def termux_notify(rid, text, run=subprocess.run):
    run(["termux-notification", "--id", f"chad-{rid}", "--title", "Chad reminder", "--content", text,
         "--priority", "high"], timeout=20, check=False, capture_output=True)


def fire_due(home, now, notify):
    """Marks each due reminder done (saved first, so a crash never repeats it), then notifies. Returns their ids."""
    due = []

    def change(items):  # under the file lock: the server thread and the Termux job never both fire one reminder
        due.extend(r for r in items if not r["done"] and datetime.fromisoformat(r["when"]) <= now)
        for r in due:
            r["done"] = True
        keep = [r for r in items if not (r["done"] and datetime.fromisoformat(r["when"]) < now - KEEP_DONE)]
        return keep if due or len(keep) != len(items) else None

    JsonList(home / "reminders.json").update(change)
    for r in due:
        try:
            notify(r["id"], r["text"])
        except Exception as e:  # never retried: a missed notification beats one every 30 s
            print(f"reminder {r['id']} not shown: {e}", flush=True)
    return [r["id"] for r in due]


if __name__ == "__main__":
    fire_due(Path.home() / ".galaxy", datetime.now(), termux_notify)
