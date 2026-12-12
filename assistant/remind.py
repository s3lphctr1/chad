"""Posts due reminders as phone notifications. Run by a Termux job every 15 minutes (python -m assistant.remind) and
by the Chad server every 30 s, so they also fire while Chad is stopped."""
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

from assistant.connectors.reminders import valid
from assistant.connectors.store import JsonList

KEEP_DONE = timedelta(days=7)
MAX_TRIES = 3  # a failed notification is tried again on the next runs, then given up (no repeat storm)


def termux_notify(rid, text, run=subprocess.run):
    run(["termux-notification", "--id", f"chad-{rid}", "--title", "Chad reminder", "--content", text,
         "--priority", "high"], timeout=20, check=True, capture_output=True)


def _when(r):
    """The reminder's time, or None for a broken entry (kept in the file, never fired)."""
    return datetime.fromisoformat(r["when"]) if isinstance(r, dict) and valid(r.get("when")) else None


def fire_due(home, now, notify):
    """Marks each due reminder done (saved first, so a crash never repeats it), then notifies. Returns their ids."""
    store, due = JsonList(home / "reminders.json"), []

    def change(items):  # under the file lock: the server thread and the Termux job never both fire one reminder
        due.extend(r for r in items if _when(r) and r.get("done") is False and _when(r) <= now)
        for r in due:
            r["done"] = True
        keep = [r for r in items if not (_when(r) and r.get("done") is True and _when(r) < now - KEEP_DONE)]
        return keep if due or len(keep) != len(items) else None

    store.update(change)
    failed = set()
    for r in due:
        try:
            notify(r["id"], r.get("text", ""))
        except Exception as e:
            print(f"reminder {r['id']} not shown: {e}", flush=True)
            failed.add(r["id"])

    def retry(items):
        for r in items:
            if isinstance(r, dict) and r.get("id") in failed:
                r["tries"] = r.get("tries", 0) + 1
                r["done"] = r["tries"] >= MAX_TRIES
        return items

    if failed:
        store.update(retry)
    return [r["id"] for r in due]


if __name__ == "__main__":
    fire_due(Path.home() / ".galaxy", datetime.now(), termux_notify)
