"""Notes: things the user asks Chad to remember. Stored on the phone in ~/.galaxy/notes.json."""
import time

from assistant.connectors.store import JsonList, int_id
from assistant.tools import Tool

MAX_TEXT, MAX_NOTES, MAX_FOUND = 2000, 1000, 10


def tools(home):
    store = JsonList(home / "notes.json")

    def save(a):
        text = (a.get("text") or "").strip()
        if not text or len(text) > MAX_TEXT:
            return {"error": f"a note needs 1 to {MAX_TEXT} characters"}
        out = {}

        def change(items):
            if len(items) >= MAX_NOTES:
                out["error"] = f"{MAX_NOTES} notes is the limit; delete some first"
                return None
            out["saved"] = max((n["id"] for n in items), default=0) + 1
            return items + [{"id": out["saved"], "text": text, "created": time.strftime("%Y-%m-%d %H:%M")}]

        store.update(change)
        return out

    def search(a):
        words = (a.get("query") or "").lower().split()
        hits = [n for n in reversed(store.load()) if all(w in n["text"].lower() for w in words)]
        return {"notes": hits[:MAX_FOUND]}

    def find(nid):
        return next((n for n in store.load() if n["id"] == nid), None)

    def delete(a):
        nid = int_id(a)

        def change(items):
            keep = [n for n in items if n["id"] != nid]
            return keep if len(keep) != len(items) else None

        return {"deleted": nid} if store.update(change) is not None else {"error": f"no note {a.get('id')}"}

    def preview_delete(a):
        n = find(int_id(a))
        return f"Delete this note?\n{n['text']}" if n else f"Delete note {a.get('id')} (not found)"

    num = {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
    return [
        Tool("note_save", "Remember something for the user.",
             {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}, False, save),
        Tool("note_search", "Find saved notes (words; empty = newest).",
             {"type": "object", "properties": {"query": {"type": "string"}}}, False, search),
        Tool("note_delete", "Delete a note (user confirms).", num, True, delete, preview_delete),
    ]
