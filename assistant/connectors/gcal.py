"""Google Calendar tools (primary calendar). Listing is free; create, change and delete need the user's yes."""
import datetime
import urllib.parse

from assistant.tools import Tool

SKILL = ("calendar", "Google Calendar")
BASE = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
FIELDS = {"title": "summary", "location": "location", "description": "description"}


def to_rfc3339(s):
    """'2026-12-11' or '2026-12-11T09:00' (no zone) -> full RFC 3339 in the phone's time zone."""
    t = datetime.datetime.fromisoformat(s)
    if t.tzinfo is None:
        t = t.astimezone()  # naive = phone local time
    return t.isoformat(timespec="seconds")


def _when(s):
    """Event time object: a bare date makes an all-day event."""
    return {"date": s} if len(s) == 10 else {"dateTime": to_rfc3339(s)}


def _t(x):
    return x.get("dateTime") or x.get("date") or ""


def _line(e):
    return " | ".join([e.get("id", ""), _t(e.get("start", {})), _t(e.get("end", {})), e.get("summary", ""),
                       e.get("location", "")])


def _url(event_id):
    return BASE + "/" + urllib.parse.quote(event_id, safe="")


def _body(a):
    body = {FIELDS[k]: a[k] for k in ("title", "location", "description") if a.get(k)}
    for k in ("start", "end"):
        if a.get(k):
            body[k] = _when(a[k])
    return body


def _describe(title, start, end, location="", description=""):
    lines = [f"Title: {title}", f"When: {start} - {end}"]
    if location:
        lines.append(f"Where: {location}")
    if description:
        lines.append(f"Notes: {description}")
    return "\n".join(lines)


def tools(auth):
    def list_events(a):
        p = {"timeMin": to_rfc3339(a["start"]), "timeMax": to_rfc3339(a["end"]), "singleEvents": "true",
             "orderBy": "startTime", "maxResults": 50}
        if a.get("query"):
            p["q"] = a["query"]
        return {"events": [_line(e) for e in auth.request("GET", BASE, params=p).get("items", [])]}

    def create(a):
        r = auth.request("POST", BASE, body=_body(a))
        return {"created": r.get("id"), "link": r.get("htmlLink")}

    def update(a):
        auth.request("PATCH", _url(a["id"]), body=_body({k: v for k, v in a.items() if k != "id"}))
        return {"updated": a["id"]}

    def delete(a):
        auth.request("DELETE", _url(a["id"]))
        return {"deleted": a["id"]}

    def current(event_id):
        try:
            return auth.request("GET", _url(event_id))
        except Exception:
            return {}

    def preview_create(a):
        return "Create event:\n" + _describe(a.get("title", ""), a.get("start", ""), a.get("end", ""),
                                             a.get("location", ""), a.get("description", ""))

    def preview_update(a):
        e = current(a["id"])
        old = {"title": e.get("summary", "?"), "location": e.get("location", ""), "description": e.get("description", ""),
               "start": _t(e.get("start", {})), "end": _t(e.get("end", {}))}
        changes = [f"{k}: {old[k]} -> {a[k]}" for k in ("title", "start", "end", "location", "description") if a.get(k)]
        return f"Change event \"{old['title']}\":\n" + "\n".join(changes)

    def preview_delete(a):
        e = current(a["id"])
        if not e:
            return f"Delete event {a['id']} (details could not be loaded)"
        return "Delete event:\n" + _describe(e.get("summary", ""), _t(e.get("start", {})), _t(e.get("end", {})),
                                             e.get("location", ""))

    s = {"type": "string"}
    when = {"type": "string"}  # ISO 8601 local time, or a date for all-day (said once in the list tool)
    ts = [
        Tool("calendar_list_events", "List events. Times: 2026-12-11T09:00 (local) or 2026-12-11 (all day).",
             {"type": "object", "properties": {"start": when, "end": when, "query": s}, "required": ["start", "end"]},
             False, list_events),
        Tool("calendar_create_event", "Create event (user confirms).",
             {"type": "object", "properties": {"title": s, "start": when, "end": when, "location": s, "description": s},
              "required": ["title", "start", "end"]}, True, create, preview_create),
        Tool("calendar_update_event", "Change event fields (user confirms).",
             {"type": "object", "properties": {"id": s, "title": s, "start": when, "end": when, "location": s,
                                               "description": s}, "required": ["id"]}, True, update, preview_update),
        Tool("calendar_delete_event", "Delete event (user confirms).",
             {"type": "object", "properties": {"id": s}, "required": ["id"]}, True, delete, preview_delete),
    ]
    for t in ts:
        t.skill = SKILL[0]
    return ts
