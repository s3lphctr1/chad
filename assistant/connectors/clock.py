"""clock_now: the phone's local date and time (the model has no clock)."""
import datetime

from assistant.tools import Tool


def now(_args):
    t = datetime.datetime.now().astimezone()
    return {"iso": t.isoformat(timespec="minutes"), "weekday": t.strftime("%A")}


def tools():
    return [Tool("clock_now", "Local date and time.", {"type": "object", "properties": {}}, False, now)]
