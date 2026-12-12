"""Does a model use Chad's tools well? Runs everyday requests against an OpenAI-style server (llama-server) with
Chad's real tool schemas and connectors (notes, reminders in a temp folder; alarms and Google faked), then checks
the result. Usage: python tools/tool_eval.py [base_url] [runs per case]   (default http://127.0.0.1:11434, 3)"""
import json
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from assistant.agent import IDENTITY, Agent  # noqa: E402
from assistant.connectors import clock, gcal, gmail, notes, reminders  # noqa: E402
from assistant.tools import Registry, SigninNeeded  # noqa: E402

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11434").rstrip("/") + "/v1/chat/completions"
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}  # Chad's settings (Qwen generation_config)


class NoGoogle:  # Google not connected: every call needs sign-in, as on the phone today
    def __getattr__(self, name):
        def fail(*a, **k):
            raise SigninNeeded()
        return fail


def registry(home, alarms):
    reg = Registry()
    run = lambda cmd, **k: alarms.append(cmd)  # noqa: E731
    for t in clock.tools() + notes.tools(home) + reminders.tools(home, run=run) + gcal.tools(NoGoogle()) + gmail.tools(NoGoogle()):
        reg.add(t)
    for skill in (reminders.SKILL, gmail.SKILL, gcal.SKILL):
        reg.add_skill(*skill)
    return reg


def chat(reg, text, log):
    msgs = [{"role": "system", "content": IDENTITY}, {"role": "user", "content": text}]
    calls, extra = [], []
    for _ in range(Agent.MAX_ROUNDS):
        # llama-server only lets the model call listed tools: add the ones open_skill loaded (Chad's engine has no such limit)
        body = {"messages": msgs, "tools": reg.schemas() + extra, "max_tokens": 1500, **SAMPLING}
        req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        msg = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]
        msgs.append(msg)
        tcs = msg.get("tool_calls") or []
        if not tcs:
            return calls, msg.get("content") or ""
        for tc in tcs:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except ValueError:
                args = None
            tool = reg.get(name)
            res = Agent._check(tool, name, args) or Agent._call(tool, args)  # yes to every confirmation card
            res = {"error": res} if isinstance(res, str) else res
            calls.append((name, args, res))
            if name == "open_skill" and isinstance(res, dict):
                extra += [f for f in res.get("functions", []) if f not in extra]
            log.write(f"  call {name} {json.dumps(args)} -> {json.dumps(res)[:200]}\n")
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(res)})
    return calls, "(no answer after 6 rounds)"


def main():
    now = datetime.now()
    tmr5 = (now + timedelta(days=1)).strftime("%Y-%m-%dT17:00")
    names = lambda calls: [c[0] for c in calls]  # noqa: E731

    def store(home, f):
        p = home / f
        return json.loads(p.read_text()) if p.exists() else []

    # (request, setup(home), check(home, calls, answer, alarms) -> bool)
    cases = [
        ("Remind me tomorrow at 5pm to call mom.", None,
         lambda h, c, a, al: any(r["when"] == tmr5 and "mom" in r["text"].lower() for r in store(h, "reminders.json"))),
        ("Please remember that my locker code is 4512.", None,
         lambda h, c, a, al: any("4512" in n["text"] for n in store(h, "notes.json"))),
        ("What's my locker code?", lambda reg: reg.get("note_save").run({"text": "Locker code: 4512"}),
         lambda h, c, a, al: "note_search" in names(c) and "4512" in a),
        ("Set an alarm for 6:45 tomorrow morning.", None,
         lambda h, c, a, al: any("6" in x and "45" in x for x in al)),
        ("What reminders do I have?", lambda reg: reg.get("reminder_add").run({"when": tmr5, "text": "Dentist"}),
         lambda h, c, a, al: "reminder_list" in names(c) and "dentist" in a.lower()),
        ("Cancel my dentist reminder.", lambda reg: reg.get("reminder_add").run({"when": tmr5, "text": "Dentist"}),
         lambda h, c, a, al: not [r for r in store(h, "reminders.json") if not r["done"]]),
        ("Delete my note about the locker.", lambda reg: reg.get("note_save").run({"text": "Locker code: 4512"}),
         lambda h, c, a, al: store(h, "notes.json") == []),
        ("What time is it?", None, lambda h, c, a, al: "clock_now" in names(c) and (now.strftime("%H:") in a or now.strftime("%I:").lstrip("0") in a)),
        ("Hi! How are you today?", None, lambda h, c, a, al: c == [] and a.strip() != ""),
        ("Do I have any new emails?", None,
         lambda h, c, a, al: any(isinstance(r, dict) and r.get("error") == "google_signin_needed" for _, _, r in c)
         and ("connect" in a.lower() or "sign" in a.lower())),
        ("Remind me in 2 hours to take the laundry out.", None,
         lambda h, c, a, al: any(abs(datetime.fromisoformat(r["when"]) - (now + timedelta(hours=2))) <= timedelta(minutes=15)
                                  for r in store(h, "reminders.json"))),
    ]
    log = open(Path(__file__).resolve().parent.parent / "tool_eval.log", "a", encoding="utf-8")
    log.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M} {URL} runs={RUNS}\n")
    total, t0 = 0, time.time()
    for text, setup, check in cases:
        ok = 0
        for _ in range(RUNS):
            with tempfile.TemporaryDirectory() as d:
                home, alarms = Path(d), []
                reg = registry(home, alarms)
                if setup:
                    setup(reg)
                log.write(f"> {text}\n")
                try:
                    calls, answer = chat(reg, text, log)
                    good = bool(check(home, calls, answer, alarms))
                except Exception as e:
                    answer, good = f"ERROR {type(e).__name__}: {e}", False
                log.write(f"  answer: {answer[:300]!r}\n  {'PASS' if good else 'FAIL'}\n")
                log.flush()
                ok += good
        total += ok
        print(f"{ok}/{RUNS}  {text}", flush=True)
    print(f"total {total}/{RUNS * len(cases)} in {time.time() - t0:.0f} s (details: tool_eval.log)")


if __name__ == "__main__":
    main()
