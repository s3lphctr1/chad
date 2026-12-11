import json
import unittest

from assistant.agent import Agent
from assistant.connectors import clock
from assistant.tests.fakes import FakeEngine
from assistant.tools import Registry, Tool

CALL = "<tool_call>\n<function={}>\n{}</function>\n</tool_call>"


def call(name, **args):
    return CALL.format(name, "".join(f"<parameter={k}>\n{json.dumps(v)}\n</parameter>\n" for k, v in args.items()))


def make(outputs, extra_tools=()):
    reg = Registry()
    for t in clock.tools():
        reg.add(t)
    ran = []
    reg.add(Tool("mail_send", "Send a mail.", {"type": "object", "properties": {"to": {"type": "string"}},
                                                "required": ["to"]},
                 True, lambda a: ran.append(a) or {"sent": True}, lambda a: f"Send to {a['to']}"))
    for t in extra_tools:
        reg.add(t)
    eng = FakeEngine(outputs)
    agent = Agent(eng, reg, effort="low")
    agent.start()
    return agent, eng, ran


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.events = []

    def emit(self, e):
        self.events.append(e)

    def kinds(self):
        return [e["type"] for e in self.events]

    def test_clock_now_fields(self):
        out = clock.tools()[0].run({})
        self.assertRegex(out["iso"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d")
        self.assertIn(out["weekday"], ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])

    def test_plain_answer(self):
        agent, eng, _ = make([["think", "</think>", "Hel", "lo"]])
        agent.send("Hi", self.emit)
        pieces = [e for e in self.events if e["type"] == "piece"]
        self.assertEqual([p["thinking"] for p in pieces], [True, False, False])  # the </think> piece is not shown
        self.assertEqual("".join(p["text"] for p in pieces if not p["thinking"]), "Hello")
        self.assertEqual(self.kinds()[-1], "done")
        self.assertIn("<|im_start|>user\nHi<|im_end|>", eng.text())
        self.assertTrue(eng.text().endswith("<|im_end|>\n"))  # the assistant turn is closed

    def test_tool_round_trip(self):
        agent, eng, _ = make([["</think>", call("clock_now")], ["</think>", "It is noon."]])
        agent.send("What time is it?", self.emit)
        self.assertIn("tool", self.kinds())
        self.assertIn("<|im_start|>tool\n", eng.text())
        self.assertIn('"weekday"', eng.text())
        self.assertEqual(self.kinds()[-1], "done")

    def test_confirm_needed_waits(self):
        agent, eng, ran = make([["</think>", call("mail_send", to="sam@example.com")], ["</think>", "Sent."]])
        agent.send("Mail Sam", self.emit)
        confirm = [e for e in self.events if e["type"] == "confirm"]
        self.assertEqual(len(confirm), 1)
        self.assertEqual(confirm[0]["preview"], "Send to sam@example.com")
        self.assertEqual(ran, [])
        agent.confirm(confirm[0]["id"], True, self.emit)
        self.assertEqual(ran, [{"to": "sam@example.com"}])
        self.assertIn('{"sent": true}', eng.text())

    def test_confirm_no_sends_cancel(self):
        agent, eng, ran = make([["</think>", call("mail_send", to="x@y.z")], ["</think>", "Ok, not sent."]])
        agent.send("Mail X", self.emit)
        cid = [e for e in self.events if e["type"] == "confirm"][0]["id"]
        agent.confirm(cid, False, self.emit)
        self.assertEqual(ran, [])
        self.assertIn('{"cancelled_by_user": true}', eng.text())

    def test_confirm_twice_or_unknown_id_runs_once(self):
        agent, eng, ran = make([["</think>", call("mail_send", to="x@y.z")], ["</think>", "Sent."]])
        agent.send("Mail X", self.emit)
        cid = [e for e in self.events if e["type"] == "confirm"][0]["id"]
        agent.confirm(cid, True, self.emit)
        with self.assertRaises(KeyError):
            agent.confirm(cid, True, self.emit)
        with self.assertRaises(KeyError):
            agent.confirm("nope", True, self.emit)
        self.assertEqual(len(ran), 1)

    def test_malformed_call_runs_nothing(self):
        bad_unclosed = ["</think>", "<tool_call>\n<function=mail_send>\n<parameter=to>\na@b.c\n</parameter>\n"]
        unknown = ["</think>", call("rm_rf")]
        missing_arg = ["</think>", call("mail_send")]
        agent, eng, ran = make([bad_unclosed, unknown, missing_arg, ["</think>", "Sorry."]])
        agent.send("Do it", self.emit)
        self.assertEqual(ran, [])
        self.assertEqual(eng.text().count('{"error": '), 3)
        self.assertNotIn("confirm", self.kinds())
        self.assertEqual(self.kinds()[-1], "done")

    def test_tool_round_limit(self):
        agent, eng, _ = make([["</think>", call("clock_now")]] * 7)
        agent.send("Loop", self.emit)
        self.assertEqual(self.kinds()[-2:], ["error", "done"])
        self.assertEqual(eng.outputs, [])

    def test_send_while_confirm_pending_is_refused(self):
        agent, eng, ran = make([["</think>", call("mail_send", to="x@y.z")]])
        agent.send("Mail X", self.emit)
        agent.send("Something else", self.emit)
        self.assertEqual(self.kinds()[-1], "error")

    def test_context_full_summarizes_and_continues(self):
        reg = Registry()
        for t in clock.tools():
            reg.add(t)
        eng = FakeEngine([["</think>", "First answer."], ["We talked about lunch."], ["</think>", "Second."]], ctx=900)
        agent = Agent(eng, reg, effort="low")
        agent.start()
        agent.send("x" * 800, self.emit)  # leaves less than 600 of the 900-token fake context
        agent.send("And now?", self.emit)
        self.assertIn("note", self.kinds())
        self.assertEqual(eng.restored, 1)
        self.assertIn("(Summary of our conversation so far: We talked about lunch.)\n\nAnd now?", eng.text())
        self.assertEqual(self.kinds()[-1], "done")

    def test_context_full_during_turn_starts_over(self):
        from assistant.engine_client import ContextFull
        agent, eng, _ = make([])
        eng.fail = ("run", ContextFull("err full"))
        agent.send("Read all my mail", self.emit)
        self.assertEqual(self.kinds()[-1], "error")
        self.assertIn("new chat", self.events[-1]["text"])
        self.assertEqual(eng.restored, 1)

    def test_engine_crash_reported(self):
        from assistant.engine_client import EngineError
        reg = Registry()
        for t in clock.tools():
            reg.add(t)
        eng = FakeEngine([], fail=("generate", EngineError("engine stopped")))
        fresh = FakeEngine([["</think>", "Back."]])
        agent = Agent(eng, reg, effort="low", restart=lambda: fresh)
        agent.start()
        agent.send("Hi", self.emit)
        self.assertIn("error", self.kinds())
        self.assertEqual(self.kinds()[-1], "note")
        self.assertIs(agent.engine, fresh)
        self.assertIsNotNone(fresh.marked)
        agent.send("Hi again", self.emit)
        self.assertEqual(self.kinds()[-1], "done")

    def test_failing_preview_does_not_block_chat(self):  # e.g. Google sign-in expired while building the card
        def bad_preview(a):
            raise RuntimeError("google down")
        t = Tool("mail_trash", "Trash.", {"type": "object", "properties": {"to": {"type": "string"}}, "required": ["to"]},
                 True, lambda a: {"trashed": True}, bad_preview)
        agent, eng, _ = make([["</think>", call("mail_trash", to="x")], ["</think>", "Could not."]], [t])
        agent.send("Trash it", self.emit)
        self.assertIsNone(agent.pending)
        self.assertNotIn("confirm", self.kinds())
        self.assertIn("google down", eng.text())  # the model got the error as the tool result
        self.assertEqual(self.kinds()[-1], "done")

    def test_pending_confirm_event_kept_for_new_pages(self):
        agent, _, _ = make([["</think>", call("mail_send", to="sam")]])
        agent.send("Send it", self.emit)
        self.assertEqual(agent.pending["event"], [e for e in self.events if e["type"] == "confirm"][0])

    def test_restart_kills_old_engine(self):
        from assistant.engine_client import EngineError
        reg = Registry()
        for t in clock.tools():
            reg.add(t)
        eng = FakeEngine([], fail=("generate", EngineError("garbage reply")))
        agent = Agent(eng, reg, effort="low", restart=lambda: FakeEngine([]))
        agent.start()
        agent.send("Hi", self.emit)
        self.assertTrue(eng.killed)

    def test_failed_restart_reports(self):
        from assistant.engine_client import EngineError
        def boom():
            raise EngineError("engine did not start")
        reg = Registry()
        for t in clock.tools():
            reg.add(t)
        agent = Agent(FakeEngine([], fail=("generate", EngineError("x"))), reg, effort="low", restart=boom)
        agent.start()
        agent.send("Hi", self.emit)  # must not raise
        self.assertFalse(agent.ready)
        self.assertIn("Stop Chad", self.events[-1]["text"])

    def state_agents(self, d, extra=()):
        def agent():
            reg = Registry()
            for t in list(clock.tools()) + list(extra):
                reg.add(t)
            eng = FakeEngine([])
            return Agent(eng, reg, effort="low", state_dir=d), eng
        return agent

    def test_start_saves_then_loads(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            make_agent = self.state_agents(d)
            a1, e1 = make_agent()
            a1.start()
            self.assertTrue(a1.ready)
            self.assertEqual(len(e1.saved), 1)
            self.assertTrue(e1.appended)
            a2, e2 = make_agent()
            a2.start()
            self.assertEqual(e2.appended, [])  # no prefill: the saved state was loaded
            self.assertEqual(e2.loaded, e1.saved)
            self.assertEqual(e2.marked, e1.marked)
            self.assertTrue(a2.ready)

    def test_ctx_in_state_key(self):  # a state saved at 2048 must not load into a 4096 engine
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            for ctx in (2048, 4096):
                reg = Registry()
                for t in clock.tools():
                    reg.add(t)
                Agent(FakeEngine([], ctx=ctx), reg, effort="low", state_dir=d).start()
            self.assertEqual(len(list(Path(d).glob("base-*.state"))), 2)

    def test_stale_state_falls_back(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            make_agent = self.state_agents(d)
            a1, _ = make_agent()
            a1.start()
            a2, e2 = make_agent()
            e2.load_error = "err stale"
            a2.start()
            self.assertTrue(e2.appended)  # read the system turn again
            self.assertEqual(len(e2.saved), 1)  # and saved a fresh state
            self.assertTrue(a2.ready)

    def test_other_tools_other_file(self):
        import tempfile
        extra = Tool("x_tool", "Extra.", {"type": "object", "properties": {}}, False, lambda a: {})
        with tempfile.TemporaryDirectory() as d:
            a1, e1 = self.state_agents(d)()
            a1.start()
            a2, e2 = self.state_agents(d, [extra])()
            a2.start()
            self.assertNotEqual(e1.saved, e2.saved)
            self.assertEqual(e2.loaded, [])

    def test_new_chat_restores_mark(self):
        agent, eng, _ = make([["</think>", "Hi."]])
        base = eng.marked
        agent.send("Hello", self.emit)
        self.assertGreater(eng.pos, base)
        agent.new_chat()
        self.assertEqual(eng.pos, base)
        self.assertEqual(eng.restored, 1)


if __name__ == "__main__":
    unittest.main()
