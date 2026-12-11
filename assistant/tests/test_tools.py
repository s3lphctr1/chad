import json
import tempfile
import unittest
from pathlib import Path

from assistant import chatformat as cf
from assistant.agent import IDENTITY, Agent
from assistant.tests.fakes import FakeEngine
from assistant.tools import Registry, Tool

OBJ = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}


def registry():
    reg = Registry()
    reg.add(Tool("clock_now", "Time.", {"type": "object", "properties": {}}, False, lambda a: {"t": 1}))
    reg.add_skill("mail", "Gmail: search, read, send")
    reg.add(Tool("mail_search", "Search mail.", OBJ, False, lambda a: {"found": a["q"]}, skill="mail"))
    return reg


def names(schemas):
    return [s["function"]["name"] for s in schemas]


class ToolboxTest(unittest.TestCase):
    def test_schemas_hide_skill_tools(self):
        reg = registry()
        self.assertEqual(names(reg.schemas()), ["clock_now", "open_skill"])
        desc = reg.schemas()[1]["function"]["description"]
        self.assertIn("mail: Gmail: search, read, send", desc)

    def test_open_skill_returns_functions(self):
        r = registry().get("open_skill").run({"name": "mail"})
        self.assertEqual(r["skill"], "mail")
        self.assertEqual(names(r["functions"]), ["mail_search"])

    def test_open_unknown_skill(self):
        r = registry().get("open_skill").run({"name": "fax"})
        self.assertEqual(r, {"error": "unknown skill", "skills": ["mail"]})

    def test_no_skills_no_open_skill(self):
        reg = Registry()
        reg.add(Tool("clock_now", "Time.", {"type": "object", "properties": {}}, False, lambda a: {}))
        self.assertEqual(names(reg.schemas()), ["clock_now"])

    def test_unopened_skill_tool_still_runs(self):  # Chad guessed the tool without opening the skill: no dead end
        call = "<tool_call>\n<function=mail_search>\n<parameter=q>\nrent\n</parameter>\n</function>\n</tool_call>"
        eng = FakeEngine([["</think>", call], ["</think>", "Found it."]])
        agent = Agent(eng, registry(), effort="low")
        agent.start()
        agent.send("Find the rent mail", lambda e: None)
        self.assertIn('{"found": "rent"}', eng.text())

    def test_system_turn_small(self):  # the real registry: always-on tools + skill menu stay small
        from assistant.server import build_registry
        with tempfile.TemporaryDirectory() as d:
            reg, _ = build_registry(Path(d))
        text = "".join(t for t, _ in cf.system_segments("low", reg.schemas(), IDENTITY))
        self.assertLessEqual(len(text) / 3.5, 650, text)
        self.assertNotIn("gmail_send", text)


if __name__ == "__main__":
    unittest.main()
