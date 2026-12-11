"""Tool registry. A connector is a module with tools() -> list[Tool]."""
from dataclasses import dataclass
from typing import Callable, Optional


class SigninNeeded(Exception):
    """A connector needs the user to sign in to the service again."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON schema of the arguments
    needs_confirmation: bool  # True: the user must say yes on a card before run() is called
    run: Callable[[dict], dict]
    preview: Optional[Callable[[dict], str]] = None  # card text for confirmations
    skill: Optional[str] = None  # None: always listed; else listed only after open_skill(<skill>)

    def schema(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


class Registry:
    """Always-on tools go into the system turn; skill tools only into the chat when Chad opens their skill
    (keeps the system turn small). Every registered tool can be called, opened or not."""

    def __init__(self):
        self._tools, self._skills = {}, {}

    def add(self, tool):
        self._tools[tool.name] = tool

    def add_skill(self, name, summary):
        self._skills[name] = summary

    def get(self, name):
        if name == "open_skill" and self._skills:
            return self._open_skill()
        return self._tools.get(name)

    def schemas(self):
        out = [t.schema() for t in self._tools.values() if t.skill is None]
        return out + [self._open_skill().schema()] if self._skills else out

    def _open_skill(self):
        menu = "; ".join(f"{k}: {v}" for k, v in self._skills.items())

        def run(a):
            if a.get("name") not in self._skills:
                return {"error": "unknown skill", "skills": list(self._skills)}
            return {"skill": a["name"], "functions": [t.schema() for t in self._tools.values() if t.skill == a["name"]]}

        return Tool("open_skill", f"Load a skill's functions. Skills: {menu}.",
                    {"type": "object", "properties": {"name": {"type": "string", "enum": list(self._skills)}},
                     "required": ["name"]}, False, run)
