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

    def schema(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


class Registry:
    def __init__(self):
        self._tools = {}

    def add(self, tool):
        self._tools[tool.name] = tool

    def get(self, name):
        return self._tools.get(name)

    def schemas(self):
        return [t.schema() for t in self._tools.values()]
