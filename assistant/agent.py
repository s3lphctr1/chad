"""The assistant loop: user message -> model -> tool calls (with confirmation for write actions) -> answer.

The engine keeps the whole conversation; this class only appends turns. emit(event) receives:
  {"type": "piece", "thinking": bool, "text": str}   streamed model text (tool-call text is hidden)
  {"type": "tool", "name": str, "args": dict}        a tool is running
  {"type": "confirm", "id": str, "tool": str, "preview": str}   waiting for the user's yes/no
  {"type": "done", "pos": int, "ctx": int}           the answer is complete
  {"type": "error", "text": str}
  {"type": "note", "text": str}                    something the user should know (memory summarized, restart)
Not thread-safe: the server lets one request in at a time.
"""
import hashlib
import json
import secrets
from pathlib import Path

from assistant import chatformat as cf
from assistant.engine_client import ContextFull, EngineError
from assistant.tools import SigninNeeded

IDENTITY = "You are Chad, the user's personal assistant."

SUMMARY_PROMPT = ("Summarize our conversation so far in at most 100 words, for your own memory: facts, names, ids, "
                  "what is still open.")


class Agent:
    MAX_ROUNDS = 6  # tool rounds per user message
    RESERVE = 600  # tokens kept free for the next message, tool results and the answer

    def __init__(self, engine, registry, effort="low", max_new=1024, sampling=None, restart=None, state_dir=None):
        self.engine, self.registry, self.effort, self.max_new = engine, registry, effort, max_new
        self.restart = restart  # () -> a new engine, used if the engine process dies
        self.base = 0
        self.state_dir = Path(state_dir) if state_dir else None  # saved base states (fast start)
        self.ready = False
        self.sampling = sampling or {}
        self.pending = None

    def start(self):
        """System turn with the tools, then a base point that "New chat" returns to. With a state_dir the engine
        state after the system turn is saved once and loaded on later starts (the file name hashes the system turn)."""
        segs = cf.system_segments(self.effort, self.registry.schemas(), IDENTITY)
        self.pending, self.ready = None, False
        self.engine.reset()
        path = None
        if self.state_dir:
            key = hashlib.sha256(json.dumps([self.engine.status()[1], segs]).encode()).hexdigest()[:16]
            path = self.state_dir / f"base-{key}.state"
            if path.exists():
                try:
                    self.base = self.engine.load(str(path))
                    self.ready = True
                    return
                except EngineError:  # stale or unreadable: read the system turn again
                    self.engine.reset()
        self.engine.append(segs)
        self.engine.run()
        self.base = self.engine.mark()
        if path:
            try:
                self.engine.save(str(path))
            except EngineError:
                pass  # no state file: the next start is just slower
        self.ready = True

    def new_chat(self):
        self.engine.restore()
        self.pending = None

    def send(self, text, emit):
        if self.pending:
            emit({"type": "error", "text": "Please answer the confirmation first."})
            return

        def go():
            msg = text
            pos, ctx = self.engine.status()
            if pos + self.RESERVE > ctx and pos > self.base:
                msg = self._summarize_into(text, emit)
            self.engine.append(cf.user_segments(msg) + cf.gen_prompt_segments(self.effort))
            self.engine.run()
            self._turn(emit, 0)

        self._guard(go, emit)

    def _summarize_into(self, text, emit):
        """Memory almost full: the model summarizes, the engine returns to the base point, the summary leads the message."""
        self.engine.append(cf.user_segments(SUMMARY_PROMPT) + cf.gen_prompt_segments("off"))
        self.engine.run()
        summary, _ = self.engine.generate(150, lambda p: None, **self.sampling)
        self.engine.restore()
        emit({"type": "note", "text": "Memory was nearly full, so I summarized our earlier messages."})
        return f"(Summary of our conversation so far: {summary.strip()})\n\n{text}"

    def _guard(self, fn, emit):
        try:
            fn()
        except ContextFull:
            self.engine.restore()
            self.pending = None
            emit({"type": "error", "text": "Memory is full: I started a new chat. Please send your message again."})
        except EngineError as e:
            self.pending, self.ready = None, False
            emit({"type": "error", "text": f"The engine stopped ({e}). Restarting, this takes a minute or two."})
            if self.restart:
                try:
                    self.engine.kill()  # a hung engine must not keep its memory while the new one loads
                except Exception:
                    pass
                try:
                    self.engine = self.restart()
                    self.start()
                except Exception as e2:
                    emit({"type": "error", "text": f"Chad could not restart ({e2}). Use Stop Chad, then the icon."})
                    return
                emit({"type": "note", "text": "Ready again. This is a new chat."})

    def confirm(self, confirm_id, yes, emit):
        """Runs the waiting action at most once. Raises KeyError for an unknown or already answered id."""
        p = self.pending
        if not p or p["id"] != confirm_id:
            raise KeyError(confirm_id)
        self.pending = None  # before running: a second click finds nothing
        if yes:
            emit({"type": "tool", "name": p["tool"].name, "args": p["args"]})
            result = self._call(p["tool"], p["args"])
        else:
            result = {"cancelled_by_user": True}
        p["results"].append(result)
        self._guard(lambda: self._run_calls(p["work"], p["results"], p["rounds"], emit), emit)

    # ---- internals
    def _turn(self, emit, rounds):
        answer = self._generate(emit)
        calls = cf.parse_tool_calls(answer)
        if not calls and "<tool_call>" not in answer:
            self._done(emit)
            return
        if rounds >= self.MAX_ROUNDS:
            emit({"type": "error", "text": "Stopped: too many tool steps for one message."})
            self._done(emit)
            return
        self._run_calls(calls or [None], [], rounds, emit)  # None = a malformed call

    def _run_calls(self, work, results, rounds, emit):
        while work:
            c = work.pop(0)
            if c is None:
                results.append({"error": "malformed tool call: use the exact <tool_call> format"})
                continue
            name, args = c
            tool = self.registry.get(name)
            err = self._check(tool, name, args)
            if err:
                results.append({"error": err})
                continue
            if tool.needs_confirmation:
                # the preview first: if it fails, the model gets the error and nothing waits
                preview = self._safe(lambda: tool.preview(args) if tool.preview
                                     else json.dumps(args, indent=2, ensure_ascii=False))
                if isinstance(preview, dict):
                    results.append(preview)
                    continue
                cid = secrets.token_hex(8)
                ev = {"type": "confirm", "id": cid, "tool": name, "preview": preview}
                self.pending = {"id": cid, "tool": tool, "args": args, "work": work, "results": results, "rounds": rounds,
                                "event": ev}  # event: shown again to a page that connects later
                emit(ev)
                return
            emit({"type": "tool", "name": name, "args": args})
            results.append(self._call(tool, args))
        segs = []
        for r in results:
            segs += cf.tool_segments(json.dumps(r, ensure_ascii=False))
        self.engine.append(segs + cf.gen_prompt_segments(self.effort))
        self.engine.run()
        self._turn(emit, rounds + 1)

    @staticmethod
    def _check(tool, name, args):
        if tool is None:
            return f"unknown tool: {name}"
        if not isinstance(args, dict):
            return "arguments must be named parameters"
        for k in tool.parameters.get("required", []):
            if k not in args:
                return f"missing parameter: {k}"
        return None

    @staticmethod
    def _call(tool, args):
        return Agent._safe(lambda: tool.run(args))

    @staticmethod
    def _safe(fn):
        try:
            return fn()
        except SigninNeeded:
            return {"error": "google_signin_needed", "hint": "open Connections in Chad"}
        except Exception as e:  # a failing connector must not end the chat
            return {"error": f"{type(e).__name__}: {e}"}

    def _generate(self, emit):
        """One assistant turn. Returns the text after </think> (tool calls included); closes the turn."""
        st = {"thinking": self.effort != "off", "hide": False}

        def on_piece(p):
            if st["thinking"] and p == "</think>":
                st["thinking"] = False
                return
            if "<tool_call>" in p:
                st["hide"] = True
            if not st["hide"]:
                emit({"type": "piece", "thinking": st["thinking"], "text": p})
            if "</tool_call>" in p:
                st["hide"] = False

        text, _reason = self.engine.generate(self.max_new, on_piece, **self.sampling)
        self.engine.append(cf.close_turn_segments())  # the engine stops on <|im_end|> without feeding it
        if self.effort == "off":
            return text
        return text.split("</think>", 1)[1] if "</think>" in text else ""

    def _done(self, emit):
        pos, ctx = self.engine.status()
        emit({"type": "done", "pos": pos, "ctx": ctx})
