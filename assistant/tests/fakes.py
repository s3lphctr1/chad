"""Test doubles."""


class FakeEngine:
    """Stands in for engine_client.Engine. outputs: one list of text pieces per generate() call."""

    def __init__(self, outputs, ctx=2048, fail=None):
        self.outputs, self.fail = list(outputs), fail  # fail: ('run'|'generate', exception) raised once
        self.appended = []  # every (text, special) segment, in order
        self.pos, self.ctx, self.marked, self.restored = 0, ctx, None, 0
        self.saved, self.loaded, self.load_error, self.killed = [], [], None, False

    def kill(self):
        self.killed = True

    def reset(self):
        self.pos = 0
        return 0

    def append(self, segs):
        self.appended.extend(segs)
        self.pos += sum(len(t) for t, _ in segs) // 4 + 1

    def run(self):
        self._maybe_fail("run")
        return self.pos

    def _maybe_fail(self, where):
        if self.fail and self.fail[0] == where:
            e, self.fail = self.fail[1], None
            raise e

    def generate(self, max_tokens, on_piece, **sampling):
        self._maybe_fail("generate")
        pieces = self.outputs.pop(0)
        for p in pieces:
            on_piece(p)
        self.pos += len(pieces)
        return "".join(pieces), "stop"

    def save(self, path):
        with open(path, "w") as f:  # a real (tiny) file, so the agent sees it on the next start
            f.write(str(self.pos))
        self.saved.append(path)
        return self.pos

    def load(self, path):
        from assistant.engine_client import EngineError
        if self.load_error:
            raise EngineError(self.load_error)
        with open(path) as f:
            self.pos = int(f.read())
        self.marked = self.pos
        self.loaded.append(path)
        return self.pos

    def mark(self):
        self.marked = self.pos
        return self.pos

    def restore(self):
        self.pos = self.marked
        self.restored += 1
        return self.pos

    def status(self):
        return self.pos, self.ctx

    def text(self):
        return "".join(t for t, _ in self.appended)
