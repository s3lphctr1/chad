"""Client for `engine --serve` (line protocol, see docs/plans/2026-12-10-assistant.md Task 3).
Requests: `seg <special> <n>`+bytes, `run`, `gen <max> <temp> <top_k> <top_p> <presence> <seed>`, `mark`,
`restore`, `reset`, `status`, `quit`. Replies: `ok ...`, `err <text>`, and while generating `t <id> <piece bytes as hex>`
then `done <reason> <count> <pos>`."""
import codecs
import subprocess


class EngineError(Exception):
    pass


class ContextFull(EngineError):
    pass


class Engine:
    def __init__(self, cmd, cwd=None):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=cwd)
        w = self._line().split()
        if not w or w[0] != "ready":
            raise EngineError(f"engine did not start: {' '.join(w)}")
        self.ctx = int(w[1])

    def _line(self):
        line = self.p.stdout.readline()
        if not line:
            raise EngineError("engine stopped")
        return line.decode().rstrip("\r\n")  # adb on Windows turns \n into \r\n (test path only)

    def _send(self, line, payload=b""):
        self.p.stdin.write(line.encode() + b"\n" + payload)
        self.p.stdin.flush()

    def _ok(self, line, payload=b""):
        self._send(line, payload)
        r = self._line()
        if r == "err full":
            raise ContextFull(r)
        if not r.startswith("ok"):
            raise EngineError(r or "empty reply")
        return r.split()[1:]

    def append(self, segs):
        """Queue (text, allow_special) segments; run() reads them into the model."""
        for text, special in segs:
            b = text.encode()
            self._ok(f"seg {1 if special else 0} {len(b)}", b)

    def run(self):
        return int(self._ok("run")[0])

    def generate(self, max_tokens, on_piece, temp=1.0, top_k=20, top_p=0.95, presence=0.0, seed=0):
        """Streams decoded text pieces to on_piece. Returns (text, reason) with reason 'stop' or 'length'."""
        self._send(f"gen {max_tokens} {temp} {top_k} {top_p} {presence} {seed}")
        dec, parts = codecs.getincrementaldecoder("utf-8")("replace"), []
        while True:
            w = self._line().split()
            if w and w[0] == "t":  # piece bytes as hex: safe through any line-ending translation
                piece = dec.decode(bytes.fromhex(w[2]) if len(w) > 2 else b"")
                if piece:
                    parts.append(piece)
                    on_piece(piece)
            elif w and w[0] == "done":
                tail = dec.decode(b"", final=True)
                if tail:
                    parts.append(tail)
                    on_piece(tail)
                return "".join(parts), w[1]
            else:
                raise EngineError(" ".join(w) or "empty reply")

    def save(self, path):
        return int(self._ok(f"save {path}")[0])

    def load(self, path):
        """Loads a saved state and makes it the base point. EngineError ('err stale') if it does not fit."""
        return int(self._ok(f"load {path}")[0])

    def mark(self):
        return int(self._ok("mark")[0])

    def restore(self):
        return int(self._ok("restore")[0])

    def reset(self):
        return int(self._ok("reset")[0])

    def status(self):
        r = self._ok("status")
        return int(r[0]), int(r[1])

    def kill(self):
        self.p.kill()
        self.p.wait()

    def close(self, timeout=10):
        try:
            self._send("quit")
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:  # busy (generating or reading the prompt): it does not read stdin
            self.kill()
        self.p.stdout.close()
