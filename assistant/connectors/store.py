"""A JSON list in one file, private to the user (0600). A missing file is empty; a broken one is kept as <file>.bad
(so nothing is lost silently) and also reads as empty."""
import json
import os
import tempfile
from contextlib import contextmanager

try:
    import fcntl
except ImportError:  # Windows (PC tests only)
    fcntl = None
    import msvcrt


@contextmanager
def _locked(path):
    """One writer at a time across threads and processes (the Chad server and the Termux reminder job)."""
    with open(path, "a+b") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        else:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_UN)
            else:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def int_id(a):
    """The "id" argument as an int: the model sometimes sends "3" for 3. None if it is not a number."""
    try:
        return int(a.get("id"))
    except (TypeError, ValueError):
        return None


class JsonList:
    def __init__(self, path):
        self.path = path

    def load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except FileNotFoundError:
            return []
        except ValueError:
            pass
        bad, n = self.path.with_name(self.path.name + ".bad"), 1
        while bad.exists():  # never overwrite an older backup
            bad, n = self.path.with_name(f"{self.path.name}.bad{n}"), n + 1
        os.replace(self.path, bad)
        return []

    def update(self, fn):
        """Read, change and write under one lock: fn(items) returns the new list (or None for no change)."""
        self.path.parent.mkdir(mode=0o700, exist_ok=True)
        with _locked(self.path.with_name(self.path.name + ".lock")):
            new = fn(self.load())
            if new is not None:
                self.save(new)
            return new

    def save(self, items):
        self.path.parent.mkdir(mode=0o700, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".")  # unique, 0600
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)  # whole file or nothing
