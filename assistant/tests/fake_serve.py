"""Stand-in for `engine --serve` (protocol: docs/plans/2026-12-10-assistant.md, Task 3). Context = 64 tokens;
a segment costs len(bytes)//4 + 1 tokens; gen streams 'H', b'\\xc3', b'\\xa9llo' (an UTF-8 char split in two) as hex; 'junk' answers an empty line."""
import sys

inp, out = sys.stdin.buffer, sys.stdout.buffer
CTX, pos, pending, marked = 64, 0, 0, 0


def say(line, payload=b""):
    out.write(line.encode() + b"\n" + payload)
    out.flush()


say(f"ready {CTX}")
while True:
    line = inp.readline()
    if not line:
        break
    w = line.decode().split()
    if w[0] == "seg":
        payload = inp.read(int(w[2]))
        pending += len(payload) // 4 + 1
        say(f"ok {pending}")
    elif w[0] == "run":
        if pos + pending > CTX:
            pending = 0
            say("err full")
            continue
        pos, pending = pos + pending, 0
        say(f"ok {pos}")
    elif w[0] == "gen":
        for i, piece in enumerate([b"H", b"\xc3", b"\xa9llo"]):
            say(f"t {100 + i} {piece.hex()}")
        pos += 3
        say(f"done stop 3 {pos}")
    elif w[0] == "mark":
        marked = pos
        say(f"ok {pos}")
    elif w[0] == "restore":
        pos = marked
        say(f"ok {pos}")
    elif w[0] == "reset":
        pos = 0
        say("ok 0")
    elif w[0] == "status":
        say(f"ok {pos} {CTX}")
    elif w[0] == "junk":
        say("")
    elif w[0] == "quit":
        break
    else:
        say("err unknown command")
