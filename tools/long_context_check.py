"""Phone test for context past 2048 (plain attention, no QSA indexer). Runs on the PC, drives the phone over adb:
  1. perplexity per 512 tokens of long.txt up to 4096 tokens (engine --qwen-ppl)
  2. recall: a fact in the first sentence, ~3,800 tokens of other text, then the question (engine --serve -c 4096)
Heat guard: pauses the engine at 39 C battery, resumes at 36 C, stops it at 41 C.
Usage: python tools/long_context_check.py <adb> [ppl|recall|both]   (phone: /data/local/tmp/galaxy with model, engine, long.txt)"""
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assistant import chatformat as cf  # noqa: E402
from assistant.engine_client import Engine  # noqa: E402

ADB = sys.argv[1]
WHAT = sys.argv[2] if len(sys.argv) > 2 else "both"
D = "/data/local/tmp/galaxy"
MODEL = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
FACT = "Before we start: the code for my storage locker is 7341."
QUESTION = "What is the code for my storage locker that I told you at the very beginning? Answer with the number only."


def sh(cmd):
    return subprocess.run([ADB, "shell", cmd], capture_output=True, text=True).stdout.strip()


def temp():
    for line in sh("dumpsys battery").splitlines():
        if "temperature:" in line:
            return int(line.split(":")[1]) / 10
    return 0.0


class Guard(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.max, self.pauses, self.killed = False, 0.0, 0, False

    def run(self):
        paused = False
        while not self.stop:
            t, pid = temp(), sh("pidof engine")
            self.max = max(self.max, t)
            if pid and t >= 41:
                sh(f"kill -CONT {pid}; kill {pid}")
                self.killed = True
            elif pid and not paused and t >= 39:
                sh(f"kill -STOP {pid}")
                paused, self.pauses = True, self.pauses + 1
                print(f"  paused at {t} C", flush=True)
            elif pid and paused and t <= 36:
                sh(f"kill -CONT {pid}")
                paused = False
                print(f"  resumed at {t} C", flush=True)
            time.sleep(30)


def ppl():
    print("perplexity to 4096 tokens:", flush=True)
    sh(f"cd {D} && (nohup ./engine --qwen-ppl {MODEL} long.txt 4096 > ppl4096.log 2>&1 < /dev/null &)")
    time.sleep(5)
    while sh("pidof engine"):
        time.sleep(20)
    out = sh(f"cat {D}/ppl4096.log")
    print(out, flush=True)
    vals = [float(l.split()[-1]) for l in out.splitlines() if "perplexity" in l]
    if len(vals) >= 8:
        early, late = sum(vals[:4]) / 4, sum(vals[4:8]) / 4
        print(f"0-2048 average {early:.3f}, 2048-4096 average {late:.3f} -> "
              f"{'PASS' if late <= early * 1.10 else 'FAIL'} (pass: within +10%)", flush=True)


def recall():
    print("recall at ~3,800 tokens:", flush=True)
    filler = Path(__file__).resolve().parents[1].joinpath("SPEC.md").read_text(encoding="utf-8")
    docs = sorted(Path(__file__).resolve().parents[1].joinpath("docs", "specs").glob("*.md"))
    filler += "\n\n" + "\n\n".join(p.read_text(encoding="utf-8") for p in docs)
    text = FACT + "\n\nHere are some documents to read first.\n\n" + filler[:10000] + "\n\n" + QUESTION
    e = Engine([ADB, "shell", "-T", f"cd {D} && ./engine --serve {MODEL} -c 4096"])
    try:
        e.append(cf.user_segments(text) + cf.gen_prompt_segments("off"))
        pos = e.run()
        answer, _ = e.generate(16, lambda p: None, temp=0, top_k=1, top_p=1, presence=0, seed=1)
    finally:
        e.close(timeout=30)
        sh("pkill -x engine")  # closing adb does not always end the engine on the phone
    print(f"prompt {pos} tokens; answer: {answer.strip()!r} -> {'PASS' if '7341' in answer else 'FAIL'}", flush=True)


if __name__ == "__main__":
    g = Guard()
    g.start()
    t0 = time.time()
    if WHAT in ("ppl", "both"):
        ppl()
    if WHAT in ("recall", "both") and not g.killed:
        recall()
    g.stop = True
    print(f"done in {(time.time() - t0) / 60:.0f} min; max battery {g.max} C; pauses {g.pauses}"
          + ("; STOPPED for heat" if g.killed else ""), flush=True)
