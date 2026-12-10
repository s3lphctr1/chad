"""Runs launch.sh with sh (Git Bash on the PC, Termux on the phone) against a fake Galaxy (python -m http.server)."""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SH = shutil.which("sh") or next((p for p in (r"D:\Git\usr\bin\sh.exe", r"C:\Program Files\Git\usr\bin\sh.exe")
                                 if os.path.exists(p)), None)
LAUNCH = Path(__file__).resolve().parents[1] / "launch.sh"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(SH, "no sh")
class LauncherTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.d = Path(self.dir.name)
        (self.d / "web" / "api").mkdir(parents=True)
        (self.d / "web" / "api" / "health").write_text('{"state": "starting"}')
        self.port = free_port()
        self.servers = []
        py = Path(sys.executable).as_posix()
        # fake "start Galaxy": count the call, then serve the fake health after a second
        (self.d / "start.sh").write_text(
            f'echo x >> "{self.d.as_posix()}/starts"\n'
            f'(sleep 1; cd "{(self.d / "web").as_posix()}" && exec timeout 25 "{py}" -m http.server {self.port} --bind 127.0.0.1)'  # stops by itself
            f' > /dev/null 2>&1 &\necho $! > "{self.d.as_posix()}/pid"\n')
        (self.d / "open.sh").write_text(f'echo "$1" >> "{self.d.as_posix()}/opened"\n')
        self.env = dict(os.environ, HOME=self.d.as_posix(), GALAXY_URL=f"http://127.0.0.1:{self.port}",
                        GALAXY_START=f"sh {self.d.as_posix()}/start.sh", GALAXY_OPEN=f"sh {self.d.as_posix()}/open.sh",  # no spaces in temp paths
                        GALAXY_PY=py, GALAXY_WAIT="20")
        self.env["PATH"] = os.path.dirname(SH) + os.pathsep + self.env.get("PATH", "")  # sh, mkdir, sleep ...

    def tearDown(self):
        for p in self.servers:
            p.kill()
            p.wait()
        pid = self.d / "pid"
        if pid.exists():  # the fake server started by start.sh (Git Bash pid -> kill through sh)
            subprocess.run([SH, "-c", f"kill $(cat '{pid.as_posix()}') 2>/dev/null"], capture_output=True)
        time.sleep(0.2)
        self.dir.cleanup()

    def launch(self):
        p = subprocess.Popen([SH, LAUNCH.as_posix()], env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.addCleanup(p.stdout.close)
        return p

    def lines(self, name):
        f = self.d / name
        return f.read_text().split() if f.exists() else []

    def test_launcher_opens_running_galaxy(self):
        self.servers.append(subprocess.Popen([sys.executable, "-m", "http.server", str(self.port), "--bind", "127.0.0.1"],
                                             cwd=self.d / "web", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        time.sleep(1)
        self.assertEqual(self.launch().wait(30), 0)
        self.assertEqual(self.lines("starts"), [])
        self.assertEqual(self.lines("opened"), [f"http://127.0.0.1:{self.port}/"])

    def test_launcher_starts_and_waits(self):
        self.assertEqual(self.launch().wait(30), 0)
        self.assertEqual(self.lines("starts"), ["x"])
        self.assertEqual(self.lines("opened"), [f"http://127.0.0.1:{self.port}/"])
        self.assertFalse((self.d / ".galaxy" / "launch.lock").exists())

    def test_launcher_single_instance(self):
        a, b = self.launch(), self.launch()
        self.assertEqual((a.wait(30), b.wait(30)), (0, 0))
        self.assertEqual(self.lines("starts"), ["x"])  # started once
        self.assertEqual(len(self.lines("opened")), 2)  # both taps open the page

    def test_launcher_ignores_stale_lock(self):  # a launcher that Android killed left its lock
        lock = self.d / ".galaxy" / "launch.lock"
        lock.mkdir(parents=True)
        (lock / "pid").write_text("999999\n")
        self.assertEqual(self.launch().wait(30), 0)
        self.assertEqual(self.lines("starts"), ["x"])

    def test_launcher_keeps_fresh_lock_without_pid(self):  # another tap made it a moment ago, pid not written yet
        (self.d / ".galaxy" / "launch.lock").mkdir(parents=True)
        self.env["GALAXY_WAIT"] = "2"
        self.assertEqual(self.launch().wait(30), 1)
        self.assertEqual(self.lines("starts"), [])

    def test_launcher_gives_up(self):
        self.env["GALAXY_START"] = "true"  # never comes up
        self.env["GALAXY_WAIT"] = "2"
        p = self.launch()
        self.assertEqual(p.wait(30), 1)
        self.assertIn(b"did not start", p.stdout.read())
        self.assertEqual(self.lines("opened"), [])
        self.assertFalse((self.d / ".galaxy" / "launch.lock").exists())


if __name__ == "__main__":
    unittest.main()
