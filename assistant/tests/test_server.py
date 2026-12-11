import http.client
import json
import os
import threading
import time
import unittest

from assistant.server import hash_password, make_server


class FakeAgent:
    def __init__(self):
        self.pending, self.runs, self.sent, self.new = None, 0, [], 0
        self.hold = threading.Event()
        self.hold.set()

    def send(self, text, emit):
        self.hold.wait(5)
        self.sent.append(text)
        emit({"type": "piece", "thinking": False, "text": "Hello"})
        emit({"type": "done", "pos": 10, "ctx": 2048})

    def confirm(self, cid, yes, emit):
        if not self.pending or self.pending["id"] != cid:
            raise KeyError(cid)
        self.pending = None
        self.runs += 1
        emit({"type": "done", "pos": 11, "ctx": 2048})

    def new_chat(self):
        self.new += 1


class FakeGoogle:
    def __init__(self):
        self.finished, self.redirect = [], None

    def state(self):
        return "not_connected"

    def auth_url(self, redirect_uri):
        self.redirect = redirect_uri
        return "https://accounts.google.com/o/oauth2/v2/auth?state=s1"

    def finish(self, code, redirect_uri, state):
        if state != "s1":
            raise ValueError("unknown sign-in state")
        self.finished.append((code, redirect_uri))


class FakeLink:
    def __init__(self):
        self.st, self.client = "needs_setup", None

    def state(self):
        return self.st

    def set_client(self, data):
        if b"installed" not in data:
            raise ValueError("This is not a Desktop app client file.")
        self.client, self.st = data, "not_connected"

    def disconnect(self):
        self.st = "not_connected"

    def auth_url(self, redirect_uri):
        return "https://accounts.google.com/x"


class AppApiTest(unittest.TestCase):
    """The app flow: starting -> first password on the phone -> chat; connections; stop."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        self.dir = tempfile.TemporaryDirectory()
        self.pw_file = Path(self.dir.name) / "password"
        self.link, self.agent, self.stops = FakeLink(), FakeAgent(), []
        self.srv = make_server(None, "127.0.0.1", 0, None, google=self.link, pw_file=self.pw_file,
                               on_stop=lambda: self.stops.append(1))
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.cookie = None

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.dir.cleanup()

    def req(self, *a, **k):
        return ServerTest.req(self, *a, **k)

    def setup_pw(self):
        st, _, r = self.req("POST", "/api/setup", {"password": "my password"})
        self.assertEqual(st, 200)
        self.cookie = r.getheader("Set-Cookie").split(";")[0]

    def test_health_without_login(self):
        self.assertEqual(self.req("GET", "/api/health")[:2], (200, {"state": "starting", "needs_password": True}))
        self.setup_pw()
        self.srv.hub.set_agent(self.agent)
        self.assertEqual(self.req("GET", "/api/health", cookie=False)[:2], (200, {"state": "ready", "needs_password": False}))

    def test_setup_only_from_loopback(self):
        self.srv.fake_client_ip = "192.168.1.20"  # a PC on the home Wi-Fi
        self.assertEqual(self.req("POST", "/api/setup", {"password": "my password"})[0], 403)
        self.assertFalse(self.pw_file.exists())

    def test_setup_only_once(self):
        self.setup_pw()
        self.assertTrue(self.pw_file.read_text().startswith("scrypt$"))
        if os.name != "nt":
            self.assertEqual(os.stat(self.pw_file).st_mode & 0o777, 0o600)
        self.assertEqual(self.req("POST", "/api/setup", {"password": "other"})[0], 409)
        self.assertEqual(self.req("GET", "/api/me")[0], 200)  # setup logs the phone in

    def test_short_password_refused(self):
        self.assertEqual(self.req("POST", "/api/setup", {"password": "abcdefg"})[0], 400)  # 8 or more

    def test_send_while_loading_503(self):
        self.setup_pw()
        self.assertEqual(self.req("POST", "/api/send", {"text": "Hi"})[0], 503)

    def test_connections_states(self):
        self.setup_pw()
        self.assertEqual(self.req("GET", "/api/connections")[1]["google"], "needs_setup")

    def test_google_client_upload(self):
        self.setup_pw()
        st, body, _ = self.req("POST", "/api/google/client", {"web": {}})
        self.assertEqual((st, body["error"]), (400, "This is not a Desktop app client file."))
        self.assertEqual(self.req("POST", "/api/google/client", {"installed": {"client_id": "c"}})[0], 200)
        self.assertEqual(self.req("GET", "/api/connections")[1]["google"], "not_connected")

    def test_google_disconnect(self):
        self.setup_pw()
        self.link.st = "connected"
        self.assertEqual(self.req("POST", "/api/google/disconnect", {})[0], 200)
        self.assertEqual(self.link.st, "not_connected")

    def test_oauth_start_needs_setup(self):
        self.setup_pw()
        self.assertEqual(self.req("GET", "/oauth/start")[0], 409)

    def test_stop_requires_login(self):
        self.assertEqual(self.req("POST", "/api/stop", {})[0], 401)
        self.assertEqual(self.stops, [])

    def test_stop_while_busy(self):
        self.setup_pw()
        self.srv.hub.set_agent(self.agent)
        self.agent.hold.clear()
        self.assertEqual(self.req("POST", "/api/send", {"text": "long answer"})[0], 202)
        self.assertEqual(self.req("POST", "/api/stop", {})[0], 202)
        self.assertEqual(self.req("POST", "/api/stop", {})[0], 202)
        time.sleep(0.3)
        self.assertEqual(self.stops, [1])  # stopped once
        self.agent.hold.set()


class AppFilesTest(unittest.TestCase):
    setUp, tearDown = AppApiTest.setUp, AppApiTest.tearDown

    def get_raw(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request("GET", path)
        r = c.getresponse()
        out = r.status, r.getheader("Content-Type"), r.read()
        c.close()
        return out

    def test_manifest_served(self):
        st, ctype, body = self.get_raw("/manifest.webmanifest")
        self.assertEqual((st, ctype), (200, "application/manifest+json"))
        m = json.loads(body)
        self.assertEqual((m["name"], m["short_name"], m["start_url"], m["display"]), ("Chad", "Chad", "/", "standalone"))
        self.assertEqual(m["background_color"], m["theme_color"])
        self.assertEqual({i["sizes"] for i in m["icons"]}, {"192x192", "512x512"})

    def test_icons_are_png(self):
        import struct
        for n in (192, 512):
            st, ctype, body = self.get_raw(f"/icon-{n}.png")
            self.assertEqual((st, ctype), (200, "image/png"))
            self.assertEqual(body[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", body[16:24]), (n, n))

    def test_page_links_manifest(self):
        st, _, body = self.get_raw("/")
        self.assertEqual(st, 200)
        self.assertIn(b'rel="manifest" href="/manifest.webmanifest"', body)

    def test_named_chad(self):  # the user renamed the assistant: no "Galaxy" left on the screen
        body = self.get_raw("/")[2]
        self.assertIn(b"<title>Chad</title>", body)
        self.assertNotIn(b"Galaxy", body)

    def test_page_lists_notes_and_reminders(self):
        body = self.get_raw("/")[2]
        self.assertIn(b'"Notes"', body)
        self.assertIn(b'"Reminders"', body)

    def test_no_other_files(self):
        self.assertEqual(self.get_raw("/server.py")[0], 404)
        self.assertEqual(self.get_raw("/../server.py")[0], 404)


class EngineCommandTest(unittest.TestCase):
    def test_engine_command_has_ctx(self):
        from assistant.server import engine_command
        self.assertEqual(engine_command("./engine", "m.gguf", 4096), ["./engine", "--serve", "m.gguf", "-c", "4096"])


class ModuleRunsTest(unittest.TestCase):
    def test_python_m_runs_main(self):  # start.sh runs `python -m assistant.server`
        import subprocess
        import sys
        r = subprocess.run([sys.executable, "-m", "assistant.server", "--help"], capture_output=True, text=True, timeout=30)
        self.assertIn("--engine", r.stdout)


class LoadFailureTest(unittest.TestCase):
    def test_load_failure_exits_1(self):  # so start.sh's crash limit applies instead of "starting" forever
        import socket
        import subprocess
        import sys
        import tempfile
        with socket.socket() as so:
            so.bind(("127.0.0.1", 0))
            port = so.getsockname()[1]
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, HOME=d, USERPROFILE=d)
            r = subprocess.run([sys.executable, "-m", "assistant.server", "--engine", os.path.join(d, "no-engine"),
                                "--model", "x.gguf", "--host", "127.0.0.1", "--port", str(port)],
                               env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 1)
        self.assertIn("could not load", r.stdout + r.stderr)


class HubTest(unittest.TestCase):
    def test_check_runs_under_the_lock(self):  # confirm: check the card and start it with no gap for /api/new
        from assistant.server import Hub
        h, seen, ran = Hub(None, None), [], []
        self.assertIs(h.run_locked(lambda: ran.append(1), check=lambda: seen.append(h.busy.locked()) or True), True)
        time.sleep(0.2)
        self.assertEqual((seen, ran), ([True], [1]))
        self.assertIsNone(h.run_locked(lambda: ran.append(2), check=lambda: False))
        self.assertFalse(h.busy.locked())
        self.assertEqual(ran, [1])

class BuildRegistryTest(unittest.TestCase):
    def test_without_google_only_clock(self):
        import tempfile
        from pathlib import Path
        from assistant.server import build_registry
        with tempfile.TemporaryDirectory() as d:
            reg, google = build_registry(Path(d))
            self.assertEqual(google.state(), "needs_setup")
        self.assertIsNotNone(reg.get("gmail_send"))  # all tools always registered, behind open_skill
        self.assertEqual(reg.get("open_skill").run({"name": "mail"})["skill"], "mail")

    def test_with_google_client_all_tools(self):
        import tempfile
        from pathlib import Path
        from assistant.server import build_registry
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "google_client.json").write_text(json.dumps({"installed": {"client_id": "c", "client_secret": "s"}}))
            reg, google = build_registry(Path(d))
            self.assertEqual(google.state(), "not_connected")
        names = {s["function"]["name"] for s in reg.get("open_skill").run({"name": "calendar"})["functions"]}
        self.assertIn("calendar_create_event", names)
        self.assertIsNotNone(reg.get("gmail_send"))
        self.assertEqual(len(names), 4)


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.agent = FakeAgent()
        self.google = FakeGoogle()
        self.srv = make_server(self.agent, "127.0.0.1", 0, hash_password("secret pw"), google=self.google)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.cookie = None

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def req(self, method, path, body=None, cookie=True, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = dict({"Content-Type": "application/json"}, **(headers or {}))
        if cookie and self.cookie:
            headers["Cookie"] = self.cookie
        c.request(method, path, json.dumps(body) if body is not None else None, headers)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, (json.loads(data) if data and r.getheader("Content-Type", "").startswith("application/json") else data), r

    def login(self):
        st, _, r = self.req("POST", "/api/login", {"password": "secret pw"})
        self.assertEqual(st, 200)
        self.cookie = r.getheader("Set-Cookie").split(";")[0]
        self.assertIn("HttpOnly", r.getheader("Set-Cookie"))

    def events(self, n, out):
        """Read n SSE events into out (in a thread)."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", "/api/events", headers={"Cookie": self.cookie})
        r = c.getresponse()
        while len(out) < n:
            line = r.fp.readline().decode()
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
        c.close()

    def test_refresh_shows_waiting_card(self):  # a new page (refresh, or the PC) sees the card that waits
        self.login()
        ev = {"type": "confirm", "id": "c1", "tool": "gmail_send", "preview": "To: sam"}
        self.agent.pending = {"id": "c1", "event": ev}
        got = []
        self.events(1, got)
        self.assertEqual(got, [ev])

    def test_refresh_is_not_yes(self):
        self.login()
        self.agent.pending = {"id": "c1", "event": {"type": "confirm", "id": "c1"}}
        self.events(1, [])
        self.events(1, [])
        self.assertEqual(self.agent.runs, 0)
        self.assertIsNotNone(self.agent.pending)

    def test_other_origin_refused(self):  # a web page open in the phone's browser must not drive Galaxy
        self.login()
        self.assertEqual(self.req("POST", "/api/send", {"text": "hi"}, headers={"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.req("POST", "/api/send", {"text": "hi"}, headers={"Host": "evil.example:8765"})[0], 403)
        self.assertEqual(self.req("POST", "/api/send", {"text": "hi"}, headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.agent.sent, [])
        port = self.port
        self.assertEqual(self.req("POST", "/api/send", {"text": "hi"},
                                  headers={"Origin": f"http://127.0.0.1:{port}"})[0], 202)

    def test_wrong_logins_are_slow_even_in_parallel(self):
        t = time.time()
        th = [threading.Thread(target=lambda: self.req("POST", "/api/login", {"password": "nope"}, cookie=False))
              for _ in range(4)]
        for x in th:
            x.start()
        for x in th:
            x.join()
        self.assertGreaterEqual(time.time() - t, 1.9)

    def test_query_string_paths(self):
        self.assertEqual(self.req("GET", "/api/me?x=1", cookie=False)[0], 401)
        self.login()
        self.assertEqual(self.req("GET", "/api/me?x=1")[0], 200)

    def test_non_object_body_refused(self):
        self.login()
        self.assertEqual(self.req("POST", "/api/send", [1])[0], 400)
        self.assertEqual(self.req("POST", "/api/confirm", "x")[0], 400)

    def test_new_chat_error_reported(self):
        from assistant.engine_client import EngineError
        def bad():
            raise EngineError("engine stopped")
        self.agent.new_chat = bad
        self.login()
        st, body, _ = self.req("POST", "/api/new", {})
        self.assertEqual(st, 500)
        self.assertIn("engine stopped", body["error"])
        self.assertEqual(self.req("GET", "/api/me")[0], 200)  # still serving
    def test_page_served(self):
        st, body, _ = self.req("GET", "/", cookie=False)
        self.assertEqual(st, 200)
        self.assertIn(b"<html", body)

    def test_login_required(self):
        for path in ["/api/send", "/api/confirm", "/api/new"]:
            self.assertEqual(self.req("POST", path, {})[0], 401)
        self.assertEqual(self.req("GET", "/api/events")[0], 401)

    def test_wrong_password(self):
        self.assertEqual(self.req("POST", "/api/login", {"password": "nope"})[0], 401)

    def test_send_streams_events(self):
        self.login()
        got = []
        t = threading.Thread(target=self.events, args=(3, got))
        t.start()
        time.sleep(0.3)
        self.assertEqual(self.req("POST", "/api/send", {"text": "Hi"})[0], 202)
        t.join(5)
        self.assertEqual([e["type"] for e in got], ["user", "piece", "done"])
        self.assertEqual(got[0]["text"], "Hi")

    def test_second_sender_gets_busy(self):
        self.login()
        self.agent.hold.clear()
        self.assertEqual(self.req("POST", "/api/send", {"text": "one"})[0], 202)
        st, body, _ = self.req("POST", "/api/send", {"text": "two"})
        self.assertEqual((st, body), (409, {"error": "busy"}))
        self.agent.hold.set()
        time.sleep(0.3)
        self.assertEqual(self.agent.sent, ["one"])

    def test_confirm_twice_runs_once(self):
        self.login()
        self.agent.pending = {"id": "abc"}
        first = self.req("POST", "/api/confirm", {"id": "abc", "yes": True})[0]
        second = self.req("POST", "/api/confirm", {"id": "abc", "yes": True})[0]
        time.sleep(0.3)
        self.assertEqual(first, 202)
        self.assertIn(second, (404, 409))
        self.assertEqual(self.agent.runs, 1)

    def test_unknown_confirm_id(self):
        self.login()
        self.agent.pending = {"id": "abc"}
        self.assertEqual(self.req("POST", "/api/confirm", {"id": "zzz", "yes": True})[0], 404)
        self.assertEqual(self.agent.runs, 0)

    def test_refresh_is_not_yes(self):
        self.login()
        self.login()
        self.agent.pending = {"id": "abc"}
        for _ in range(2):  # open and drop the event stream, like a page refresh
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            c.request("GET", "/api/events", headers={"Cookie": self.cookie})
            c.getresponse()
            c.close()
        time.sleep(0.2)
        self.assertEqual(self.agent.runs, 0)
        self.assertEqual(self.agent.pending, {"id": "abc"})

    def test_me_tells_login_state(self):
        self.assertEqual(self.req("GET", "/api/me")[0], 401)
        self.login()
        self.assertEqual(self.req("GET", "/api/me")[0], 200)

    def test_oauth_start_requires_login(self):
        self.assertEqual(self.req("GET", "/oauth/start")[0], 401)

    def test_oauth_start_redirects_to_google(self):
        self.login()
        st, _, r = self.req("GET", "/oauth/start")
        self.assertEqual(st, 302)
        self.assertTrue(r.getheader("Location").startswith("https://accounts.google.com/"))
        self.assertEqual(self.google.redirect, f"http://127.0.0.1:{self.port}/oauth/callback")

    def test_oauth_callback_finishes(self):
        st, body, _ = self.req("GET", "/oauth/callback?code=c1&state=s1", cookie=False)
        self.assertEqual(st, 200)
        self.assertIn(b"Signed in", body)
        self.assertEqual(self.google.finished, [("c1", f"http://127.0.0.1:{self.port}/oauth/callback")])

    def test_oauth_callback_bad_state(self):
        self.assertEqual(self.req("GET", "/oauth/callback?code=c1&state=forged", cookie=False)[0], 400)
        self.assertEqual(self.google.finished, [])

    def test_only_loopback_is_loopback(self):
        from assistant.server import is_loopback
        self.assertTrue(is_loopback("127.0.0.1") and is_loopback("::1"))
        self.assertFalse(is_loopback("192.168.1.20"))

    def test_new_chat(self):
        self.login()
        self.assertEqual(self.req("POST", "/api/new", {})[0], 200)
        self.assertEqual(self.agent.new, 1)

    def test_big_body_refused(self):
        self.login()
        self.assertEqual(self.req("POST", "/api/send", {"text": "x" * 70000})[0], 413)


if __name__ == "__main__":
    unittest.main()
