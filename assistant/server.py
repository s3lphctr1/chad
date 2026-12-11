"""Chat web server: one page, a JSON API and a Server-Sent-Events stream. Standard library only.

Routes: GET / (page), POST /api/login {password} -> cookie, POST /api/send {text} (202, 409 busy),
GET /api/me (200 or 401), GET /api/events (SSE), GET /oauth/start (302 to Google), GET /oauth/callback (loopback only), POST /api/confirm {id, yes} (202, 404 unknown, 409 busy), POST /api/new.
Every /api/* route except login needs the session cookie. One request uses the agent at a time.
"""
import argparse
import hashlib
import hmac
import ipaddress
import json
import os
import queue
import secrets
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATIC = Path(__file__).with_name("static")
PAGE = STATIC / "index.html"
FILES = {"/": ("index.html", "text/html; charset=utf-8"),  # the only files served
         "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
         "/icon-192.png": ("icon-192.png", "image/png"), "/icon-512.png": ("icon-512.png", "image/png")}
MAX_BODY = 64 * 1024


def is_loopback(addr):
    return addr in ("127.0.0.1", "::1", "::ffff:127.0.0.1")


def hash_password(pw):
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1)
    return f"scrypt${salt.hex()}${h.hex()}"


def check_password(pw, stored):
    _, salt, h = stored.split("$")
    got = hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1)
    return hmac.compare_digest(got.hex(), h)


class Hub:
    """Shared state: sessions, the agent lock, and the event fan-out to every open page."""

    def __init__(self, agent, password_hash, google=None, pw_file=None, on_stop=None):
        self.agent, self.password_hash, self.google = agent, password_hash, google
        self.pw_file, self.on_stop, self.stopping = pw_file, on_stop, False
        self.sessions, self.clients = set(), []
        self.busy = threading.Lock()
        self.login_lock = threading.Lock()  # wrong passwords wait one after another, also in parallel
        self.cl_lock = threading.Lock()

    def set_agent(self, agent):
        """The agent is loaded after the server starts (the page shows "starting" until then)."""
        self.agent = agent

    def emit(self, event):
        with self.cl_lock:
            for q in self.clients:
                q.put(event)

    def run_locked(self, fn, check=None):
        """Runs fn() in a thread while holding the agent lock. False if the agent is busy; None if check(), run
        under the same lock, says no (nothing can change the agent between the check and fn)."""
        if not self.busy.acquire(blocking=False):
            return False
        try:
            if check and not check():
                self.busy.release()
                return None
        except BaseException:
            self.busy.release()
            raise

        def work():
            try:
                fn()
            except Exception as e:  # report, never kill the server
                self.emit({"type": "error", "text": f"{type(e).__name__}: {e}"})
            finally:
                self.busy.release()

        threading.Thread(target=work, daemon=True).start()
        return True


def make_handler(hub):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # no request logs (they could carry message text in paths)
            pass

        def _json(self, status, obj, headers=()):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _raw(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                self.rfile.read(n)
                self._json(413, {"error": "too big"})
                return None
            return self.rfile.read(n)

        def _body(self, raw):
            try:
                return json.loads(raw or b"{}")
            except ValueError:
                self._json(400, {"error": "bad json"})
                return None

        def _client_ip(self):
            return getattr(self.server, "fake_client_ip", None) or self.client_address[0]  # tests set fake_client_ip

        def _login(self, status, obj):
            sid = secrets.token_hex(32)
            hub.sessions.add(sid)
            return self._json(status, obj, [("Set-Cookie", f"gsid={sid}; HttpOnly; SameSite=Strict; Path=/")])

        def _authed(self):
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == "gsid" and v in hub.sessions:
                    return True
            return False

        def _html(self, status, text):
            body = ("<!DOCTYPE html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
                    "<body style='font:18px system-ui;margin:3rem'>" + text + "</body>").encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _oauth(self, path, query):
            redirect = f"http://127.0.0.1:{self.server.server_address[1]}/oauth/callback"
            if hub.google is None:
                return self._json(404, {"error": "Google is not set up"})
            if path == "/oauth/start":
                if not self._authed():
                    return self._json(401, {"error": "login"})
                if hub.google.state() == "needs_setup":
                    return self._json(409, {"error": "Add your Google client file in Connections first."})
                self.send_response(302)
                self.send_header("Location", hub.google.auth_url(redirect))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            # callback: Google sends the phone's own browser here; nobody else may finish a sign-in
            if not is_loopback(self._client_ip()):
                return self._json(403, {"error": "sign in on the phone itself"})
            q = urllib.parse.parse_qs(query)
            try:
                hub.google.finish(q.get("code", [""])[0], redirect, q.get("state", [""])[0])
            except ValueError:
                return self._html(400, "Sign-in failed: this link is old or not from this phone. Start again from the chat.")
            except Exception as e:
                return self._html(502, "Sign-in failed: " + type(e).__name__)
            self._html(200, "Signed in to Google. You can close this tab and go back to the chat.")

        def _foreign(self):
            """True for a request a web page on another site could have made (DNS rebinding, cross-site POST):
            Host must be an IP address or localhost, and a POST's Origin must be this server."""
            host = self.headers.get("Host", "")
            name = host.rsplit(":", 1)[0].strip("[]") if not host.endswith("]") else host.strip("[]")
            try:
                ipaddress.ip_address(name)
            except ValueError:
                if name != "localhost":
                    return True
            origin = self.headers.get("Origin")
            return bool(origin) and urllib.parse.urlsplit(origin).netloc != host

        def do_GET(self):
            if self._foreign():
                return self._json(403, {"error": "forbidden"})
            u = urllib.parse.urlsplit(self.path)
            if u.path in ("/oauth/start", "/oauth/callback"):
                return self._oauth(u.path, u.query)
            if u.path in FILES:
                name, ctype = FILES[u.path]
                body = (STATIC / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/api/health":
                ready = hub.agent is not None and getattr(hub.agent, "ready", True)
                return self._json(200, {"state": "ready" if ready else "starting", "needs_password": hub.password_hash is None})
            elif u.path == "/api/connections":
                if not self._authed():
                    return self._json(401, {"error": "login"})
                reg = getattr(hub.agent, "registry", None)
                return self._json(200, {"google": hub.google.state() if hub.google else "unavailable",
                                        "tools": len(reg.schemas()) if reg else 0})
            elif u.path == "/api/me":
                return self._json(200, {"ok": True}) if self._authed() else self._json(401, {"error": "login"})
            elif u.path == "/api/events":
                if not self._authed():
                    return self._json(401, {"error": "login"})
                self._events()
            else:
                self._json(404, {"error": "not found"})

        def _events(self):
            q = queue.Queue()
            with hub.cl_lock:
                hub.clients.append(q)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(b": hello\n\n")
                pending = getattr(hub.agent, "pending", None) or {}
                if pending.get("event"):  # a card that waits is shown again (refresh, or another device)
                    self.wfile.write(b"data: " + json.dumps(pending["event"]).encode() + b"\n\n")
                self.wfile.flush()
                while True:
                    try:
                        e = q.get(timeout=15)
                        self.wfile.write(b"data: " + json.dumps(e).encode() + b"\n\n")
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
            except OSError:
                pass  # the page went away; nothing else happens (a closed page is never a "yes")
            finally:
                with hub.cl_lock:
                    hub.clients.remove(q)
                self.close_connection = True

        def do_POST(self):
            raw = self._raw()
            if raw is None:
                return
            if self._foreign():
                return self._json(403, {"error": "forbidden"})
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._json(415, {"error": "use application/json"})  # plain forms cannot post here
            body = self._body(raw)
            if body is None:
                return
            if not isinstance(body, dict) and self.path != "/api/google/client":
                return self._json(400, {"error": "send a JSON object"})
            if self.path == "/api/setup":  # first start: choose the password, on the phone itself
                if hub.pw_file is None:
                    return self._json(404, {"error": "not found"})
                if not is_loopback(self._client_ip()):
                    return self._json(403, {"error": "set the password on the phone itself"})
                if hub.password_hash is not None:
                    return self._json(409, {"error": "a password is already set"})
                pw = body.get("password") if isinstance(body, dict) else None
                if not isinstance(pw, str) or len(pw) < 8:
                    return self._json(400, {"error": "use at least 8 characters"})
                h = hash_password(pw)
                fd = os.open(hub.pw_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w") as f:
                    f.write(h)
                os.chmod(hub.pw_file, 0o600)
                hub.password_hash = h
                return self._login(200, {"ok": True})
            if self.path == "/api/login":
                if hub.password_hash is None:
                    return self._json(409, {"error": "set a password first"})
                pw = body.get("password") if isinstance(body, dict) else None
                if isinstance(pw, str) and check_password(pw, hub.password_hash):
                    return self._login(200, {"ok": True})
                with hub.login_lock:  # slow down guessing, also with many guesses at once
                    time.sleep(0.5)
                return self._json(401, {"error": "wrong password"})
            if not self._authed():
                return self._json(401, {"error": "login"})
            if self.path == "/api/stop":
                if not hub.stopping and hub.on_stop:
                    hub.stopping = True
                    threading.Thread(target=hub.on_stop, daemon=True).start()
                return self._json(202, {"ok": True})
            if self.path in ("/api/google/client", "/api/google/disconnect"):
                if hub.google is None:
                    return self._json(404, {"error": "not found"})
                if self.path.endswith("disconnect"):
                    hub.google.disconnect()
                    return self._json(200, {"ok": True})
                try:
                    hub.google.set_client(raw)
                except ValueError as e:
                    return self._json(400, {"error": str(e)})
                return self._json(200, {"ok": True})
            a = hub.agent
            if a is None and self.path in ("/api/send", "/api/confirm", "/api/new"):
                return self._json(503, {"error": "Chad is starting"})
            if self.path == "/api/send":
                text = body.get("text")
                if not isinstance(text, str) or not text.strip():
                    return self._json(400, {"error": "empty"})

                def go():
                    hub.emit({"type": "user", "text": text})
                    a.send(text, hub.emit)

                return self._json(202, {"ok": True}) if hub.run_locked(go) else self._json(409, {"error": "busy"})
            if self.path == "/api/confirm":
                cid, yes = body.get("id"), body.get("yes") is True
                r = hub.run_locked(lambda: a.confirm(cid, yes, hub.emit),
                                   check=lambda: bool(a.pending) and a.pending.get("id") == cid)
                if r is None:
                    return self._json(404, {"error": "unknown or already answered"})
                return self._json(202, {"ok": True}) if r else self._json(409, {"error": "busy"})
            if self.path == "/api/new":
                if not hub.busy.acquire(blocking=False):
                    return self._json(409, {"error": "busy"})
                try:
                    a.new_chat()
                except Exception as e:  # e.g. the engine stopped: say so, keep serving
                    return self._json(500, {"error": f"{type(e).__name__}: {e}"})
                finally:
                    hub.busy.release()
                hub.emit({"type": "new"})
                return self._json(200, {"ok": True})
            self._json(404, {"error": "not found"})

    return Handler


def make_server(agent, host, port, password_hash, google=None, pw_file=None, on_stop=None):
    """agent may be None while it loads (use srv.hub.set_agent later); password_hash None = first start (setup)."""
    hub = Hub(agent, password_hash, google, pw_file, on_stop)
    srv = ThreadingHTTPServer((host, port), make_handler(hub))
    srv.daemon_threads = True
    srv.hub = hub
    return srv


def engine_command(engine, model, ctx):
    return [engine, "--serve", model, "-c", str(ctx)]


def build_registry(home):
    """All tools, always (connecting Google later needs no re-read of the system turn). Returns (Registry, GoogleLink)."""
    from assistant.connectors import clock, gcal, gmail, notes, reminders
    from assistant.connectors.google_link import GoogleLink
    from assistant.tools import Registry

    reg, google = Registry(), GoogleLink(home)
    for t in clock.tools() + notes.tools(home) + reminders.tools(home) + gcal.tools(google) + gmail.tools(google):
        reg.add(t)
    for skill in (reminders.SKILL, gmail.SKILL, gcal.SKILL):
        reg.add_skill(*skill)
    return reg, google

def main():
    ap = argparse.ArgumentParser(description="Chad assistant")
    ap.add_argument("--engine", required=True, help="path to the engine binary")
    ap.add_argument("--ctx", type=int, default=4096, help="context length (4096 passed the phone test 2026-12-10)")
    ap.add_argument("--model", required=True, help="first GGUF file")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--effort", default="low", choices=["off", "low", "high", "xhigh"])
    args = ap.parse_args()

    home = Path.home() / ".galaxy"
    home.mkdir(mode=0o700, exist_ok=True)
    pw_file = home / "password"
    pw_hash = pw_file.read_text().strip() if pw_file.exists() else None  # None: set on the page (phone only)

    from assistant.agent import Agent
    from assistant.engine_client import Engine

    reg, google = build_registry(home)

    def new_engine():
        return Engine(engine_command(args.engine, args.model, args.ctx))

    holder = {}

    def stop():
        time.sleep(0.3)  # let the 202 reach the page
        eng = getattr(holder.get("agent"), "engine", None)
        if eng:
            try:
                eng.close()
            except Exception:
                pass
        os._exit(0)  # exit 0: start.sh does not restart, its trap releases the wake lock

    srv = make_server(None, args.host, args.port, pw_hash, google=google, pw_file=pw_file, on_stop=stop)

    def load():
        try:
            agent = Agent(new_engine(), reg, effort=args.effort, restart=new_engine, state_dir=home)
            holder["agent"] = agent
            agent.start()
        except Exception as e:  # exit 1: start.sh restarts it (at most 3 times) instead of "starting" forever
            print(f"could not load the model: {type(e).__name__}: {e}", flush=True)
            os._exit(1)
        srv.hub.set_agent(agent)
        print("ready", flush=True)

    threading.Thread(target=load, daemon=True).start()

    def reminders():  # on the minute while Chad runs (the Termux job covers the time Chad is stopped)
        from datetime import datetime
        from assistant import remind
        while True:
            try:
                remind.fire_due(home, datetime.now(), remind.termux_notify)
            except Exception as e:
                print(f"reminders: {type(e).__name__}: {e}", flush=True)
            time.sleep(30)

    threading.Thread(target=reminders, daemon=True).start()
    print(f"listening: http://127.0.0.1:{args.port} (loading the model ...)", flush=True)
    srv.serve_forever()

if __name__ == "__main__":
    main()
