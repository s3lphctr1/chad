"""The Google connection as the Connections screen sees it: needs_setup (no client file) -> not_connected
(client file, no sign-in) -> connected (token file). Wraps GoogleAuth, which needs the client file to exist."""
import json
import os
import urllib.request

from assistant.connectors.google_auth import GoogleAuth
from assistant.tools import SigninNeeded


class GoogleLink:
    def __init__(self, home, urlopen=urllib.request.urlopen):
        self.home, self.urlopen = home, urlopen
        self.client_file, self.token_file = home / "google_client.json", home / "google_token.json"
        self._auth, self._auth_mtime = None, None

    def state(self):
        if not self.client_file.exists():
            return "needs_setup"
        return "connected" if self.token_file.exists() else "not_connected"

    def set_client(self, data):
        """Saves Google's downloaded "Desktop app" client file (0600). ValueError with a plain reason if it is not one."""
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            raise ValueError("This is not a Google client file (not JSON).")
        if not isinstance(obj, dict) or "installed" not in obj:
            raise ValueError("This is not a Desktop app client file. In Google Cloud, create an OAuth client of type "
                             "'Desktop app' and download its JSON.")
        if not isinstance(obj["installed"], dict) or not obj["installed"].get("client_id"):
            raise ValueError("The client file has no client_id.")
        self.home.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(self.client_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(obj))
        os.chmod(self.client_file, 0o600)
        self._auth = None  # a new client means a new sign-in

    def _get(self):
        if not self.client_file.exists():
            raise SigninNeeded("Google is not set up")
        mtime = self.client_file.stat().st_mtime
        if self._auth is None or mtime != self._auth_mtime:
            self._auth, self._auth_mtime = GoogleAuth(self.client_file, self.token_file, urlopen=self.urlopen), mtime
        return self._auth

    def auth_url(self, redirect_uri):
        return self._get().auth_url(redirect_uri)

    def finish(self, code, redirect_uri, state):
        self._get().finish(code, redirect_uri, state)

    def request(self, method, url, params=None, body=None):
        return self._get().request(method, url, params=params, body=body)

    def disconnect(self):
        try:
            os.remove(self.token_file)
        except FileNotFoundError:
            pass
