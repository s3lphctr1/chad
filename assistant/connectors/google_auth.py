"""Google sign-in for the user's own "Desktop app" OAuth client: PKCE, loopback redirect, offline refresh token.
Tokens are stored only on the phone, in a 0600 file. Standard library only."""
import base64
import hashlib
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request

from assistant.tools import SigninNeeded

SCOPES = ["https://www.googleapis.com/auth/gmail.modify", "https://www.googleapis.com/auth/calendar.events"]
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"


class GoogleAuth:
    def __init__(self, client_file, token_file, urlopen=urllib.request.urlopen):
        with open(client_file, encoding="utf-8") as f:
            c = json.loads(f.read())
        c = c.get("installed") or c.get("web") or c
        self.client_id, self.client_secret = c["client_id"], c.get("client_secret", "")
        self.token_uri = "https://oauth2.googleapis.com/token"  # never from the file: tokens go only to Google
        self.token_file, self.urlopen = token_file, urlopen
        self._pending = {}  # state -> PKCE verifier

    # ---- sign-in
    def auth_url(self, redirect_uri):
        state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(64)
        self._pending[state] = verifier
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        q = {"client_id": self.client_id, "redirect_uri": redirect_uri, "response_type": "code",
             "scope": " ".join(SCOPES), "code_challenge": challenge, "code_challenge_method": "S256",
             "access_type": "offline", "prompt": "consent", "state": state}
        return AUTH_URL + "?" + urllib.parse.urlencode(q)

    def finish(self, code, redirect_uri, state):
        verifier = self._pending.pop(state, None)
        if verifier is None:
            raise ValueError("unknown sign-in state")
        tok = self._post_token({"code": code, "client_id": self.client_id, "client_secret": self.client_secret,
                                "redirect_uri": redirect_uri, "grant_type": "authorization_code",
                                "code_verifier": verifier})
        self._save({"access_token": tok["access_token"], "refresh_token": tok.get("refresh_token", ""),
                    "expires_at": time.time() + int(tok.get("expires_in", 0))})

    def signed_in(self):
        return os.path.exists(self.token_file)

    # ---- tokens
    def access_token(self):
        try:
            with open(self.token_file, encoding="utf-8") as f:
                t = json.loads(f.read())
        except (OSError, ValueError):
            raise SigninNeeded("not signed in")
        if t.get("expires_at", 0) - time.time() > 60:
            return t["access_token"]
        if not t.get("refresh_token"):
            raise SigninNeeded("no refresh token")
        try:
            tok = self._post_token({"refresh_token": t["refresh_token"], "client_id": self.client_id,
                                    "client_secret": self.client_secret, "grant_type": "refresh_token"})
        except urllib.error.HTTPError as e:
            e.close()
            if e.code in (400, 401):  # invalid_grant: revoked or expired
                raise SigninNeeded("sign in again")
            raise
        t.update(access_token=tok["access_token"], expires_at=time.time() + int(tok.get("expires_in", 0)))
        if tok.get("refresh_token"):
            t["refresh_token"] = tok["refresh_token"]
        self._save(t)
        return t["access_token"]

    def request(self, method, url, params=None, body=None):
        """Calls a Google REST API with the user's token. 401 -> SigninNeeded. Returns the JSON reply ({} if empty)."""
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params, doseq=True)
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", "Bearer " + self.access_token())
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with self.urlopen(req, timeout=30) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            detail = e.read()[:300].decode(errors="replace")
            e.close()
            if e.code == 401:
                raise SigninNeeded("sign in again")
            raise RuntimeError(f"Google API error {e.code}: {detail}")
        return json.loads(raw) if raw else {}

    # ---- helpers
    def _post_token(self, fields):
        req = urllib.request.Request(self.token_uri, data=urllib.parse.urlencode(fields).encode(), method="POST")
        req.add_header("Content-Type", "application/x-www-form-urlencoded")
        with self.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def _save(self, t):
        fd = os.open(self.token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(t))
        os.chmod(self.token_file, 0o600)
