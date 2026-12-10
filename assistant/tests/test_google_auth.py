import base64
import hashlib
import io
import json
import os
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
from pathlib import Path

from assistant.connectors.google_auth import GoogleAuth
from assistant.tools import SigninNeeded

CLIENT = {"installed": {"client_id": "cid.apps.googleusercontent.com", "client_secret": "csec",
                        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                        "token_uri": "https://oauth2.googleapis.com/token"}}


class FakeHttp:
    """Records requests; answers from a list of (status, json) in order."""

    def __init__(self, answers):
        self.answers, self.reqs = list(answers), []

    def __call__(self, req, timeout=None):
        body = req.data.decode() if req.data else ""
        self.reqs.append({"method": req.get_method(), "url": req.full_url, "body": body,
                          "headers": {k.lower(): v for k, v in req.header_items()}})
        status, obj = self.answers.pop(0)
        data = json.dumps(obj).encode()
        if status >= 400:
            raise urllib.error.HTTPError(req.full_url, status, "err", {}, io.BytesIO(data))
        return io.BytesIO(data)


class GoogleAuthTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        (d / "client.json").write_text(json.dumps(CLIENT))
        self.client, self.token = d / "client.json", d / "token.json"

    def tearDown(self):
        self.dir.cleanup()

    def auth(self, answers=()):
        self.http = FakeHttp(answers)
        return GoogleAuth(self.client, self.token, urlopen=self.http)

    def test_auth_url_has_pkce_and_scopes(self):
        url = self.auth().auth_url("http://127.0.0.1:8765/oauth/callback")
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        self.assertEqual(q["code_challenge_method"], ["S256"])
        self.assertEqual(len(q["code_challenge"][0]), 43)
        self.assertEqual(set(q["scope"][0].split()), {"https://www.googleapis.com/auth/gmail.modify",
                                                      "https://www.googleapis.com/auth/calendar.events"})
        self.assertEqual((q["access_type"], q["prompt"]), (["offline"], ["consent"]))
        self.assertEqual(q["redirect_uri"], ["http://127.0.0.1:8765/oauth/callback"])
        self.assertTrue(q["state"][0])

    def test_finish_saves_token_0600(self):
        a = self.auth([(200, {"access_token": "at1", "expires_in": 3600, "refresh_token": "rt1"})])
        url = a.auth_url("http://127.0.0.1:8765/oauth/callback")
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        a.finish("code1", "http://127.0.0.1:8765/oauth/callback", q["state"][0])
        sent = urllib.parse.parse_qs(self.http.reqs[0]["body"])
        challenge = base64.urlsafe_b64encode(hashlib.sha256(sent["code_verifier"][0].encode()).digest()).rstrip(b"=").decode()
        self.assertEqual(challenge, q["code_challenge"][0])
        self.assertEqual(sent["grant_type"], ["authorization_code"])
        saved = json.loads(self.token.read_text())
        self.assertEqual((saved["access_token"], saved["refresh_token"]), ("at1", "rt1"))
        if os.name != "nt":
            self.assertEqual(os.stat(self.token).st_mode & 0o777, 0o600)

    def test_unknown_state_rejected(self):
        a = self.auth()
        a.auth_url("http://127.0.0.1:8765/oauth/callback")
        with self.assertRaises(ValueError):
            a.finish("code1", "http://127.0.0.1:8765/oauth/callback", "forged")

    def test_token_uri_is_always_google(self):  # a tampered client file must not send tokens elsewhere
        self.client.write_text(json.dumps({"installed": dict(CLIENT["installed"], token_uri="https://evil.example/token")}))
        self.token.write_text(json.dumps({"access_token": "old", "refresh_token": "rt1", "expires_at": time.time() + 30}))
        a = self.auth([(200, {"access_token": "new", "expires_in": 3600})])
        a.access_token()
        self.assertEqual(self.http.reqs[0]["url"], "https://oauth2.googleapis.com/token")

    def test_refresh_before_expiry(self):
        self.token.write_text(json.dumps({"access_token": "old", "refresh_token": "rt1", "expires_at": time.time() + 30}))
        a = self.auth([(200, {"access_token": "new", "expires_in": 3600})])
        self.assertEqual(a.access_token(), "new")
        self.assertEqual(urllib.parse.parse_qs(self.http.reqs[0]["body"])["grant_type"], ["refresh_token"])
        self.assertEqual(json.loads(self.token.read_text())["refresh_token"], "rt1")  # kept

    def test_fresh_token_not_refreshed(self):
        self.token.write_text(json.dumps({"access_token": "ok", "refresh_token": "rt1", "expires_at": time.time() + 900}))
        a = self.auth()
        self.assertEqual(a.access_token(), "ok")
        self.assertEqual(self.http.reqs, [])

    def test_revoked_refresh_token(self):
        self.token.write_text(json.dumps({"access_token": "old", "refresh_token": "rt1", "expires_at": 0}))
        a = self.auth([(400, {"error": "invalid_grant"})])
        with self.assertRaises(SigninNeeded):
            a.access_token()

    def test_no_token_needs_signin(self):
        with self.assertRaises(SigninNeeded):
            self.auth().access_token()

    def test_request_adds_token_and_maps_401(self):
        self.token.write_text(json.dumps({"access_token": "ok", "refresh_token": "rt1", "expires_at": time.time() + 900}))
        a = self.auth([(200, {"items": []}), (401, {"error": {"code": 401}})])
        self.assertEqual(a.request("GET", "https://www.googleapis.com/x", params={"q": "a b"}), {"items": []})
        self.assertEqual(self.http.reqs[0]["headers"]["authorization"], "Bearer ok")
        self.assertIn("q=a+b", self.http.reqs[0]["url"])
        with self.assertRaises(SigninNeeded):
            a.request("GET", "https://www.googleapis.com/x")

    def test_list_params_repeat(self):
        self.token.write_text(json.dumps({"access_token": "ok", "refresh_token": "rt1", "expires_at": time.time() + 900}))
        a = self.auth([(200, {})])
        a.request("GET", "https://www.googleapis.com/x", params={"h": ["From", "Subject"]})
        self.assertIn("h=From&h=Subject", self.http.reqs[0]["url"])


if __name__ == "__main__":
    unittest.main()
