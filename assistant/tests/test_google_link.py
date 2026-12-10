import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from assistant.connectors.google_link import GoogleLink
from assistant.tools import SigninNeeded

GOOD = json.dumps({"installed": {"client_id": "cid.apps.googleusercontent.com", "client_secret": "s",
                                 "token_uri": "https://oauth2.googleapis.com/token"}}).encode()


class GoogleLinkTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.home = Path(self.dir.name)
        self.link = GoogleLink(self.home)

    def tearDown(self):
        self.dir.cleanup()

    def test_states(self):
        self.assertEqual(self.link.state(), "needs_setup")
        self.link.set_client(GOOD)
        self.assertEqual(self.link.state(), "not_connected")
        (self.home / "google_token.json").write_text(json.dumps({"access_token": "a", "refresh_token": "r",
                                                                 "expires_at": time.time() + 900}))
        self.assertEqual(self.link.state(), "connected")

    def test_set_client_rejects_bad_files(self):
        bad = [b"not json", json.dumps({"web": {"client_id": "x"}}).encode(), json.dumps({"installed": {}}).encode(),
               json.dumps([1, 2]).encode()]
        for data in bad:
            with self.assertRaises(ValueError):
                self.link.set_client(data)
        self.assertFalse((self.home / "google_client.json").exists())

    def test_set_client_saves_0600(self):
        self.link.set_client(GOOD)
        f = self.home / "google_client.json"
        self.assertEqual(json.loads(f.read_text())["installed"]["client_id"], "cid.apps.googleusercontent.com")
        if os.name != "nt":
            self.assertEqual(os.stat(f).st_mode & 0o777, 0o600)

    def test_request_without_setup_needs_signin(self):
        with self.assertRaises(SigninNeeded):
            self.link.request("GET", "https://www.googleapis.com/x")
        self.link.set_client(GOOD)
        with self.assertRaises(SigninNeeded):  # set up but not signed in
            self.link.request("GET", "https://www.googleapis.com/x")

    def test_auth_url_and_finish_use_one_sign_in(self):
        self.link.set_client(GOOD)
        url = self.link.auth_url("http://127.0.0.1:8765/oauth/callback")
        self.assertIn("client_id=cid.apps.googleusercontent.com", url)
        with self.assertRaises(ValueError):  # unknown state: the same pending sign-in object is used
            self.link.finish("code", "http://127.0.0.1:8765/oauth/callback", "forged")

    def test_disconnect_removes_token(self):
        self.link.set_client(GOOD)
        (self.home / "google_token.json").write_text("{}")
        self.link.disconnect()
        self.assertFalse((self.home / "google_token.json").exists())
        self.assertEqual(self.link.state(), "not_connected")


if __name__ == "__main__":
    unittest.main()
