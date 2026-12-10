import base64
import email
import unittest

from assistant.connectors import gmail

API = "https://gmail.googleapis.com/gmail/v1/users/me"


def b64(data):
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def part(mime, data, charset="utf-8"):
    return {"mimeType": mime, "headers": [{"name": "Content-Type", "value": f"{mime}; charset={charset}"}],
            "body": {"data": b64(data), "size": len(data)}}


def message(payload, mid="m1"):
    headers = [{"name": "From", "value": "Sam <sam@example.com>"}, {"name": "To", "value": "me@example.com"},
               {"name": "Subject", "value": "Hello"}, {"name": "Date", "value": "Thu, 10 Dec 2026 09:00:00 +0100"},
               {"name": "Message-ID", "value": "<abc@mail>"}, {"name": "References", "value": "<root@mail>"}]
    return {"id": mid, "threadId": "t1", "labelIds": ["INBOX", "UNREAD"], "payload": dict(payload, headers=headers + payload.get("headers", []))}


class FakeAuth:
    def __init__(self, answers=None):
        self.answers, self.calls = answers or {}, []

    def request(self, method, url, params=None, body=None):
        self.calls.append((method, url, params, body))
        return self.answers.get((method, url), {})


def tool(auth, name):
    return {t.name: t for t in gmail.tools(auth)}[name]


class GmailTest(unittest.TestCase):
    def test_confirmation_flags(self):
        flags = {t.name: t.needs_confirmation for t in gmail.tools(FakeAuth())}
        self.assertEqual(flags, {"gmail_search": False, "gmail_read": False, "gmail_label": False, "gmail_archive": False,
                                 "gmail_draft": False, "gmail_send": True, "gmail_trash": True})

    def test_search_lines(self):
        a = FakeAuth({("GET", API + "/messages"): {"messages": [{"id": "m1"}]},
                      ("GET", API + "/messages/m1"): message({"mimeType": "text/plain"})})
        out = tool(a, "gmail_search").run({"query": "is:unread"})
        self.assertEqual(out["mails"], ["m1 | Thu, 10 Dec 2026 09:00:00 +0100 | Sam <sam@example.com> | Hello | unread"])
        self.assertEqual(a.calls[0][2], {"q": "is:unread", "maxResults": 10})

    def read(self, payload):
        a = FakeAuth({("GET", API + "/messages/m1"): message(payload)})
        return tool(a, "gmail_read").run({"id": "m1"})

    def test_plain_mail(self):
        out = self.read(part("text/plain", "Hi there,\nsee you.".encode()))
        self.assertEqual((out["subject"], out["from"], out["body"]), ("Hello", "Sam <sam@example.com>", "Hi there,\nsee you."))

    def test_huge_mail_trimmed(self):
        out = self.read(part("text/plain", ("a" * 5000).encode()))
        self.assertEqual(out["body"], "a" * 1500 + " (… 3500 more characters)")

    def test_html_only_mail(self):
        html = b"<html><style>p{color:red}</style><script>x()</script><p>Hi&nbsp;Sam,</p><p>Meeting <b>at 3</b>.<br>Bye</p></html>"
        body = self.read({"mimeType": "multipart/alternative", "parts": [part("text/html", html)]})["body"]
        self.assertNotIn("<", body)
        self.assertNotIn("color:red", body)
        self.assertNotIn("x()", body)
        self.assertIn("Hi Sam,", body)
        self.assertIn("Meeting at 3.\nBye", body)

    def test_plain_preferred_over_html(self):
        payload = {"mimeType": "multipart/alternative",
                   "parts": [part("text/html", b"<p>HTML version</p>"), part("text/plain", b"Plain version")]}
        self.assertEqual(self.read(payload)["body"], "Plain version")

    def test_bad_charset_mail(self):
        self.assertEqual(self.read(part("text/plain", "Grüße".encode("iso-8859-1"), "iso-8859-1"))["body"], "Grüße")
        body = self.read(part("text/plain", b"ok \xff end", "x-not-a-charset"))["body"]
        self.assertTrue(body.startswith("ok ") and body.endswith(" end"))

    def test_draft_rfc2822_base64url(self):
        a = FakeAuth({("POST", API + "/drafts"): {"id": "d1"}})
        out = tool(a, "gmail_draft").run({"to": "sam@example.com", "subject": "Lunch", "body": "Friday at 12?"})
        self.assertEqual(out, {"draft_id": "d1"})
        raw = a.calls[0][3]["message"]["raw"]
        msg = email.message_from_bytes(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        self.assertEqual((msg["To"], msg["Subject"]), ("sam@example.com", "Lunch"))
        self.assertEqual(msg.get_payload(decode=True).decode().strip(), "Friday at 12?")

    def test_reply_sets_threading(self):
        a = FakeAuth({("GET", API + "/messages/m1"): message({"mimeType": "text/plain"}),
                      ("POST", API + "/drafts"): {"id": "d2"}})
        tool(a, "gmail_draft").run({"to": "sam@example.com", "subject": "Re: Hello", "body": "Yes.", "reply_to_id": "m1"})
        sent = a.calls[-1][3]["message"]
        self.assertEqual(sent["threadId"], "t1")
        raw = sent["raw"]
        msg = email.message_from_bytes(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        self.assertEqual(msg["In-Reply-To"], "<abc@mail>")
        self.assertEqual(msg["References"], "<root@mail> <abc@mail>")

    def test_send_uses_drafts_send(self):
        a = FakeAuth({("POST", API + "/drafts/send"): {"id": "m9"}})
        self.assertEqual(tool(a, "gmail_send").run({"draft_id": "d1"}), {"sent": "m9"})
        self.assertEqual(a.calls[0][3], {"id": "d1"})

    def test_send_preview_shows_whole_mail(self):
        draft = {"id": "d1", "message": message(part("text/plain", b"Friday at 12?"))}
        a = FakeAuth({("GET", API + "/drafts/d1"): draft})
        p = tool(a, "gmail_send").preview({"draft_id": "d1"})
        self.assertIn("To: me@example.com", p)
        self.assertIn("Subject: Hello", p)
        self.assertIn("Friday at 12?", p)

    def test_trash_uses_messages_trash(self):
        a = FakeAuth()
        self.assertEqual(tool(a, "gmail_trash").run({"id": "m1"}), {"trashed": "m1"})
        self.assertEqual(a.calls[0][:2], ("POST", API + "/messages/m1/trash"))

    def test_label_by_name(self):
        a = FakeAuth({("GET", API + "/labels"): {"labels": [{"id": "Label_7", "name": "Receipts"}, {"id": "STARRED", "name": "STARRED"}]}})
        tool(a, "gmail_label").run({"id": "m1", "add": ["Receipts", "STARRED"], "remove": ["UNREAD"]})
        self.assertEqual(a.calls[-1][:2], ("POST", API + "/messages/m1/modify"))
        self.assertEqual(a.calls[-1][3], {"addLabelIds": ["Label_7", "STARRED"], "removeLabelIds": ["UNREAD"]})
        self.assertEqual(tool(a, "gmail_label").run({"id": "m1", "add": ["Nope"]}), {"error": "unknown label: Nope"})

    def test_label_refuses_trash_and_spam(self):  # moving to trash or spam needs a confirmation card
        system = {"labels": [{"name": n, "id": n} for n in ("INBOX", "TRASH", "SPAM", "SENT", "DRAFT")]}
        for add in (["TRASH"], ["SPAM"], ["SENT"], ["DRAFT"]):
            a = FakeAuth({("GET", f"{API}/labels"): system})
            r = tool(a, "gmail_label").run({"id": "m1", "add": add})
            self.assertIn("error", r)
            self.assertEqual([c for c in a.calls if c[0] == "POST"], [])
        a = FakeAuth({("GET", f"{API}/labels"): system})
        self.assertIn("error", tool(a, "gmail_label").run({"id": "m1", "remove": ["TRASH"]}))

    def test_send_preview_shows_cc_bcc_attachments(self):
        att = {"mimeType": "application/pdf", "filename": "invoice.pdf", "headers": [], "body": {"attachmentId": "a1", "size": 9}}
        msg = message({"mimeType": "multipart/mixed", "parts": [part("text/plain", b"Hi"), att],
                       "headers": [{"name": "Cc", "value": "kim@example.com"}, {"name": "Bcc", "value": "lee@example.com"}]})
        a = FakeAuth({("GET", f"{API}/drafts/d1"): {"message": msg}})
        p = tool(a, "gmail_send").preview({"draft_id": "d1"})
        for text in ("Cc: kim@example.com", "Bcc: lee@example.com", "invoice.pdf"):
            self.assertIn(text, p)

    def test_archive_removes_inbox(self):
        a = FakeAuth()
        tool(a, "gmail_archive").run({"id": "m1"})
        self.assertEqual(a.calls[-1][3], {"removeLabelIds": ["INBOX"]})


if __name__ == "__main__":
    unittest.main()
