"""Gmail tools. Searching, reading, labels, archive and drafts are free; sending and trash need the user's yes.
Mail text reaches the model trimmed to 1500 characters; HTML-only mail is turned into plain text."""
import base64
import codecs
import re
import urllib.parse
from email.message import EmailMessage
from html.parser import HTMLParser

from assistant.tools import Tool

SKILL = ("mail", "Gmail")
API = "https://gmail.googleapis.com/gmail/v1/users/me"
MAX_BODY = 1500
SYSTEM_LABELS = {"INBOX", "UNREAD", "STARRED", "IMPORTANT"}
BLOCKED_LABELS = {"TRASH", "SPAM", "SENT", "DRAFT"}  # trash/spam need gmail_trash (user confirms); sent/draft are Gmail's own


def _q(s):
    return urllib.parse.quote(s, safe="")


def header(msg, name):
    for h in msg.get("payload", {}).get("headers", []):
        if h.get("name", "").lower() == name.lower():
            return h.get("value", "")
    return ""


def _decode(part):
    data = part.get("body", {}).get("data")
    if not data:
        return ""
    raw = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
    ctype = next((h["value"] for h in part.get("headers", []) if h.get("name", "").lower() == "content-type"), "")
    m = re.search(r'charset="?([^";\s]+)', ctype, re.I)
    charset = m.group(1) if m else "utf-8"
    try:
        codecs.lookup(charset)
    except LookupError:
        charset = "utf-8"
    return raw.decode(charset, errors="replace")


class _Text(HTMLParser):
    BLOCK = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "blockquote"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        elif tag == "br":
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def html_to_text(html):
    p = _Text()
    p.feed(html)
    p.close()
    lines = [re.sub(r"[ \t\xa0]+", " ", line).strip() for line in "".join(p.out).split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def body_text(payload):
    """Plain text of a message payload: text/plain preferred, else text/html converted."""
    plain, html = [], []

    def walk(p):
        mime = p.get("mimeType", "")
        if mime == "text/plain":
            plain.append(_decode(p))
        elif mime == "text/html":
            html.append(_decode(p))
        for sub in p.get("parts", []) or []:
            walk(sub)

    walk(payload)
    if any(t.strip() for t in plain):
        return "\n".join(plain).strip()
    return html_to_text("\n".join(html))


def trim(text):
    return text if len(text) <= MAX_BODY else text[:MAX_BODY] + f" (… {len(text) - MAX_BODY} more characters)"


def tools(auth):
    def get(mid, fmt="full"):
        p = {"format": fmt}
        if fmt == "metadata":
            p["metadataHeaders"] = ["From", "To", "Subject", "Date", "Message-ID", "References"]
        return auth.request("GET", f"{API}/messages/{_q(mid)}", params=p)

    def search(a):
        ids = auth.request("GET", f"{API}/messages", params={"q": a["query"], "maxResults": int(a.get("max", 10))})
        lines = []
        for m in ids.get("messages", []):
            msg = get(m["id"], "metadata")
            line = " | ".join([m["id"], header(msg, "Date"), header(msg, "From"), header(msg, "Subject")])
            lines.append(line + (" | unread" if "UNREAD" in msg.get("labelIds", []) else ""))
        return {"mails": lines}

    def read(a):
        msg = get(a["id"])
        return {"id": a["id"], "from": header(msg, "From"), "to": header(msg, "To"), "date": header(msg, "Date"),
                "subject": header(msg, "Subject"), "body": trim(body_text(msg.get("payload", {})))}

    def label(a):
        known = {l["name"]: l["id"] for l in auth.request("GET", f"{API}/labels").get("labels", [])}
        body = {}
        for key, field in (("add", "addLabelIds"), ("remove", "removeLabelIds")):
            ids = []
            for name in a.get(key) or []:
                if name.upper() in BLOCKED_LABELS or known.get(name) in BLOCKED_LABELS:
                    return {"error": f"label {name} is not allowed here; to delete a mail use gmail_trash"}
                if name in known:
                    ids.append(known[name])
                elif name in SYSTEM_LABELS:
                    ids.append(name)
                else:
                    return {"error": f"unknown label: {name}"}
            if ids:
                body[field] = ids
        auth.request("POST", f"{API}/messages/{_q(a['id'])}/modify", body=body)
        return {"labeled": a["id"]}

    def archive(a):
        auth.request("POST", f"{API}/messages/{_q(a['id'])}/modify", body={"removeLabelIds": ["INBOX"]})
        return {"archived": a["id"]}

    def draft(a):
        m = EmailMessage()
        m["To"], m["Subject"] = a["to"], a["subject"]
        body = {}
        if a.get("reply_to_id"):
            orig = get(a["reply_to_id"], "metadata")
            mid = header(orig, "Message-ID")
            m["In-Reply-To"] = mid
            m["References"] = (header(orig, "References") + " " + mid).strip()
            body["threadId"] = orig.get("threadId")
        m.set_content(a["body"])
        body["raw"] = base64.urlsafe_b64encode(m.as_bytes()).decode()
        r = auth.request("POST", f"{API}/drafts", body={"message": body})
        return {"draft_id": r.get("id")}

    def send(a):
        r = auth.request("POST", f"{API}/drafts/send", body={"id": a["draft_id"]})
        return {"sent": r.get("id")}

    def trash(a):
        auth.request("POST", f"{API}/messages/{_q(a['id'])}/trash")
        return {"trashed": a["id"]}

    def preview_send(a):
        msg = auth.request("GET", f"{API}/drafts/{_q(a['draft_id'])}", params={"format": "full"}).get("message", {})
        lines = ["Send this email:", f"To: {header(msg, 'To')}"]
        lines += [f"{h}: {header(msg, h)}" for h in ("Cc", "Bcc") if header(msg, h)]
        lines.append(f"Subject: {header(msg, 'Subject')}")
        files, todo = [], [msg.get("payload", {})]
        while todo:
            p = todo.pop()
            todo += p.get("parts", [])
            if p.get("filename"):
                files.append(p["filename"])
        if files:
            lines.append("Attachments: " + ", ".join(sorted(files)))
        return "\n".join(lines) + "\n\n" + body_text(msg.get("payload", {}))

    def preview_trash(a):
        msg = get(a["id"], "metadata")
        return f"Move to trash:\nFrom: {header(msg, 'From')}\nSubject: {header(msg, 'Subject')}\nDate: {header(msg, 'Date')}"

    s = {"type": "string"}
    labels = {"type": "array", "items": {"type": "string"}}

    def obj(props, req):
        return {"type": "object", "properties": props, "required": req}

    ts = [
        Tool("gmail_search", "Search mail (Gmail syntax, e.g. is:unread from:sam).",
             obj({"query": s, "max": {"type": "integer"}}, ["query"]), False, search),
        Tool("gmail_read", "Read a mail.", obj({"id": s}, ["id"]), False, read),
        Tool("gmail_label", "Add/remove labels by name.", obj({"id": s, "add": labels, "remove": labels}, ["id"]),
             False, label),
        Tool("gmail_archive", "Archive a mail.", obj({"id": s}, ["id"]), False, archive),
        Tool("gmail_draft", "Write a draft; reply_to_id for replies. Send with gmail_send.",
             obj({"to": s, "subject": s, "body": s, "reply_to_id": s}, ["to", "subject", "body"]), False, draft),
        Tool("gmail_send", "Send a draft (user confirms).", obj({"draft_id": s}, ["draft_id"]), True,
             send, preview_send),
        Tool("gmail_trash", "Trash a mail (user confirms).", obj({"id": s}, ["id"]), True, trash,
             preview_trash),
    ]
    for t in ts:
        t.skill = SKILL[0]
    return ts
