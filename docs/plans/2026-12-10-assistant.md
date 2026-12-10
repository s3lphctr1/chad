# Galaxy Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** A personal assistant on the user's phone (own C engine + Qwen4-35B-A3B) that manages Gmail and Google
Calendar and is used through a chat web page on the phone and the PC.

**Architecture:** Everything runs on the phone in Termux. The C engine gets a `--serve` mode (length-prefixed
line protocol on stdin/stdout). A Python 3 standard-library service runs the engine as a child process, builds
Qwen4's chat/tool format with Qwen's official `encoding_qwen4.py`, runs the tool loop with confirmation for
write actions, talks to Google's REST APIs, and serves one HTML chat page on localhost and home Wi-Fi.

**Tech Stack:** C (NDK clang, aarch64-linux-android29) for `engine.c`; Python 3 stdlib only (`http.server`,
`urllib`, `json`, `unittest`, `subprocess`, `threading`) for `assistant/`; plain HTML/JS for the page; Termux,
Termux:Widget, Termux:API (wake lock) on the phone.

**Spec:** `docs/specs/2026-12-10-assistant-design.md` (approved). Engine background: `SPEC.md`.

## Global Constraints
- Never send, trash, create or change anything without the user's yes on a confirmation card for that exact
  action. A page refresh, timeout, closed tab or second click never counts as yes. Reading, searching,
  summarizing and drafting need no confirmation.
- Emails, calendar data and Google tokens go nowhere except Google. Logs never contain mail bodies or tokens.
- Chat page: localhost + home Wi-Fi only, password login, session cookie. No port forwarding, no relay.
- Google OAuth: user's own "Desktop app" client, app status "In production" (unverified, personal), PKCE,
  loopback redirect `http://127.0.0.1:<port>/oauth/callback`. Scopes: `https://www.googleapis.com/auth/gmail.modify`,
  `https://www.googleapis.com/auth/calendar.events`. Token file mode 0600.
- Python: standard library only. The C engine is the only inference code.
- Reasoning effort default `low`. Sampling defaults temp 1.0, top_k 20, top_p 0.95 (`SPEC.md`).
- Context 2048 tokens (no QSA indexer). Mail list = one line per mail; a mail body is cut to 1500 characters
  plus `(… N more characters)`.
- On demand: started from a Termux:Widget shortcut, holds a wake lock while running, stops on close.
- Phone tests: check `dumpsys battery` temperature first; do not run above 40.0 °C.
- `E:\Galaxy` is not a git repository; there are no commit steps. Each task ends with its tests passing.

## Change from the spec (told to the user)
The spec's context section starts every request from system + tools + a rolling summary. Prompt reading runs at
~6 tokens/s, so re-reading the tools block (~400-600 tokens) per request would cost over a minute. Instead the
conversation is kept (append-only), the engine saves a base point after the system + tools turn (Task 2), "New chat"
returns there instantly, and a summary is made only when the 2048-token context is about to fill (Task 11).

## Review Focus
1. **Malformed tool call** (no `</tool_call>`, unknown tool, bad parameter): nothing runs; the model gets a tool
   result `{"error": ...}` and the chat goes on. → Task 5 `test_malformed_call_runs_nothing`.
2. **Confirmation clicked twice, from phone and PC, or after a refresh:** the action runs at most once; an old
   or unknown confirmation id is rejected. → Task 6 `test_confirm_twice_runs_once`, `test_unknown_confirm_id`.
3. **Expired or revoked Google token:** the user sees "sign in again" with a link; no partial action; the model
   gets `{"error": "google_signin_needed"}`. → Task 8 `test_revoked_refresh_token`.
4. **Phone and PC send at the same time:** the engine serves one request at a time; the second client gets
   "busy, try again" and its message is not lost from its own page. → Task 6 `test_second_sender_gets_busy`.
5. **Huge, HTML-only or badly encoded mail:** the model sees readable trimmed text within the 1500-character
   cap; nothing crashes. → Task 10 `test_html_only_mail`, `test_bad_charset_mail`, `test_huge_mail_trimmed`.

---

## File map
- Modify `engine.c`: base snapshot (`qwen_mark`, `qwen_restore_mark`), `--serve` mode.
- Create `assistant/chatformat.py`: Qwen4 turns as segments; tool-call parsing. Uses `qwen4/encoding_qwen4.py`
  (copied to `assistant/encoding_qwen4.py`, unchanged, Apache-2.0).
- Create `assistant/engine_client.py`: talks to `engine --serve`.
- Create `assistant/tools.py`: tool registry.
- Create `assistant/agent.py`: conversation + tool loop + confirmations + context limit.
- Create `assistant/server.py`: HTTP server, login, API, OAuth endpoints.
- Create `assistant/static/index.html`: chat page.
- Create `assistant/connectors/clock.py`, `google_auth.py`, `gcal.py`, `gmail.py`.
- Create `assistant/tests/test_*.py` (stdlib `unittest`, run on the PC with `python -m unittest`).
- Create `assistant/start.sh`, `assistant/shortcut-galaxy.sh` (Termux).

---

### Task 1: Termux on the phone (M0)

**Files:** Create `assistant/start.sh` (first version: runs the engine self-test only).

**Interfaces:** Produces the phone paths used by all later tasks: `$GALAXY=$HOME/galaxy` holding `engine`,
`libgalaxy_skel.so`, `head1.gguf`, and the model (`Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`) or
symlinks to it.

- [ ] **Step 1 (user):** install Termux, Termux:Widget and Termux:API from F-Droid (Auto Blocker must be off for
      sideloading; turn it back on afterwards). Run `pkg install python termux-api` and `termux-setup-storage`.
- [ ] **Step 2: Access test.** In Termux: `head -c 4 /data/local/tmp/galaxy/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`.
      Expected: `GGUF` → symlink both model files into `$GALAXY`. Permission denied → copy via shared storage:
      `adb shell mv` the files to `/sdcard/Download/galaxy/`, then in Termux `mv` them into `$GALAXY`
      (same filesystem: instant if allowed, else a copy) and check sha256 against `qwen4/sha256.txt`.
- [ ] **Step 3:** copy `engine`, `head1.gguf` into `$GALAXY`; run `./engine --selftest-qwen head1.gguf` and
      `./engine --qwen <first.gguf> -n 16`. Expected: `selftest-qwen OK`; "Paris"; speed within 10 % of the adb
      run (4.5-5.5 tok/s).

### Task 2: Engine base snapshot (M1)

**Files:** Modify `engine.c` (next to `qwen_restore`).

**Interfaces:**
- Produces: `static void qwen_mark(Qwen *q, int pos);` saves DeltaNet conv/S, PLE state and `p1/p2` of every
  layer plus `pos` into `q->mark_*` (allocated on first use). `static int qwen_restore_mark(Qwen *q);` copies
  them back and returns the saved `pos`. KV caches need no copy (positions below `pos` are never rewritten).

- [ ] **Step 1: Write the failing test** `--qwen-marktest <first.gguf>`: run tokens 760 6511 314 (prefix), `qwen_mark`,
      run 9338 369 and keep the logits; run 11751 13 (garbage); `qwen_restore_mark`; run 9338 369 again.
      Assert both logit vectors are equal bit for bit; print `marktest OK`.
- [ ] **Step 2:** build, run on the phone. Expected: link error / FAIL.
- [ ] **Step 3:** implement `qwen_mark`, `qwen_restore_mark`.
- [ ] **Step 4:** run. Expected: `marktest OK`; `--selftest-qwen` still OK.

### Task 3: Engine `--serve` mode (M1)

**Files:** Modify `engine.c`; Test `assistant/tests/serve_session.txt` + `assistant/tests/test_engine_serve.py`.

**Interfaces:** Produces the protocol (all lines end with `\n`; `<n>` = byte count of the payload that follows):
- in `seg <special 0|1> <n>` + payload → tokenize (`qtok_encode` with that `allow_special`), append to pending.
  Reply `ok <pending>`.
- in `run` → prefill pending in batches of QB. Reply `ok <pos>`.
- in `gen <max> <temp> <top_k> <top_p> <presence> <seed>` → generate with `sample_qwen`; per token reply
  `t <id> <n>` + piece bytes; stop at `<|im_end|>` (248046) or 248044 (not fed) or `max`. Reply
  `done <stop|length> <count> <pos>`.
- in `mark` / `restore` / `reset` / `status` → `ok <pos>` (`status`: `ok <pos> <ctx>`).
- Errors: `err <text>`; context would overflow → `err full`. Startup prints `ready <ctx>` after loading.

- [ ] **Step 1: Write the failing test** `test_engine_serve.py::test_session` (runs on the phone via
      `python -m unittest` in Termux; skips on the PC when `$GALAXY` is missing): start `engine --serve`, send
      `seg 1` `<|im_start|>user\n`, `seg 0` `What is the capital of France? One word.`, `seg 1`
      `<|im_end|>\n<|im_start|>assistant\n<think></think>`, `run`, `gen 8 0 1 1 0 1`. Assert the joined pieces
      contain `Paris` and the last line starts with `done`. Then `mark`, `gen 4 ...`, `restore` → assert the
      `ok <pos>` equals the pos after `mark`. Assert `seg 0 3` + `abc` then `bogus` → `err`.
- [ ] **Step 2:** run → FAIL (unknown option `--serve`).
- [ ] **Step 3:** implement `static int serve_main(int argc, char **argv)` (options `-c ctx`, default 2048); 4 CPU
      threads default stays.
- [ ] **Step 4:** run on the phone → PASS.

### Task 4: Chat format + tool-call parsing (M1)

**Files:** Create `assistant/chatformat.py`, copy `qwen4/encoding_qwen4.py` → `assistant/encoding_qwen4.py`;
Test `assistant/tests/test_chatformat.py`.

**Interfaces:**
- `Seg = tuple[str, bool]` (text, allow_special).
- `system_segments(effort: str, tools: list[dict]) -> list[Seg]` — the system turn with the tools block.
- `user_segments(text: str) -> list[Seg]`; `tool_segments(result_json: str) -> list[Seg]`;
  `gen_prompt_segments(effort: str) -> list[Seg]`; `close_turn_segments() -> list[Seg]` (`<|im_end|>`, `\n`).
- `parse_tool_calls(text: str) -> list[tuple[str, dict]]` and `strip_tool_calls(text: str) -> str`, using the
  official `_TOOLCALL_RE` / `_parse_parameters`.

- [ ] **Step 1: Write the failing tests:** `test_matches_official`: for messages
      `[user "Plan lunch", assistant (reasoning "r", content "ok", tool_calls [clock_now {}]), tool "{\"time\": \"12:00\"}"]`,
      tools `[clock_now]`, effort `low`, `add_generation_prompt=True`: the concatenation
      `system_segments + user_segments + gen_prompt + "r</think>ok" assistant body + tool-call segments + close + tool_segments + gen_prompt`
      merged into (text, flag) runs equals `Qwen4ChatEncoder(None).encode(...)` merged the same way.
      `test_parse_two_calls`: two `<tool_call>` blocks → two (name, args) with JSON values decoded
      (`{"max": 5}` → int 5, `"hi"` → str). `test_unclosed_call_not_parsed`: text without `</tool_call>` → `[]`.
- [ ] **Step 2:** `python -m unittest assistant.tests.test_chatformat` → FAIL (no module).
- [ ] **Step 3:** implement with the encoder's `_render_system` / `_render_user` / `_render_tool` /
      `_tool_call_segments` (pinned copy, so private methods are acceptable).
- [ ] **Step 4:** run → PASS.

### Task 5: Tools registry, clock tool, agent loop (M2)

**Files:** Create `assistant/tools.py`, `assistant/connectors/clock.py`, `assistant/agent.py`,
`assistant/engine_client.py`; Test `assistant/tests/test_agent.py` (uses `FakeEngine`).

**Interfaces:**
- `Tool(name: str, description: str, parameters: dict, needs_confirmation: bool, run: Callable[[dict], dict],
  preview: Callable[[dict], str] | None)`; `Registry.add(tool)`, `.schemas() -> list[dict]` (official
  `{"type": "function", "function": {...}}` shape), `.get(name) -> Tool | None`.
- `clock.tools() -> list[Tool]`: `clock_now` → `{"iso": "...", "weekday": "..."}` (phone local time).
- `Engine(path_or_cmd)`: `append(segs)`, `run() -> int`, `generate(max_tokens, on_piece) -> (text, reason)`,
  `mark()`, `restore() -> int`, `status() -> (pos, ctx)`; `FakeEngine` (tests) replays scripted outputs.
- `Agent(engine, registry, effort="low")`: `start()` (system turn, `mark`), `send(text, emit) -> None`,
  `confirm(confirm_id: str, yes: bool, emit) -> None`, `new_chat()`. `emit(event: dict)` events:
  `{"type": "piece", "thinking": bool, "text"}`, `{"type": "tool", "name", "args"}`,
  `{"type": "confirm", "id", "tool", "preview"}`, `{"type": "done", "pos", "ctx"}`, `{"type": "error", "text"}`.
- Loop: generate → parse tool calls → for each: unknown/invalid → tool result `{"error": ...}`;
  `needs_confirmation` → emit `confirm`, stop and wait; else run → tool result → generate again; at most
  6 tool rounds per user message.

- [ ] **Step 1: Write the failing tests:** `test_plain_answer`, `test_tool_round_trip` (clock_now then answer;
      engine received the tool turn text), `test_confirm_needed_waits` (no `run` call until `confirm(id, True)`),
      `test_confirm_no_sends_cancel` (tool result `{"cancelled_by_user": true}`), `test_malformed_call_runs_nothing`
      (Review Focus 1), `test_tool_round_limit` (7th round → error event), `test_new_chat_restores_mark`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.

### Task 6: Server + chat page (M2)

**Files:** Create `assistant/server.py`, `assistant/static/index.html`; Test `assistant/tests/test_server.py`
(real `ThreadingHTTPServer` on a free port, fake agent).

**Interfaces:** `make_server(agent, host: str, port: int, password: str) -> ThreadingHTTPServer`. Routes:
`GET /` page; `POST /api/login {"password"}` → cookie `gsid` (random 32 bytes, HttpOnly, SameSite=Strict);
`POST /api/send {"text"}` → 202 or 409 `{"error": "busy"}`; `GET /api/events` → Server-Sent Events of agent
events; `POST /api/confirm {"id", "yes"}`; `POST /api/new`; all `/api/*` except login need the cookie (401).
Password: set on first start, stored hashed (`hashlib.scrypt`) in `~/.galaxy/password` mode 0600.

- [ ] **Step 1: Write the failing tests:** `test_login_required`, `test_wrong_password`, `test_send_streams_events`,
      `test_confirm_twice_runs_once`, `test_unknown_confirm_id` (Review Focus 2),
      `test_second_sender_gets_busy` (Review Focus 4), `test_refresh_is_not_yes` (reconnecting `/api/events` does
      not confirm).
- [ ] **Step 2:** run → FAIL. **Step 3:** implement; page: message list, collapsible thinking, confirmation
      cards with the full preview and [Yes] [No], "New chat", status line (tok/s, context used).
- [ ] **Step 4:** run → PASS.

### Task 7: On the phone end to end (M2)

**Files:** Modify `assistant/start.sh`; Create `assistant/shortcut-galaxy.sh` (→ `~/.shortcuts/` in Termux).

- [ ] **Step 1:** `start.sh`: `termux-wake-lock`; start `server.py --host 0.0.0.0 --port 8765`; on exit
      `termux-wake-unlock`. The shortcut opens a Termux session running it.
- [ ] **Step 2 (check):** phone browser `http://127.0.0.1:8765` → login → "What time is it?" → answer uses
      `clock_now`. PC browser `http://<phone-wifi-ip>:8765` → same chat. Expected: both work, wrong password
      refused, phone ≤ 40 °C.

### Task 8: Google sign-in (M3)

**Files:** Create `assistant/connectors/google_auth.py`; Test `assistant/tests/test_google_auth.py` (fake HTTP via an
injected `urlopen`).

**Interfaces:** `GoogleAuth(client_file: Path, token_file: Path, urlopen=urllib.request.urlopen)`:
`auth_url(redirect_uri) -> str` (PKCE S256, `access_type=offline`, `prompt=consent`, the two scopes),
`finish(code, redirect_uri)`, `access_token() -> str` (refreshes when < 60 s left), raises
`SigninNeeded` on `invalid_grant`. Server routes `GET /oauth/start`, `GET /oauth/callback` (loopback only).

- [ ] **Step 1: Write the failing tests:** `test_auth_url_has_pkce_and_scopes`, `test_finish_saves_token_0600`,
      `test_refresh_before_expiry`, `test_revoked_refresh_token` (Review Focus 3).
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5 (user, guided):** create a Google Cloud project, enable Gmail API and Calendar API, OAuth consent
      screen "External", add the two scopes, publish **In production**, create an OAuth client "Desktop app",
      download the JSON to the phone (`~/.galaxy/google_client.json`). Sign in once on the phone.

### Task 9: Calendar tools (M3)

**Files:** Create `assistant/connectors/gcal.py`; Test `assistant/tests/test_gcal.py`.

**Interfaces:** `gcal.tools(auth) -> list[Tool]`: `calendar_list_events{start, end, query?}` (free; one line per
event: id, start, end, title, location), `calendar_create_event{title, start, end, location?, description?}`,
`calendar_update_event{id, …changed fields}`, `calendar_delete_event{id}` (all three need confirmation; preview =
full event text). Times ISO 8601 with the phone's time zone.

- [ ] **Step 1: Write the failing tests:** list formatting, create body sent to `events.insert`, update uses
      `events.patch`, delete uses `events.delete`, preview text, HTTP 401 → `SigninNeeded` → `{"error":
      "google_signin_needed"}`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5 (phone check):** "What is on my calendar tomorrow?"; "Add lunch with Sam Friday 12-13" → card →
      Yes → event exists in Google Calendar; No → nothing created.

### Task 10: Gmail tools (M4)

**Files:** Create `assistant/connectors/gmail.py`; Test `assistant/tests/test_gmail.py`.

**Interfaces:** `gmail.tools(auth) -> list[Tool]`: `gmail_search{query, max?=10}` (free; line per mail: id, date,
from, subject), `gmail_read{id}` (free; text body ≤ 1500 chars + `(… N more characters)`; HTML-only mails
converted to text; undecodable bytes replaced), `gmail_label{id, add?, remove?}` (free: reversible; label names),
`gmail_draft{to, subject, body, reply_to_id?}` (free; creates a
Gmail draft), `gmail_send{draft_id}` and `gmail_trash{id}` (confirmation; preview = full mail),
`gmail_archive{id}` (free: reversible — Claude's call, see spec "Left to the builder").

- [ ] **Step 1: Write the failing tests:** search lines, `test_huge_mail_trimmed`, `test_html_only_mail`,
      `test_bad_charset_mail` (Review Focus 5), draft creates `drafts.create` with RFC 2822 + base64url, reply
      sets `In-Reply-To`/`References`/`threadId`, send uses `drafts.send`, trash uses `messages.trash`,
      label uses `messages.modify` with label ids looked up by name.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5 (phone check):** "Summarize my unread mail"; "Reply to the last mail from X saying …" → draft →
      card → Yes → sent (check in Gmail); No → draft stays, nothing sent.

### Task 11: Daily use (M5)

**Files:** Modify `assistant/agent.py`, `assistant/start.sh`; Test `assistant/tests/test_agent.py`.

**Interfaces:** `Agent` handles `err full` / `pos + 600 > ctx`: asks the engine for a ≤150-token summary of the
conversation, `restore()` to the mark, appends a user turn `(Summary of our conversation so far: …)`, then the
new message. `start.sh` restarts the server if it exits with an error (max 3 times in 5 minutes).

- [ ] **Step 1: Write the failing tests:** `test_context_full_summarizes_and_continues`, `test_engine_crash_reported`
      (engine process dies → error event, restart, chat usable after "New chat").
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5 (phone check):** 30-minute session; battery % used and temperature logged; report to the user.

## Deferred (not in this plan)
QSA indexer for longer context; native Android app; more connectors (each = one module like `gcal.py`).
