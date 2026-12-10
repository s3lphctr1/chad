# Galaxy Assistant — design

Date: 2026-12-10. Status: **approved by the user 2026-12-10.**

## Intent
Turn the Galaxy engine (own C engine running Qwen4-35B-A3B on the user's Galaxy S25 Ultra, chat mode working,
see `SPEC.md`) into a personal assistant that the user can chat with and tell to do things. First jobs: manage
the user's email and calendar. Long-term wish: "connect to anything I want and do things for me", so new
connectors must be easy to add.

## Goals
1. A chat interface the user can use **on the phone** and **on the PC**, talking to the same assistant.
2. Email (Gmail): list, search, read, summarize; draft replies and new mails; send; archive/label; delete.
3. Calendar (Google Calendar): list, search, read; create, change and delete events.
4. The model runs on the phone with our own engine. No cloud model.
5. Adding a new connector = writing one small module (tool descriptions + functions), no engine change.

## Non-goals (for now)
- Other services (messaging, smart home, files). The connector design must allow them later.
- Voice, images, a native Android app (approach C stays possible later), multiple users.

## Anti-goals (a failure even if it "works")
- The assistant **sends, deletes, creates or changes anything without the user's explicit yes** for that
  exact action. (User-confirmed rule: reading, searching, summarizing and drafting are free; send, delete,
  create/change events always ask first, showing exactly what will happen.)
- Emails, calendar data or Google tokens leave the phone, except to Google itself.
- The chat page reachable from the internet. Home Wi-Fi only, password protected.

## Constraints (measured, see SPEC.md)
- ~4.5-5.5 tokens/s generation, ~6 tokens/s prompt reading. A tool step costs seconds; an email summary
  20-60 s.
- Context: 2048 tokens is exact today; past that, Qwen4 uses sparse attention (QSA indexer) that the engine
  skips. Tool descriptions and email bodies eat context fast.
- The phone heats on long runs; battery ≤ 40 °C rule for testing.
- Today the engine runs only from the USB shell (`/data/local/tmp/galaxy`). Termux is a separate Android
  app and may not be allowed to read that folder.
- Google access must use Google's official OAuth (user clicks "Allow"; revocable). The user creates the
  Google Cloud project and OAuth client (Claude guides). Gmail scopes are "restricted": an app left in
  "Testing" status gets refresh tokens that expire after 7 days.

## Approaches considered
- **A. The phone is the home (chosen by the user).** Engine, connectors and a small chat web server run on
  the phone in Termux. Phone browser → `http://localhost`, PC browser → phone over home Wi-Fi with a password.
  Works without the PC; one brain, one memory, one place for the Google tokens. Costs: Termux setup, maybe one
  on-phone model copy, Android may pause background apps (use Termux wake lock).
- B. The PC is the home, phone only thinks. Easiest, but useless when the PC is off or the user is away.
- C. Native Android app. Best phone experience, by far the most work (Kotlin, Android build tools). Can be
  built later on top of A's server.

## Design (approach A)

### Parts
1. **Engine server mode** (C, `engine.c`): `engine --serve <first.gguf>` reads JSON-lines requests on stdin
   and writes JSON-lines replies on stdout (no network code in C). Requests: append tokens/messages, generate
   (streaming token pieces), reset, status. Keeps the KV/recurrent state between turns, as `--chat` does.
   Adds Qwen4's **tool format** from the official `encoding_qwen4.py`: tool descriptions in the system turn,
   the model's `<tool_call>` blocks, and `tool` turns with results. Tool-call parsing follows the official
   `qwen4_detector.py`.
2. **Assistant service** (Python 3, standard library only, in Termux): starts the engine as a child process;
   runs the agent loop (user message → model → tool call → run connector or ask for confirmation → result
   back to the model → answer); serves the chat page and its API; stores Google tokens in the Termux home
   folder with owner-only permissions.
3. **Connectors** (Python modules): `gmail.py`, `calendar.py`. Each lists its tools (name, description,
   JSON parameters, and `needs_confirmation: true/false`) and implements them with Google's REST APIs over
   HTTPS (`urllib`). New connector = new module in a `connectors/` folder.
4. **Chat page** (one HTML file, no frameworks): message list; streaming answer; the model's thinking folded
   away; **confirmation cards** for write actions ("Send this email to …? [Send] [Cancel]", showing the full
   mail or event); a "new chat" button; a small status line (tokens/s, context used).

### Flow of a write action
model emits tool call `gmail_send{...}` → service sees `needs_confirmation` → card on the page → user taps
Send → service calls Gmail → result `{"sent": true, "id": ...}` goes back to the model as a tool turn.
Cancel → tool result `{"cancelled_by_user": true}`. A page refresh or timeout never counts as yes.

### Access and security
- Service listens on the phone's Wi-Fi address and localhost. Login with a password the user sets on first
  start; session cookie. No port forwarding, no cloud relay.
- OAuth: first-time setup on the phone's browser (Google's "Allow" page), tokens saved on the phone only.
- Logs never contain email bodies or tokens.

### Context management (2048 tokens)
- Tool results are trimmed before they reach the model: email lists as one line per mail
  (from, subject, date, id); a single email body cut to a fixed size with "(… N more characters)".
- Each user request starts from the system turn + tools + a short rolling summary of earlier turns, not the full
  history. The full history stays visible on the page.
- Later milestone: implement the QSA indexer for longer context.

### Milestones (each ends with a check on the phone)
- **M0 Termux check:** install Termux; can it read the model in `/data/local/tmp/galaxy`? If not, copy the
  model into Termux's home and delete the old copy. Engine builds/runs from Termux at the same speed.
- **M1 Engine server + tool format:** token ids for a conversation with tools equal the official encoder's
  output (fixtures generated from `encoding_qwen4.py`); tool-call parsing matches `qwen4_detector.py` on test
  strings; a fake tool round-trip works.
- **M2 Chat page + agent loop** (no Google yet; a fake "clock" tool): usable from the phone browser and the PC
  over Wi-Fi with the password.
- **M3 Google sign-in + Calendar:** list/search events; create/change/delete behind confirmation cards.
- **M4 Gmail:** list/search/read/summarize, draft, send/archive/delete behind confirmation cards.
- **M5 Daily use:** start/stop shortcut (Termux widget), wake lock while running, restart after crash,
  context-limit handling, battery measurement; optional QSA indexer.

## Decided by the user
- Approach A. Both phone and PC chat. Google account (Gmail + Google Calendar). Ask-first rule for send,
  delete, create/change events; free reading, searching, summarizing, drafting.
- Google OAuth app status **"In production"** (personal, not submitted for verification): no 7-day token
  expiry; the user accepts Google's one-time "unverified app" warning at sign-in.
- **On demand:** the user starts the assistant with a shortcut on the phone (Termux widget) and it stops when
  closed. An option to keep it running stays possible; battery use gets measured before deciding more.

## Claude's calls (correctable)
- Python 3 standard library for the service and connectors (Termux has it; no extra packages); C engine
  stays the only inference code.
- Engine talks JSON lines over stdin/stdout instead of opening a network port itself.
- Reasoning effort "low" by default for assistant answers (speed).
- Email bodies trimmed and a rolling summary instead of full history, until the QSA indexer exists.
- Chat page without frameworks; home Wi-Fi only.

## Left to the builder
- Exact JSON message shapes between service, page and engine; file layout; port number.
- Wording of tool descriptions (keep short: they cost context).
- How the rolling summary is made (likely by the model itself between turns).
