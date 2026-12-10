# Galaxy app (one-tap start + app-style screen) — design

Date: 2026-12-10. Status: **approved by the user 2026-12-10.** Builds on `2026-12-10-assistant-design.md` (approved).

## Intent
Everyday use is too fiddly (Termux commands, typing addresses). The user wants one icon on the phone: tap it,
everything starts, and a nice app-like screen opens where they can chat and switch to a Connections screen to
connect Gmail, Calendar and later other services.

## Approaches
- **A. Galaxy icon (Termux:Widget) + installable web app (chosen by the user).** Reuses the working service.
- B. A real Android app (own APK). Most native feel; needs the Android build tools and Kotlin. Later option; the
  screen built for A can live inside it.

## Goals
1. **One tap:** a "Galaxy" home-screen icon (Termux:Widget background task, no terminal window). If Galaxy is
   not running it starts it (wake lock, engine, service), shows a short "Galaxy is starting" toast, waits until
   ready, then opens the Galaxy screen. If it already runs, it just opens the screen.
2. **App-like screen:** the page is an installable web app (manifest + icon): installed once with the browser's
   "Add to Home screen / Install", it then opens full screen without the address bar, also when the icon opens it.
3. **Two tabs: Chat | Connections.** Connections lists each connector with its state and actions:
   - Clock: built in.
   - Google (Gmail + Calendar): "Set up" (pick the downloaded Google client file on the phone or PC) →
     "Connect" (Google sign-in, phone only) → "Connected" with "Disconnect".
   - A "Stop Galaxy" button (frees memory and battery).
4. **No Termux typing:** the first start asks for the chat password on the screen (phone only), not in Termux.
5. **Fast start:** the engine saves the state after the system + tools turn to a file and loads it on the next
   start; it re-reads the tools only when they change. Target: ready in under 30 s from the tap.

## Non-goals / anti-goals
- Non-goals: own APK (approach B), auto-stop after idle time, new connectors.
- Anti-goals: the setup-password and Google-file upload pages usable from another device on the Wi-Fi without the
  password; the Google client file or tokens readable by other apps; a running Galaxy nobody can stop.

## Design
- **Engine:** two serve commands, `save <path>` / `load <path>`: write/read the recurrent state + KV caches of
  positions below the current position + the position, with a header holding a hash of the model file name and
  the prefix token count. A file that does not match is refused (`err stale`).
- **Service:** `Agent.start()` hashes the system turn (effort + tool schemas) and tries `load ~/.galaxy/base-<hash>.state`;
  on miss it prefills, marks, and saves. All connector tools are always registered (so connecting Google needs no
  re-read); a tool of an unconnected service returns `{"error": "not connected: open Connections in Galaxy"}`.
- **New API:** `GET /api/health` (no login: "starting"/"ready"), `POST /api/setup {password}` (only when no password
  exists, loopback only), `GET /api/connections`, `POST /api/google/client` (the client JSON, login needed, stored
  0600), `POST /api/google/disconnect` (deletes the token), `POST /api/stop` (login; clean exit, wake lock released).
- **Launcher:** `~/.shortcuts/tasks/Galaxy` (background task): health check → start `start.sh` detached with a log
  file → poll `/api/health` → `termux-open-url http://127.0.0.1:8765/`. Toasts via termux-api.
- **Page:** manifest + icons; tabs; Connections cards; same chat as today.

Screen sketch:
```
┌ Galaxy ─────────── [Chat] [Connections] ┐      ┌ Galaxy ─────────── [Chat] [Connections] ┐
│ You: What's on today?                   │      │ ⏰ Clock            built in             │
│ Galaxy: ▸ Thinking                      │      │ ✉ Google: Gmail + Calendar               │
│   You have 2 events: …                  │      │   ● Not connected      [Connect]         │
│ ┌ Allow this action? (gmail_send) ────┐ │      │   Google file: added   [Replace]         │
│ │ To: sam@…  Subject: …               │ │      │                                          │
│ │ [Yes, do it]  [No]                  │ │      │ [Stop Galaxy]                            │
│ └─────────────────────────────────────┘ │      │                                          │
│ [ Message Galaxy …              ][Send] │      │                                          │
└─────────────────────────────────────────┘      └──────────────────────────────────────────┘
```

## Claude's calls (correctable)
- Always register all tools (no re-read on connect); a fixed ~980-token system turn.
- State file in `~/.galaxy/`, about 100-200 MB.
- Google client file uploaded through the Connections screen instead of copying over USB.
