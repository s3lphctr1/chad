# Galaxy App (one-tap start + app-style screen) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** One Galaxy icon on the phone that starts everything and opens an installable, full-screen Chat |
Connections screen, ready in under 30 s.

**Architecture:** The engine learns to save/load its state after the system + tools turn, so starts skip the ~3 min
prefill. The service starts its HTTP server first (health "starting"), loads the agent in the background, offers
first-time password setup, Google client upload, connect/disconnect and stop through the API. A Termux:Widget
background task starts Galaxy if needed and opens the page; the page is an installable web app with two tabs.

**Tech Stack:** C (engine.c, NDK clang); Python 3 stdlib (assistant/); HTML/JS/CSS + web app manifest; Termux,
Termux:Widget, Termux:API.

**Spec:** `docs/specs/2026-12-10-galaxy-app-design.md` (approved); base: `docs/specs/2026-12-10-assistant-design.md`.

## Global Constraints
- Everything from the assistant plan's Global Constraints still holds (ask-first rule, data only to Google,
  home Wi-Fi + password, stdlib only, battery ≤ 40 °C on tests, no git/commits).
- Target: ready in under 30 s from the tap when a matching state file exists.
- First-time password setup and Google sign-in only from the phone itself (loopback); Google client file upload
  needs login; files in `~/.galaxy/` are mode 0600 (dir 0700).
- All connector tools are always registered; an unconnected service answers
  `{"error": "google_signin_needed", "hint": "open Connections in Galaxy"}`.
- State files: `~/.galaxy/base-<sha256 of the system segments, 16 hex>.state`; a header mismatch is never loaded.

## Review Focus
1. **Setup reachable from the Wi-Fi before a password exists:** a PC on the LAN must not set the password → 403.
   → Task 4 `test_setup_only_from_loopback`.
2. **Icon tapped twice, or while Galaxy is starting:** one Galaxy only; the second tap waits and opens the page.
   → Task 6 `test_launcher_single_instance` (shell test with a fake server).
3. **State file left from another model or other tools:** never used; the engine re-reads and saves a new one.
   → Task 1 `test_load_refuses_other_model`, Task 2 `test_stale_state_falls_back`.
4. **Wrong Google file** (not JSON, a "web" client, missing client_id): clear message, nothing saved.
   → Task 3 `test_set_client_rejects_bad_files`.
5. **Stop pressed while an answer is being written:** Galaxy stops cleanly, the wake lock is released.
   → Task 4 `test_stop_while_busy`.

---

### Task 1: Engine `save` / `load` (C)

**Files:** Modify `engine.c` (serve_main, next to qwen_mark). Test `assistant/tests/test_engine_serve.py`.

**Interfaces:**
- Produces serve commands `save <path>` → `ok <pos>`; `load <path>` → `ok <pos>` (also sets the base point,
  like `mark`) or `err stale` (header mismatch) / `err cannot read`.
- File: magic `GLXS`, version 1, model file size (uint64), vocab, n_layers, ctx at save time, pos; then per main
  layer: full → K and V rows `[0, pos)`; DeltaNet → conv_st, S; PLE → ple_st, p1, p2. Load requires same size,
  vocab, n_layers and `pos <= ctx`.

- [ ] **Step 1: Write the failing tests** `test_save_load_round_trip` (append a short system turn, run, `save`,
      greedy `gen 6` → text A; new engine process, `load` → same pos, greedy `gen 6` → text B; assert A == B),
      `test_load_refuses_other_model` (a file with a changed model-size field → `err stale`, engine still usable).
- [ ] **Step 2:** run with GALAXY_ADB → FAIL (`err unknown command`).
- [ ] **Step 3:** implement `static int qwen_save(Qwen *q, int pos, const char *path)` and
      `static int qwen_load_state(Qwen *q, const char *path)` (returns pos, or -1 read error, -2 stale).
- [ ] **Step 4:** run → PASS; `--selftest-qwen`, `--qwen-marktest` still OK.

### Task 2: Agent uses the saved base state

**Files:** Modify `assistant/engine_client.py`, `assistant/agent.py`, `assistant/tests/fakes.py`; Test
`assistant/tests/test_agent.py`.

**Interfaces:** `Engine.save(path) -> int`, `Engine.load(path) -> int` (EngineError on `err ...`).
`Agent(..., state_dir: Path | None = None)`; `Agent.start()` computes `key = sha256(json.dumps(system segments))[:16]`;
file exists → `load` then `mark`; else (or on EngineError) prefill, `mark`, `save`. `Agent.ready: bool`.

- [ ] **Step 1: Write the failing tests** `test_start_saves_then_loads` (first agent: run+save, second agent with
      the same tools: load, no prefill append), `test_stale_state_falls_back` (load raises EngineError → prefill +
      save), `test_other_tools_other_file` (different tool set → different file name).
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS (whole suite).

### Task 3: Connections model (always-registered Google tools)

**Files:** Create `assistant/connectors/google_link.py`; Modify `assistant/server.py` (`build_registry`),
`assistant/agent.py` (error shape); Test `assistant/tests/test_google_link.py`, update affected tests.

**Interfaces:** `GoogleLink(home: Path, urlopen=urllib.request.urlopen)` with `state() -> "needs_setup" |
"not_connected" | "connected"`, `set_client(data: bytes) -> None` (ValueError on a bad file; requires an
`installed` client with `client_id`; saves `home/google_client.json` 0600), `auth_url(redirect)`,
`finish(code, redirect, state)`, `request(method, url, params=None, body=None)` (SigninNeeded when not set up or
not connected), `disconnect()` (deletes the token file). `build_registry(home) -> (Registry, GoogleLink)` always
adds clock + gcal + gmail. Agent maps SigninNeeded to `{"error": "google_signin_needed", "hint": "open Connections
in Galaxy"}`.

- [ ] **Step 1: Write the failing tests** `test_states`, `test_set_client_rejects_bad_files` (not JSON, `web`
      client, no client_id → ValueError, no file written), `test_set_client_saves_0600`,
      `test_request_without_setup_needs_signin`, `test_disconnect_removes_token`; update
      `BuildRegistryTest` (12 tools always) and the agent/gcal error-shape assertions.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS (whole suite).

### Task 4: Server API for the app

**Files:** Modify `assistant/server.py`; Test `assistant/tests/test_server.py`.

**Interfaces:** `make_server(agent, host, port, password_hash, google=None, pw_file=None, on_stop=None)`;
`agent` may be `None` while loading (Hub.set_agent(agent) later). Routes (new): `GET /api/health` →
`{"state": "starting"|"ready", "needs_password": bool}` (no login); `POST /api/setup {"password"}` (loopback only,
only when no password; writes pw_file 0600; logs in); `GET /api/connections` → `{"google": state, "tools": n}`;
`POST /api/google/client` (raw JSON body ≤ 64 KB; 400 with the ValueError text); `POST /api/google/disconnect`;
`POST /api/stop` (login; 202, then `on_stop()` in a thread). `/api/send` while the agent is loading → 503.
`main()`: no Termux password prompt; server first, agent loaded in a thread, `--state-dir ~/.galaxy`.

- [ ] **Step 1: Write the failing tests** `test_health_without_login`, `test_setup_only_from_loopback` (simulate a
      LAN client via a handler hook `client_ip()` → 403), `test_setup_only_once`, `test_send_while_loading_503`,
      `test_connections_states`, `test_google_client_upload` (bad file 400 + message, good file 200),
      `test_stop_requires_login`, `test_stop_while_busy` (agent busy → stop still 202, on_stop called once).
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.

### Task 5: The app screen

**Files:** Modify `assistant/static/index.html`; Create `assistant/static/manifest.webmanifest`,
`assistant/static/icon-192.png`, `assistant/static/icon-512.png` (made by `assistant/make_icons.py`, stdlib
zlib PNG writer); Modify `assistant/server.py` (serve static files with types); Test `assistant/tests/test_server.py`.

**Interfaces:** manifest: `name` "Galaxy", `short_name` "Galaxy", `start_url` "/", `display` "standalone",
`background_color` and `theme_color` = page background, icons 192 and 512 `image/png`. Page: setup screen (no
password yet) → login → tabs Chat | Connections; Connections cards per design sketch; "Stop Galaxy" asks once
("Stop Galaxy? You can start it again with the icon.").

- [ ] **Step 1: Write the failing tests** `test_manifest_served` (content type `application/manifest+json`,
      fields above), `test_icons_are_png` (signature bytes, sizes 192/512 from the IHDR), `test_page_links_manifest`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS; look at the page in a desktop
      browser against a fake agent (screenshot) for both tabs, light and dark.

### Task 6: One-tap launcher (Termux)

**Files:** Create `assistant/launch.sh` (→ `~/.shortcuts/tasks/Galaxy`); Modify `assistant/start.sh`,
`assistant/setup.sh`; Test `assistant/tests/test_launcher.py` (runs `launch.sh` with sh under WSL/Termux against a
fake server; skipped without `sh`).

**Interfaces:** `launch.sh`: if `GET /api/health` answers → open the page; else take the lock
`~/.galaxy/launch.lock` (mkdir), start `start.sh` detached (`nohup … > ~/galaxy/galaxy.log 2>&1 &`), toast
"Galaxy is starting", poll health every second up to 180 s, open `http://127.0.0.1:8765/` with `termux-open-url`,
remove the lock; on timeout toast "Galaxy did not start, see ~/galaxy/galaxy.log". Environment hooks for the test:
`GALAXY_URL`, `GALAXY_OPEN` (command used to open the page), `GALAXY_START` (command used to start).

- [ ] **Step 1: Write the failing tests** `test_launcher_opens_running_galaxy` (no start call),
      `test_launcher_starts_and_waits`, `test_launcher_single_instance` (two launches at once → one start call).
- [ ] **Step 2:** run → FAIL. **Step 3:** implement; `setup.sh` installs the task shortcut and removes the old
      foreground one. **Step 4:** run → PASS.
- [ ] **Step 5 (phone, with the user):** deploy, add the Termux:Widget "Galaxy" to the home screen, tap: first start
      (prefill + save) then a second start; install the page ("Add to Home screen"); check: second start ready in
      < 30 s, opens full screen, Chat and Connections work, Stop Galaxy ends the process (no wake lock left).
