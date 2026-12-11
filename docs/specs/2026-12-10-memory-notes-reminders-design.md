# Chad: more memory, a toolbox, notes and reminders — design

Date: 2026-12-10. Status: **approved by the user 2026-12-10.** Builds on the assistant and Galaxy-app designs (approved).

## Intent
Chad can only tell the time and (once connected) use Gmail and Calendar. The user wants a real assistant. The limit
is memory: 2048 tokens, of which the tool descriptions take ~980. The user chose: memory first, then reminders and
notes (later skills: texts, briefing, voice, phone actions, web).

## Goals
1. **More room to talk:** context 4096 tokens (8192 if the tests allow), with the same answer quality.
2. **Toolbox:** the system turn lists only a few always-on tools plus a short skill menu; a skill's full tool
   descriptions are loaded into the chat only when Chad opens it. New skills then cost ~15 tokens each up front.
3. **Notes:** "remember that …", "what did I say about …", "what's on my list". Stored on the phone.
4. **Reminders:** "remind me at 5 to call mom", "remind me Friday at 9 to pay rent", list and cancel. They fire as
   phone notifications even when Chad is stopped.

## Non-goals / anti-goals
- Non-goals: implementing the QSA sparse-attention indexer (only if 4096 fails), recurring reminders, syncing notes
  to the cloud, SMS/voice/web (later).
- Anti-goals: a reminder that silently never fires; a note or reminder deleted without the user's yes (ask-first
  rule: "deletes anything"); notes leaving the phone.

## Approaches
### Memory
- **A. Plain attention past 2048 (chosen if the tests pass).** The engine already supports `-c N`; Qwen4's QSA indexer
  picks 2048 tokens to attend to past 2048, plain attention attends to all, a superset. Measured so far: perplexity
  per 512 tokens 1536–2048 = 4.42, 2048–2560 = 4.35 (no loss). Still to run: 2560–4096 and a recall test
  (a fact in the first 100 tokens, asked after ~3,800).
- B. Implement the QSA indexer. Large engine job; only if A fails.

### Toolbox
- **A. `open_skill` + native calls (proposed).** Always-on tools: `clock_now`, notes, reminders (the everyday ones,
  ~250 tokens) and `open_skill(name)`, whose description lists the skills in one line each (mail, calendar, …).
  `open_skill("mail")` returns the skill's function schemas as its tool result; Chad then calls those functions by
  name as usual (the agent already knows every tool). The system turn, and so the saved start state, stays fixed when
  skills are added or connected.
- B. One generic `run(tool, args)` tool. Fewer tokens again, but the model fills a nested JSON object, which is more
  error-prone than its trained function-call format.

### Reminders (decided after a phone test)
- **R1. Clock-app alarm** (`android.intent.action.SET_ALARM` with hour, minute, message, skip UI). Exact, rings even
  when Chad is stopped or after a reboot. Unknown: whether Termux may send it without opening the Clock screen; only
  works for the next 24 h or weekly days, and Chad cannot list or cancel them.
- **R2. Reminder file + 15-minute check** (proposed default). Reminders live in `~/.galaxy/reminders.json`; a
  `termux-job-scheduler` job (every 15 min, persisted across reboots) posts a `termux-notification` for each due one;
  while Chad runs, a timer fires them on the minute. Any date, list and cancel work. Cost: up to ~15 min late (more
  in deep sleep) when Chad is stopped.
- **Combination (chosen by the user 2026-12-10): R2 for everything, plus "set an alarm" uses R1** if the phone test shows it works without opening the Clock screen.

## Design
- **Engine:** no change for A (only `-c`). `server.py --ctx 4096` → `Engine([... "-c", "4096"])`; the agent already
  uses `engine.ctx` for its reserve and summary.
- **Toolbox:** `tools.Tool` gets `skill: str | None` (None = always on). `Registry.schemas()` returns always-on tools
  plus `open_skill` (built from the skill names and one-line descriptions). `open_skill(name)` returns
  `{"skill": name, "functions": [schemas…]}`. `Agent._check` accepts any registered tool (opened or not; an unopened
  call still runs if the arguments are valid). Gmail tools → skill "mail", Calendar → skill "calendar".
- **Notes** (`connectors/notes.py`, `~/.galaxy/notes.json`, 0600): `note_save(text)` → id; `note_search(query)` →
  up to 10 matches (all words, any order, newest first; empty query = newest 10); `note_delete(id)` needs
  confirmation (card shows the note). Limits: 2,000 characters per note, 1,000 notes.
- **Reminders** (`connectors/reminders.py`, `~/.galaxy/reminders.json`, 0600): `reminder_add(when, text)` (local
  ISO time like `2026-12-11T17:00`; refuses the past; the answer repeats the exact time back), `reminder_list()`,
  `reminder_cancel(id)` (needs confirmation). Firing: `assistant/remind.py` (run by the 15-min job and by a server
  timer) posts `termux-notification --id <id> --title "Chad reminder" --content <text>` and marks it done.
  `setup.sh` schedules the job (`termux-job-scheduler --job-id 1 --period-ms 900000 --persisted true`).
- **Alarm (R1, only if the phone test passes):** `alarm_set(time, text)` sets a Clock-app alarm for the next
  occurrence of that time (within 24 h) via `am start -a android.intent.action.SET_ALARM … SKIP_UI true`; free (no
  card: it only adds an alarm the user can see and delete in the Clock app). Chad says it cannot list or cancel them.
- **Page:** Connections lists Notes and Reminders as built in; nothing else changes.

## Tests
- Phone: perplexity per 512 tokens to 4096 within +10% of the 0–2048 average; recall test answers the hidden fact;
  start-up state file at 4096 still loads.
- PC: toolbox (system turn has no Gmail/Calendar schemas; `open_skill` returns them; a call works after opening),
  notes (save/search/delete-asks; file 0600), reminders (add/list/cancel-asks; past refused; `remind.py` fires due
  ones once, with a fake notifier), token count of the new system turn (target ≤ 450).

## Claude's calls (correctable)
- 4096 first, 8192 only after a second test (prefill time and heat grow with length).
- Notes and reminders always on (everyday use); mail and calendar behind `open_skill`.
- Deleting notes and cancelling reminders ask first (the ask-first rule says "deletes anything").
