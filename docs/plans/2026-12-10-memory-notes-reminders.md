# Chad: memory, toolbox, notes, reminders — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Chad gets 4096 tokens of context, a toolbox that keeps the system turn small, notes, and reminders that fire
even when Chad is stopped.

**Architecture:** The engine runs with `-c 4096` (plain attention past 2048, validated on the phone first). Tools get
an optional skill; only always-on tools plus `open_skill` go into the system turn. Notes and reminders are JSON files
in `~/.galaxy`; a 15-minute Termux job and an in-server timer post due reminders as notifications.

**Tech Stack:** Python 3 stdlib; Termux:API (`termux-notification`, `termux-job-scheduler`); engine.c unchanged.

**Spec:** `docs/specs/2026-12-10-memory-notes-reminders-design.md` (needs the user's approval before Task 1).

## Global Constraints
- Everything from the earlier plans holds (ask-first rule, data stays on the phone, stdlib only, battery ≤ 40 °C,
  files in `~/.galaxy` mode 0600).
- New system turn (effort + always-on tools + `open_skill`) ≤ 650 tokens (ruling: was 450).
- Deleting a note and cancelling a reminder need the user's yes on a card.
- Reminder times are local ISO (`2026-12-11T17:00`); times in the past are refused.

## Review Focus
1. **Reminder due while the phone was off or Chad stopped:** fires once at the next check, never twice.
   → Task 5 `test_fires_each_due_reminder_once`.
2. **Chad calls a mail tool without opening the skill:** still works if the arguments are valid (no dead end).
   → Task 2 `test_unopened_skill_tool_still_runs`.
3. **Corrupt or missing notes/reminders file:** treated as empty, never crashes the chat; a corrupt file is kept as
   `.bad` for the user. → Task 3 `test_corrupt_file_kept_and_empty`.
4. **Ambiguous time** ("at 5" when it is 6 pm): the tool needs a full ISO time; Chad must say the exact time back.
   → Task 4 `test_add_answer_repeats_time` and `test_past_time_refused`.
5. **Saved start state from the 2048 setup:** a different context size or system turn never loads it.
   → Task 1 `test_ctx_in_state_key`.

---

### Task 1: 4096-token context (after the phone test passes)
**Files:** Modify `assistant/server.py` (`--ctx`, default 4096), `assistant/agent.py` (state key includes
`engine.ctx`); Test `assistant/tests/test_server.py`, `assistant/tests/test_agent.py`.
**Interfaces:** `engine_command(engine, model, ctx) -> list[str]` in server.py → `[engine, "--serve", model, "-c", str(ctx)]`.
- [ ] Step 0 (phone): `python tools/long_context_check.py <adb> both` → ppl 2048–4096 within +10 % of 0–2048, recall PASS.
      If it fails: stop and report (QSA indexer becomes its own project).
- [ ] Step 1: tests `test_engine_command_has_ctx`, `test_ctx_in_state_key` (same tools, ctx 2048 vs 4096 → different
      file names). Step 2: run → FAIL. Step 3: implement. Step 4: run → PASS (whole suite).

### Task 2: Toolbox
**Files:** Modify `assistant/tools.py`, `assistant/connectors/gmail.py`, `assistant/connectors/gcal.py`; Test
`assistant/tests/test_tools.py` (new), `assistant/tests/test_agent.py`.
**Interfaces:** `Tool(..., skill: str | None = None)`; `Registry.add_skill(name: str, summary: str)`;
`Registry.schemas() -> list` (always-on tools + `open_skill` when any skill exists);
`open_skill(name)` result `{"skill": name, "functions": [...]}` or `{"error": "unknown skill", "skills": [...]}`.
Gmail tools skill `"mail"` ("Gmail: search, read, label, archive, draft, send, trash"), Calendar `"calendar"`.
- [ ] Step 1: tests `test_schemas_hide_skill_tools`, `test_open_skill_returns_functions`, `test_open_unknown_skill`,
      `test_unopened_skill_tool_still_runs`, `test_system_turn_small` (render `system_segments` for the real registry,
      ≤ 650 tokens (ruling: was 450) estimated as characters / 3.5).
- [ ] Step 2: run → FAIL. Step 3: implement. Step 4: run → PASS.

### Task 3: Notes
**Files:** Create `assistant/connectors/notes.py`, `assistant/connectors/store.py` (JSON list file: load, save 0600,
corrupt → `.bad`); Modify `assistant/server.py` (`build_registry` adds notes); Test `assistant/tests/test_notes.py`.
**Interfaces:** `store.JsonList(path)` with `load() -> list`, `save(items)`; `notes.tools(home) -> list[Tool]`:
`note_save{text}` → `{"saved": id}` (≤ 2000 chars, ≤ 1000 notes), `note_search{query}` → `{"notes": [{id, text,
created}]}` (all words, case-insensitive, newest first, max 10; empty query = newest 10), `note_delete{id}`
(needs confirmation; preview shows the note).
- [ ] Step 1: tests `test_save_and_search`, `test_search_all_words_newest_first`, `test_delete_needs_confirmation`,
      `test_limits`, `test_corrupt_file_kept_and_empty`, `test_file_0600`.
- [ ] Step 2: run → FAIL. Step 3: implement. Step 4: run → PASS.

### Task 4: Reminder tools
**Files:** Create `assistant/connectors/reminders.py`; Modify `assistant/server.py`; Test
`assistant/tests/test_reminders.py`.
**Interfaces:** `reminders.tools(home, now=datetime.now) -> list[Tool]`: `reminder_add{when, text}` →
`{"id", "when": "Friday 11 Dec 2026, 17:00"}`; `reminder_list{}` → pending ones, soonest first;
`reminder_cancel{id}` (needs confirmation). Item: `{id, when (ISO), text, done: false}`.
- [ ] Step 1: tests `test_add_answer_repeats_time`, `test_past_time_refused`, `test_bad_time_refused`,
      `test_list_soonest_first_pending_only`, `test_cancel_needs_confirmation`.
- [ ] Step 2: run → FAIL. Step 3: implement. Step 4: run → PASS.

### Task 5: Reminders fire
**Files:** Create `assistant/remind.py`; Modify `assistant/server.py` (timer thread, every 30 s), `assistant/setup.sh`
(job), `assistant/static/index.html` (Notes and Reminders cards in Connections); Test `assistant/tests/test_remind.py`.
**Interfaces:** `remind.fire_due(home, now, notify) -> list[id]` (marks done before notifying, so a crash never
repeats); `notify(id, text)` default runs `termux-notification --id <n> --title "Chad reminder" --content <text>`;
`python -m assistant.remind` = `fire_due(~/.galaxy, now, termux)`. Job: `termux-job-scheduler --job-id 1 --script
~/galaxy/remind.sh --period-ms 900000 --persisted true --battery-not-low false`.
- [ ] Step 1: tests `test_fires_each_due_reminder_once`, `test_future_not_fired`, `test_notify_failure_keeps_done`
      (no repeat storms), `test_page_lists_notes_and_reminders`.
- [ ] Step 2: run → FAIL. Step 3: implement. Step 4: run → PASS.
- [ ] Step 5 (phone, with the user): `sh probe/reminder_check.sh` first; deploy; "remember …", "what did I …",
      "remind me in 20 minutes to …" with Chad stopped → notification arrives within ~15 min; delete/cancel ask first.

### Task 6: Exact alarms (only if `probe/reminder_check.sh` shows the Clock alarm is set without opening the Clock screen)
**Files:** Modify `assistant/connectors/reminders.py`; Test `assistant/tests/test_reminders.py`.
**Interfaces:** `alarm_set{time, text}` (`HH:MM`, next occurrence within 24 h) → `{"alarm": "17:00 today"}`; runs
`am start -a android.intent.action.SET_ALARM --ei android.intent.extra.alarm.HOUR h --ei ...MINUTES m --es ...MESSAGE text
--ez ...SKIP_UI true` through an injectable `run` (tests use a fake).
- [ ] Step 1: tests `test_alarm_intent_args`, `test_alarm_bad_time_refused`, `test_alarm_tomorrow_when_time_passed`.
- [ ] Step 2: run → FAIL. Step 3: implement. Step 4: run → PASS. Step 5 (phone): "set an alarm for <in 3 min>" rings.
