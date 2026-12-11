# Chad — a personal assistant that runs entirely on a phone

> **Read this first: this is a fun experiment, not a good daily assistant.**
> It works, and it is all on the phone, but it is **slow**: Chad writes about 5 tokens per second, a first start
> takes ~6 minutes, longer answers take a minute or more, and the phone gets warm and drains its battery during
> long chats. The model (~33 GB) does not fit in the phone's 12 GB of RAM, so every token reads part of it from
> storage. Expect a hobby project you poke at, not something that replaces a cloud assistant.

Chad is a chat assistant that runs **fully on an Android phone**: no cloud model, no server. It is built on
**Galaxy**, a from-scratch, single-file C inference engine that runs **Qwen4-35B-A3B** (a 35B mixture-of-experts
model, Q4_K_M GGUF, ~35 GB) on a Snapdragon 8 Elite phone (tested: Galaxy S25 Ultra, 12 GB RAM) at about
**5 tokens/s** on 4 CPU cores.

No llama.cpp, QNN, TFLite or ONNX inside the engine: GGUF reader, Qwen tokenizer, all Qwen4 layers (hyper-connection
streams, Gated DeltaNet linear attention, gated full attention with partial RoPE, 256-expert MoE with shared expert,
n-gram embedding), int8 NEON dot-product kernels and sampling are in `engine.c`.

## What Chad does

- Chat on the phone (installable web app) and from a PC on the same Wi-Fi (password login).
- One tap on a home-screen icon starts everything; a saved engine state makes later starts take ~20 s.
- **Notes:** "remember that…", search, delete.
- **Reminders:** phone notifications at an exact time, also while Chad is stopped (a Termux job checks every
  15 minutes, so a reminder can be up to 15 minutes late when Chad is not running).
- **Alarms:** sets a real Clock-app alarm without opening the Clock app. Cancelling an alarm is done in the Clock
  app (Samsung's Clock does not allow silent cancelling).
- Clock, Gmail (search, read, label, archive, draft, send, trash) and Google Calendar (list, create, change,
  delete) through **your own** Google OAuth client. Mail, calendar and reminder-list tools load on demand
  ("skills"), which keeps the start-up prompt small.
- **Asks first:** Chad never sends an email, deletes anything (notes included), cancels a reminder, or
  creates/changes a calendar event without your "Yes" on a confirmation card showing exactly what will happen.
  Reading, searching, drafting, saving notes, adding reminders and setting alarms are free.
- Your notes, reminders, mail, calendar and Google tokens stay on the phone (except the calls to Google itself).

## Layout

| Path | What |
|------|------|
| `engine.c`, `unicats.h` | The Galaxy engine (CLI, chat mode, `--serve` line protocol for the assistant) |
| `assistant/` | Chad: Python 3 stdlib service, web app, connectors, Termux scripts, tests |
| `probe/` | Hexagon DSP experiments (optional offload, `GALAXY_DSP=1`; slower than the CPU on this phone) and a Termux reminder/alarm check |
| `tools/` | PC-side helpers: GGUF inspection, reference forward pass, energy reports, long-context phone test |
| `SPEC.md` | Engine stages, measurements and test commands |
| `docs/` | Designs and implementation plans |

## Build and install (summary)

1. **Engine** (on a PC with the Android NDK r27c):
   ```
   clang --target=aarch64-linux-android29 -O3 -march=armv8.2-a+dotprod+fp16 -fopenmp -static-openmp engine.c -o engine -lm
   ```
2. **Model:** download the Qwen4-35B-A3B UD-Q4_K_M GGUF (2 files) and copy them to the phone, e.g.
   `/data/local/tmp/galaxy/`. Check the engine with `./engine --selftest-qwen` and `./engine --chat <first.gguf>`.
3. **Chad:** install Termux, Termux:Widget and Termux:API (plus `pkg install python`). Copy `assistant/` to
   `/sdcard/Download/galaxy_assistant` and the engine to `/sdcard/Download/galaxy_engine`, then in Termux:
   ```
   sh /sdcard/Download/galaxy_assistant/setup.sh
   ```
   Add the Termux:Widget to the home screen and tap **Chad**. The first start reads the tool descriptions
   (a few minutes); later starts load the saved state. Give Termux "Appear on top" so the icon can open the app.
4. **Google (optional):** create a Google Cloud project with the Gmail and Calendar APIs, an OAuth client of type
   *Desktop app* (scopes `gmail.modify`, `calendar.events`), then add the downloaded JSON in Chad's
   **Connections** tab and press **Connect** on the phone.

## Tests

```
python -m unittest discover -s assistant/tests -t .
```
Phone tests run when `GALAXY_ADB` (path to adb) or `GALAXY` (engine folder, inside Termux) is set.
`python tools/long_context_check.py <adb> both` checks the 4096-token context on the phone (about an hour).

## Limits

- **Slow** (see the top): ~5 tokens/s writing, slow prompt reading, warm phone. Fine for short questions and
  small jobs, tiring for long chats.
- 4096-token conversation (tested on the phone: no quality loss past 2048 tokens, and a fact at the start was
  still recalled at ~3,500 tokens); text only.
- Keep the phone cool and plugged in for long sessions; the project's tests stop above 40 °C battery temperature.

## License

See `LICENSE` and `NOTICE`.
