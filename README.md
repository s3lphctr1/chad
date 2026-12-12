# Chad — a personal assistant that runs entirely on a phone

> **Read this first: this is a fun experiment, not a good daily assistant.**
> It works, and it is all on the phone, but it is **slow**: Chad writes about 5-7 tokens per second, a first start
> takes ~6 minutes, longer answers take a minute or more, and the phone gets warm and drains its battery during
> long chats. The model (~33 GB) does not fit in the phone's 12 GB of RAM, so every token reads part of it from
> storage. Expect a hobby project you poke at, not something that replaces a cloud assistant.

Chad is a chat assistant that runs **fully on an Android phone**: no cloud model, no server. It is built on
**Galaxy**, a from-scratch, single-file C inference engine that runs **Qwen4-35B-A3B** (a 35B mixture-of-experts
model, Q4_K_M GGUF, ~35 GB) on a Snapdragon 8 Elite phone (tested: Galaxy S25 Ultra, 12 GB RAM) at about
**5-7 tokens/s** on 4 CPU cores.

No llama.cpp, QNN, TFLite or ONNX inside the engine: GGUF reader, Qwen tokenizer, all Qwen4 layers (hyper-connection
streams, Gated DeltaNet linear attention, gated full attention with partial RoPE, 256-expert MoE with shared expert,
n-gram embedding), int8 NEON dot-product kernels and sampling are in `engine.c`.

## Why this is interesting

A 35B model at 4 bits is ~33 GB. The phone has 12 GB of RAM, and Android leaves ~7-8 GB for an app. So the model
cannot live in RAM. Galaxy makes it work like this:

- **Memory-mapped weights.** The GGUF files are `mmap`ed. The parts used on every token (attention, DeltaNet,
  output head, ~2.4 GB) stay in RAM; Android's page cache holds as many of the 20 GB of experts as it can.
- **Only 8 of 256 experts per token.** The model is mixture-of-experts: each token uses ~3B of the 35B weights.
  Missing expert pages are read from the phone's UFS storage.
- **Cache-aware expert routing.** Among each token's top 16 experts, the engine prefers the ones already in RAM
  (checked with `mincore`), and always keeps the model's top 4. This cuts storage reads to ~17-37 MB per token
  and makes the engine ~1.7x faster, for +0.95 % perplexity (off by default in the engine; Chad sets `GALAXY_CACHE_KEEP=4 GALAXY_CACHE_BIAS=1`).
- **int8 NEON dot-product kernels** for all six quant types in the GGUF, with the 9 experts of a token batched.

## Speed and what was measured

All numbers are from a Galaxy S25 Ultra (Snapdragon 8 Elite for Galaxy, 12 GB). Details in `SPEC.md`.

| What | Result |
|------|--------|
| Writing speed (Chad, cache-aware routing, 4 threads) | 5-7 tokens/s |
| Writing speed (exact routing) | 3.7-5.5 tokens/s |
| Prompt reading (batched, 8 tokens per pass) | ~6 tokens/s |
| Accuracy vs reference | all 40 layers match a numpy reference (rel err < 6e-7); perplexity +0.2 % vs fp32 |
| Context | 4096 tokens, tested on the phone (recall at ~3,500 tokens) |
| Energy | ~1.2 J per token at 4 threads (8 threads: slower and ~1.9 J) |

Tried and kept as options, but **not faster on this phone**:

- **Hexagon NPU (cDSP)** from the adb shell, with our own HVX kernels (`GALAXY_DSP=1`, exact). It uses about half
  the power, but per-call overhead and lower memory bandwidth make the whole model slower (~2.4 tokens/s).
- **MTP speculative decoding** (`-d N`, exact). Verifying drafts reads more distinct experts from storage, so it
  costs more than it saves when the model does not fit in RAM.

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

- **Slow** (see the top): ~5-7 tokens/s writing, slow prompt reading, warm phone. Fine for short questions and
  small jobs, tiring for long chats.
- 4096-token conversation (tested on the phone: no quality loss past 2048 tokens, and a fact at the start was
  still recalled at ~3,500 tokens); text only.
- Keep the phone cool and plugged in for long sessions; the project's tests stop above 40 °C battery temperature.

## Requirements

- An Android phone with a recent Snapdragon (ARMv8.2 dot-product), 12 GB of RAM and ~40 GB of free storage.
  Only the Galaxy S25 Ultra was tested.
- A PC with the Android NDK r27c and adb, to build the engine and copy files.
- The Qwen4-35B-A3B UD-Q4_K_M GGUF (2 files), downloaded separately.
- For the NPU experiments only: Qualcomm's open-source Hexagon clang (see `probe/build_dsp.sh`).

## Credits

- [Qwen](https://huggingface.co/Qwen) for the Qwen4 model and `encoding_qwen4.py` (Apache-2.0, see `NOTICE`).
- [Unsloth](https://huggingface.co/unsloth) for the GGUF quantization.
- llama.cpp was used only as an answer key to check outputs; none of its code is in the engine.
- Cache-aware routing follows the idea of CECAR-style cache-conditional expert routing.

This is a personal hobby project. It is not affiliated with Samsung, Qualcomm, Alibaba/Qwen or Google.
"Galaxy" is only the engine's working name.

## License

See `LICENSE` and `NOTICE`.
