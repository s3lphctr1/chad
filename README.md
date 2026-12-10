# Chad — a personal assistant that runs entirely on a phone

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
- Tools: clock, Gmail (search, read, label, archive, draft, send, trash) and Google Calendar (list, create,
  change, delete) through **your own** Google OAuth client.
- **Asks first:** Chad never sends an email, deletes anything, or creates/changes a calendar event without your
  "Yes" on a confirmation card showing exactly what will happen. Reading, searching and drafting are free.
- Your mail, calendar and Google tokens stay on the phone (except the calls to Google itself).

## Layout

| Path | What |
|------|------|
| `engine.c`, `unicats.h` | The Galaxy engine (CLI, chat mode, `--serve` line protocol for the assistant) |
| `assistant/` | Chad: Python 3 stdlib service, web app, Google connectors, Termux scripts, tests |
| `probe/` | Hexagon DSP experiments (optional offload, `GALAXY_DSP=1`; slower than the CPU on this phone) |
| `tools/` | PC-side helpers: GGUF inspection, reference forward pass, energy reports |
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

## Limits

- 2048-token conversation (the QSA sparse-attention indexer is not implemented yet); text only.
- Keep the phone cool: long runs warm it up; the project's tests stop above 40 °C battery temperature.

## License

See `LICENSE` and `NOTICE`.
