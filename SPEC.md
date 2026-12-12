# Galaxy engine

Goal: run Qwen4-35B-A3B on a Galaxy S25 Ultra (US, Snapdragon 8 Elite for Galaxy, 12 GB RAM)
with our own C engine. No llama.cpp, no QNN, no TFLite, no ONNX.

## Stages
1. **Dense core — DONE 2026-12-10** (selftest OK, greedy story OK, 491 tok/s on phone). One C file, fp32, CPU (NEON + OpenMP). Runs Llama-style
   tiny models (`stories15M.bin`, llama2.c checkpoint format). Proves: mmap loading,
   tokenizer, attention, RoPE, sampling, build on the phone in Termux.
2. **Qwen4 tokenizer + GGUF reader — DONE 2026-12-10.** Format: unsloth `UD-Q4_K_M` GGUF (2 files, 35 GB;
   arch `qwen4exp`). Vocab read from the GGUF (checked equal to official `tiktoken.model`).
   Safetensors skipped: not needed while we use the GGUF.
3. **Qwen4 blocks — DONE 2026-12-10.** Phone run of the full 35B-A3B Q4_K_M: all 40 layers match the numpy
   reference (rel err < 6e-7), greedy output "The capital of France is Paris. The capital of Spain is Madrid. ...",
   same as llama.cpp (used only as an answer key). 2.1 tok/s, weights mmapped from UFS.
   Skipped: QSA indexer (needed past 2048 tokens), MTP layer (next: speculative decoding), chat template helper.
   Qwen4 blocks: MoE (256 experts, top-8, 1 shared), Gated DeltaNet, sparse attention.
   Check every block against the official Qwen reference code
   (cross-check: midhatn/harmony-hexagon-v81 `docs/QWEN4_MATH_SPEC.md`).
   Reference: `ref/modeling_qwen4_moe.py` (transformers main). Math below is per token (decode, batch 1).
   See "Stage 3 math" at the end.
4. Quantized weights (4-bit), experts and Engram table streamed from UFS, not RAM.
   **Part 1 done 2026-12-10:** int8-activation NEON dot kernels for all 6 quant types (`--qwen-dottest`),
   9 experts (8 + shared) batched into 2 parallel loops, madvise(WILLNEED) on the 8 chosen experts.
   2.0 -> 3.7..5.5 tok/s (varies run to run: page cache, heat). Perplexity on ref/ppl.txt: 3.887 fast vs
   3.879 fp32 path (GALAXY_SLOW=1) = +0.2%. Per token: MoE ~115 ms (~37 ms compute, rest storage waits),
   DeltaNet ~31, hyper-connections ~23, head ~10.
   Tried and removed: next-layer expert prefetch (slower), MADV_RANDOM (no change).
   **Thread count (2026-12-10, `probe/energy_threads.sh`, unplugged, 400 tokens each):** 8 threads 3.9 tok/s at
   ~7.4 W = ~1.9 J/token; 4 threads 4.5 tok/s at ~5.2 W = ~1.2 J/token; 2 threads 4.2 tok/s at ~6.4 W =
   ~1.5 J/token. Default is now 4 threads (OMP_NUM_THREADS overrides). Faster and ~40 % less energy per token.
   **Cache-aware routing (2026-12-11, CECAR-style):** among each token's top 16 experts, pick 8 by
   log p + b * (share of the expert's pages in RAM, from mincore); the model's top `GALAXY_CACHE_KEEP` stay always;
   mixing weights stay the model's p. Engine default off (exact); Chad's start.sh and chat.sh set keep 4, b 1.
   Same session: 3.2-3.3 -> 5.5 tok/s. Perplexity long.txt ctx 1024: 6.096 -> 6.154 (+0.95 %).
   Rejected: no keep (b 0.5/1/2: +9/+13/+18 % on ppl.txt), keep 4 b 2 (+6 %), keep 6 b 2 (no speed gain).
   **Storage after cache routing (2026-12-11, 128 tokens x 3):** 6.0-7.4 tok/s; 93-97 % of picked experts in RAM;
   17-37 MB per token from storage at ~1 GB/s; load step 17-33 ms of ~150 ms per token. Tried 8-thread
   MADV_POPULATE_READ: slower (avg 4.6 vs 6.6 tok/s). An own expert cache could save at most the storage part
   (~20-30 %) and would hold ~5 GB of app memory (Android may kill it): not built.
5. NPU (Hexagon cDSP, unsigned PD) — only if the phone allows it. Test first.
   **Step 1 done 2026-12-10: the phone allows it.** From the adb shell (no root, no app):
   remote_session_control(unsigned PD) = 0, our own `probe/libgalaxy_skel.so` loads on the cDSP and runs
   (`probe/dsp_hello` prints result 43 + DSP cycle counter). Toolchain: Qualcomm open-source Hexagon
   clang 23.1.5 in WSL Ubuntu (`~/hexagon/...`), `probe/build_dsp.sh`, `-mcpu=hexagonv79`. No Hexagon SDK.
   Rules learned (keep): link with `-z separate-loadable-segments -z max-page-size=4096 --no-rosegment
   -z norelro` (else "Cannot protect segment 1"); URI `...?galaxy_skel_handle_invoke&_modver=1.0&_dom=cdsp`;
   method 0 = open (out handle in args[2].h64), 1 = close, ours from 2; read `upcyclelo/hi`, not `pcycle*`
   (privileged, crashes). Run with ADSP_LIBRARY_PATH='/data/local/tmp/galaxy;/vendor/dsp/cdsp;/vendor/dsp'.
   A `<program>.farf` file with `0x1f` in that folder shows DSP log lines in logcat (CDSP0).
   **Step 2 measured 2026-12-10** (`probe/dsp_bench`, int8 12288x2048 = 25 MB matvec, rpcmem buffers):
   HVX works (qurt_hvx_lock(1) = 0, results exact). CPU 1 core NEON 0.76-0.96 ms (26-35 GB/s).
   DSP 1 thread HVX: 8.4 ms; with l2fetch 4 rows ahead: 3.07 M cycles (~2.5 ms at ~1.2 GHz default clock,
   ~10 GB/s) but 5.8 ms per call: ~3 ms FastRPC cost of passing the 25 MB buffer each call.
   Not done: persistent mapping (fastrpc_mmap), DSP threads, clock vote (HAP power API, no SDK headers).
   **Step 3 measured 2026-12-10:** fastrpc_mmap(FASTRPC_MAP_FD) once + HAP_mmap_get on the DSP: no buffer pass per
   call (exact results). Parallel calls from CPU threads run on separate DSP threads: best 2 threads.
   Power vote (HAP_power_set DCVS_v3, structs from public SDK 6.7 headers only, `probe/get_sdk_headers.sh`):
   | vote | empty call | 2 DSP threads |
   | none (default DCVS) | 247 us | 18.6 GB/s |
   | min=max=NOM, power-saver, long sleep latency | 769 us | 11.3 GB/s (worse) |
   | min=TURBO_L3 (9), max=MAX, performance, 100 us latency | 84 us | 21.3 GB/s |
   CPU 1 core: 29-35 GB/s. FastRPC DSP thread stacks are 16 KB: keep big arrays off the stack.
   Energy test 1 (2026-12-10, `probe/energy.sh`, cable unplugged, `tools/energy_report.py`): CPU 1 core 1362 GB
   in 40 s at ~6.3 W (partly still plugged), DSP 2 threads 762 GB in 40 s at ~4.1 W, idle ~0.9 W falling.
   Inconclusive: `current now` updates only every ~10 s. Rough: both ~0.2 J/GB. Test 2: 90 s phases + charge
   counter.
   Energy test 2 (90 s phases; `current now` is a ~30 s average, the charge counter is frozen at 100 % battery):
   idle ~0.6 W; CPU 1 core 2767/1433/1340 mA = ~6-8 W for 32 GB/s, +2.4 C in 90 s; DSP 2 threads
   690/961/790 mA = ~3.4 W for 19 GB/s, +0.8 C. Net energy: CPU ~0.16-0.22 J/GB, DSP ~0.15 J/GB.
   Result: the DSP uses about half the power and heats ~3x less, at ~60 % of the speed; energy per GB is the same
   or a bit lower. Worth it where the model waits for storage anyway.
   **Step 4, model on the DSP (2026-12-10), `GALAXY_DSP=1`** (off by default): all Q8_0 non-expert tensors
   (hc, DeltaNet, attention, output head: 2.42 GB) repacked at load into a row-group layout (32 rows per
   vector lane group, w+128 for vrmpybus, float scale vectors) in 9 mapped rpcmem arenas; method 8 = HVX
   kernel with float accumulation. `--qwen-dsptest`: rel diff vs CPU kernel ~2e-7 (exact math). Kernel v1
   (scalar block sums) was 10x slower; row-group layout: 12288x2048 in 2.4 ms (~10 GB/s), head 34 ms.
   Whole model: CPU 5.1 tok/s; DSP 2.1 tok/s (default clock), 2.4 tok/s (GALAXY_CORNER=9). Cause: ~380 small
   DSP calls per token at 0.1-0.6 ms each, plus ~15 GB/s DSP vs ~35+ GB/s CPU for 2.4 GB/token.
   Perplexity with DSP 3.836 (CPU fast 3.887): rounding noise, same top-5. Layer 0 diff 7e-5, grows like the
   fast-vs-slow CPU difference.
   Honest outlook: fusing calls could reach maybe ~3 tok/s; energy per token would stay about the same,
   because energy per GB is about the same and the token takes longer.
   Honest outlook: the model is limited by storage reads, which the DSP cannot speed up. Best case the DSP
   matches CPU memory bandwidth; its gain would be lower power and heat, not more tokens per second.

Chat mode + sampling (done 2026-12-10): `./engine --chat <first.gguf> [-r off|low|high|xhigh] [-t] [-k] [-p] [-pp]
[-n] [-c] [-s]`, or `sh chat.sh` on the phone. Format from official encoding_qwen4.py: system line "Reasoning effort
is set to E." (first turn), user text encoded as data (no specials), generation prompt `<|im_start|>assistant\n<think>`
(+`</think>` for off). State is kept across turns; `<|im_end|>\n` is added before the next turn; `/reset` clears it.
Default reasoning "low" (high thinks for minutes at ~5 tok/s). Sampling (`sample_qwen`): presence penalty, temperature,
top-k, top-p; defaults 1.0 / 20 / 0.95 from generation_config.json. Tests in `--selftest-qwen`: chat ids equal the
README example exactly; sampler greedy cases, presence penalty, top-p/top-k odds within 2 %.
Limits: 2048-token conversation (no QSA indexer), text only, no tools.
From a Windows PowerShell window: `[Console]::OutputEncoding = [Text.Encoding]::UTF8; & "<adb>" shell -t -t
"NO_COLOR=1 sh /data/local/tmp/galaxy/chat.sh"` (NO_COLOR: thinking in [brackets], no escape codes).

MTP speculative decoding (done 2026-12-10, off by default): batched forward (up to QB = 8 tokens, each weight row
read once; MoE computes the union of the tokens' experts), DeltaNet/PLE state snapshots for rollback, MTP layer
(blk.40: eh_proj over [rms(e) ; grp(h)_stream], full-attention block with its own KV cache, slot p = RoPE p+1,
own hc mixer) and greedy verify. `--qwen-spectest <first.gguf> <prompt> <steps> <ndraft>` must print
`spectest OK (same tokens)`. Result on the phone: 1.1-1.3 of 2 drafts accepted, but NOT faster: verifying 3 tokens
costs ~570 ms vs ~250 ms for one (3x the expert reads from storage). Use `-d N` to try it.
Batched prompt reading: 171-token prompt in 28 s (6 tok/s).

## Checks
- `./engine --selftest tokenizer.bin` must print `selftest OK`.
- Greedy run on stories15M must print a short, readable kids' story.
- `./engine --selftest-qwen head1.gguf` must print `selftest-qwen OK` (ids from official README-tokenizer.md).
- `./engine --gguf X.gguf` output must equal `python tools/gguf_dump.py X.gguf --tensors` (version/tensor/header_end lines).
- Test GGUFs `qwen4/head1.gguf`, `head2.gguf` = first 64 MB / 16 MB of each shard (header only).
- `unicats.h` is generated: `python tools/gen_unicats.py > unicats.h`.
- `python tools/check_map.py <shard1> <shard2>`: GGUF tensors vs official HF tensors (mapping + transforms).
- Stage 4: `./engine --qwen-dottest <first.gguf>` prints `dottest OK`; `--qwen-ppl <first.gguf> ppl.txt` must stay
  within 1% of the GALAXY_SLOW=1 value (3.879).
- Exact check of the forward pass: `GALAXY_SLOW=1 ./engine --qwen-dump ...` vs numpy reference, rel err < 1e-6
  (the fast int8 path differs by ~10% per layer, by design; its check is the perplexity test).
- Stage 3: C forward vs numpy reference (`tools/ref_forward.py`, same GGUF weights) per layer, then
  "The capital of France is" must continue with " Paris".

## Stage 3 math (per token; H = 2048, 4 hyper-connection streams, X = 4 x H)
Norm `rms1(x, w)` = x * rsqrt(mean(x^2) + 1e-6) * (1 + w). `rms(x, w)` = same with plain w.
`grp(X)` = rms1 on each 2048-slice of the 8192 vector.
GGUF facts (checked by check_map.py against official weights):
- All rms1 weights in the GGUF already hold 1 + w: the engine multiplies by the stored value.
- ssm_a = -exp(A_log). DeltaNet value heads are in tiled order: GGUF v head j = HF head 2*(j%16) + j/16,
  so in GGUF order v head j uses q/k head j % 16 (applies to v rows, z, b, a, dt, A, conv, ssm_out columns).
- attn_qkv_gate = [qkv ; z] rows; ssm_beta_alpha = [b ; a]; hc_*_down_inject = [down (256) ; inject (4)];
  indexer q_proj / k_proj = index_qk_proj split.
- Embed: e = token_embd[tok]; X = [e, e, e, e].
- 40 layers: layer 1 first adds PLE. Then twice (attn part, ffn part):
  GatedResidual: Xn = grp(X); t = silu(Wdown Xn / 4) (256); s = sigmoid(Wup t) (8192);
  m = mean over streams k of s_k * Xn_k (2048); inj = 2 * sigmoid(Winj Xn / 4) (4).
  y = block(m); X = X + inj_k * y for each stream k (X here is the un-normed input).
- Block types: layers 3, 7, ..., 39 full attention; the others Gated DeltaNet. FFN part: MoE every layer.
- End: m = GatedResidual without inject (output_hc_*); logits = output.weight m. No other final norm.
- DeltaNet: qkv = W m (q 16x128 | k 16x128 | v 32x128); z = W m (32x128); b, a (32 each).
  Causal conv over last 4 inputs per channel, w[3] = current token, then silu.
  q, k: l2norm per head (x * rsqrt(sum x^2 + 1e-6)), q *= 1/sqrt(128). v-head h uses k/q head h/2
  (HF order) = h % 16 (GGUF order).
  beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias).
  S_h (128x128): S *= exp(g); d = (v - S^T k) * beta; S += k d^T; o = S^T q.
  o = rms(o, ssm_norm) * sigmoid(z) per head (output_gate_type = sigmoid); y = Wout o.
- Full attention: Wq m gives per head [q 256 | gate 256]; k, v: 2 heads x 256.
  q, k: rms1 per head. RoPE on first 64 dims, rotate-half pairs (i, i+32), freq_i = 1e7^(-2i/64).
  Text: all 3 M-RoPE positions equal, so plain RoPE. GQA 8 q heads per kv head, scale 1/16.
  out = attn * sigmoid(gate); y = Wo out.
  QSA indexer: with <= 2048 tokens of context it selects every token, so full causal attention.
  ponytail: indexer skipped; needed only past 2048 tokens.
- MoE: p = softmax(Wr m); top 8, renormalize to sum 1; y = sum p_e * down_e(silu(gate_e m) * up_e m)
  + sigmoid(wsg . m) * shared(m).
- PLE (layer 1): ngram ids from tokens t, t-1, t-2 (eos 248044 before start; once walking back crosses an
  eos, older tokens read as eos). For n = 2, 3: mix = tok[t]*m0 ^ tok[t-1]*m1 (^ tok[t-2]*m2), int64 wrap;
  8 heads each: id = (mix mod size_h) + offset_h (non-negative mod). E = concat of 16 rows of 128 (2048).
  kn = grp_key(Wkey E); val = Wval E; qn = grp_query(X); gate_k = (kn_k . qn_k) / sqrt(2048);
  gate = sign * sqrt(max(|gate|, 1e-6)); gv_k = sigmoid(gate_k) * val; gvn = grp_conv(gv);
  X += gv + silu(conv(gvn)), conv: kernel 4, dilation 3 (taps at t-9, t-6, t-3, t; w[3] = t).
- MTP layer (blk.40) not used in stage 3.
