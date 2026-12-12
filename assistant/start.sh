#!/data/data/com.termux/files/usr/bin/sh
# Chad assistant: start it from Termux or the "Chad" Termux:Widget shortcut. Close it with Ctrl+C.
# Keeps the phone awake while running; restarts after a crash, at most 3 times in 5 minutes.
G=$HOME/galaxy
M=/data/local/tmp/galaxy/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
# Cache-aware routing (SPEC stage 4): ~1.7x faster, <1% worse perplexity (measured 2026-12-11)
export GALAXY_CACHE_KEEP=${GALAXY_CACHE_KEEP:-4} GALAXY_CACHE_BIAS=${GALAXY_CACHE_BIAS:-1}
termux-wake-lock
trap 'termux-wake-unlock' EXIT
trap 'exit 130' INT TERM HUP  # dash runs the EXIT trap only on a normal exit
cd "$G" || exit 1
n=0
since=$(date +%s)
while :; do
    python -m assistant.server --engine "$G/engine" --model "$M"
    code=$?
    [ "$code" -eq 0 ] || [ "$code" -eq 130 ] && break  # normal stop or Ctrl+C
    now=$(date +%s)
    if [ $((now - since)) -gt 300 ]; then n=0; since=$now; fi
    n=$((n + 1))
    if [ "$n" -ge 3 ]; then echo "Chad stopped after 3 crashes in 5 minutes."; break; fi
    echo "Chad crashed (exit $code). Restarting in 3 seconds ..."
    sleep 3
done
