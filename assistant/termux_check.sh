#!/data/data/com.termux/files/usr/bin/sh
# Task 1 check, run inside Termux: can Termux read the model in /data/local/tmp/galaxy, and run the engine?
# Writes the results to /sdcard/Download/galaxy_check.log (read by the PC over adb).
LOG=/sdcard/Download/galaxy_check.log
SRC=/data/local/tmp/galaxy
M1=$SRC/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
G=$HOME/galaxy
{
  echo "user: $(id)"
  echo "python: $(python3 --version 2>&1)"
  printf "model magic: "; head -c 4 "$M1" 2>&1; echo
  mkdir -p "$G"
  cp /sdcard/Download/galaxy_engine "$G/engine" 2>&1 && chmod +x "$G/engine"
  cp /sdcard/Download/galaxy_head1.gguf "$G/head1.gguf" 2>&1
  echo "engine selftest: $(cd "$G" && ./engine --selftest-qwen head1.gguf 2>&1 | tail -1)"
  echo "free space in home: $(df -h "$HOME" | tail -1)"
  echo "check done"
} > "$LOG" 2>&1
echo "Done. You can go back to the chat with Claude."
