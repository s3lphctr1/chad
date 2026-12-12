#!/data/data/com.termux/files/usr/bin/sh
# One-time (and update) install inside Termux: copies the assistant from the Download folder into ~/galaxy,
# makes the "Chad" Termux:Widget icon (a background task: no terminal window), and runs a short speed test. Results: /sdcard/Download/galaxy_check.log
G=$HOME/galaxy
D=/sdcard/Download/galaxy_assistant
LOG=/sdcard/Download/galaxy_check.log
{
  mkdir -p "$G" "$HOME/.shortcuts/tasks"
  rm -rf "$G/assistant" && cp -r "$D" "$G/assistant" && echo "assistant copied"
  cp /sdcard/Download/galaxy_engine "$G/engine" && chmod +x "$G/engine" && echo "engine copied"
  cp "$G/assistant/start.sh" "$G/start.sh"
  rm -f "$HOME/.shortcuts/Galaxy" "$HOME/.shortcuts/tasks/Galaxy"  # old names (renamed to Chad)
  cp "$G/assistant/launch.sh" "$HOME/.shortcuts/tasks/Chad"
  chmod +x "$HOME/.shortcuts/tasks/Chad" && echo "icon made"
  printf '#!/data/data/com.termux/files/usr/bin/sh\ncd ~/galaxy && exec python -m assistant.remind\n' > "$G/remind.sh"
  chmod +x "$G/remind.sh"
  termux-job-scheduler --job-id 1 --script "$G/remind.sh" --period-ms 900000 --persisted true --battery-not-low false \
    && echo "reminder job set (every 15 minutes)"
  # reminders need the termux-api package AND the Termux:API app; a test notification proves both
  if timeout 15 termux-notification --id chad-setup --title "Chad" --content "Setup test: reminders can reach you"; then
    # ponytail: exit 0 even when Android blocks Termux:API notifications (seen 2026-12-11), so the user must look
    echo "test notification sent. Did not see it? Settings > Apps > Termux:API > Notifications: allow"
  else
    echo "WARNING: notifications do not work. Run: pkg install termux-api, and install the Termux:API app"
  fi
  echo "speed test:"
  cd "$G" && ./engine --qwen /data/local/tmp/galaxy/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -n 16 2>&1 | tail -3
  echo "setup done"
} > "$LOG" 2>&1
echo "Done. You can go back to the chat with Claude."
