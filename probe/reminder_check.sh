#!/data/data/com.termux/files/usr/bin/sh
# Run inside Termux: which reminder ways work on this phone? Results: /sdcard/Download/chad_reminder_check.log
# 1. a phone notification now, 2. a Clock-app alarm 3 minutes from now without opening the Clock screen,
# 3. whether the 15-minute job scheduler is available.
LOG=/sdcard/Download/chad_reminder_check.log
{
  echo "notification:"
  termux-notification --id 9901 --title "Chad reminder test" --content "If you see this, notifications work." && echo "  sent"
  h=$(date -d '+3 min' +%H 2>/dev/null || date +%H); m=$(date -d '+3 min' +%M 2>/dev/null || date +%M)
  echo "alarm for $h:$m:"
  am start -a android.intent.action.SET_ALARM --ei android.intent.extra.alarm.HOUR "$(expr "$h" + 0)" \
     --ei android.intent.extra.alarm.MINUTES "$(expr "$m" + 0)" --es android.intent.extra.alarm.MESSAGE "Chad alarm test" \
     --ez android.intent.extra.alarm.SKIP_UI true 2>&1 | sed 's/^/  /'
  echo "job scheduler:"
  termux-job-scheduler --pending 2>&1 | sed 's/^/  /'
} > "$LOG" 2>&1
echo "Done. Check: a notification now, and an alarm called 'Chad alarm test' in the Clock app (it rings in 3 min)."
