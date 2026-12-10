#!/data/data/com.termux/files/usr/bin/sh
# Chad icon (Termux:Widget background task, ~/.shortcuts/tasks/Chad): start Chad if it is not running,
# then open its screen. Test hooks: GALAXY_URL, GALAXY_START, GALAXY_OPEN, GALAXY_PY, GALAXY_WAIT.
URL=${GALAXY_URL:-http://127.0.0.1:8765}
START=${GALAXY_START:-sh $HOME/galaxy/start.sh}
OPEN=${GALAXY_OPEN:-termux-open-url}
PY=${GALAXY_PY:-python}
WAIT=${GALAXY_WAIT:-180}
LOCK=$HOME/.galaxy/launch.lock

up() { "$PY" -c "import sys,urllib.request; urllib.request.urlopen(sys.argv[1] + '/api/health', timeout=2)" "$URL" 2>/dev/null; }
say() { echo "$1"; command -v termux-toast > /dev/null && termux-toast "$1"; }

if ! up; then
    mkdir -p "$HOME/.galaxy"
    # a lock whose launcher is gone (Android killed it) does not count; one without a pid yet counts for a minute
    if [ -f "$LOCK/pid" ]; then
        kill -0 "$(cat "$LOCK/pid")" 2> /dev/null || rm -rf "$LOCK"
    elif [ -d "$LOCK" ] && [ -n "$(find "$LOCK" -maxdepth 0 -mmin +1)" ]; then
        rm -rf "$LOCK"
    fi
    if mkdir "$LOCK" 2> /dev/null; then  # only one tap starts Chad; the others just wait
        echo $$ > "$LOCK/pid"
        trap 'rm -rf "$LOCK"' EXIT
        say "Chad is starting"
        nohup $START > "$HOME/.galaxy/galaxy.log" 2>&1 &
    fi
    n=0
    until up; do
        n=$((n + 1))
        if [ "$n" -ge "$WAIT" ]; then
            say "Chad did not start, see ~/.galaxy/galaxy.log"
            exit 1
        fi
        sleep 1
    done
fi
$OPEN "$URL/"
