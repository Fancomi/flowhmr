#!/usr/bin/env bash
# Read-only shuttle dashboard (detectors referenced from the dinov3 repo, trajectory layer,
# generator runs). Usage: scripts/dashboard.sh start|stop|restart|status|once
#   PORT (default 8010) and HOST (default 0.0.0.0) override configs/dashboard.json.
#   once = collect one snapshot and print the /api/dashboard JSON to stdout.
# pid + log live in runs/dashboard/ of this repo. Never writes bytecode (the dinov3 server module
# is imported from its repo and must leave no __pycache__ there).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/root/miniconda3/envs/dyh312_env/bin/python}
PORT=${PORT:-8010}
HOST=${HOST:-0.0.0.0}
DIR=runs/dashboard
PID=$DIR/dashboard.pid
LOG=$DIR/dashboard.log
export PYTHONDONTWRITEBYTECODE=1

running() { [[ -f $PID ]] && kill -0 "$(cat "$PID")" 2>/dev/null; }

start() {
  if running; then echo "already running: pid $(cat "$PID") · http://$HOST:$PORT/"; return 0; fi
  mkdir -p "$DIR"
  setsid nohup "$PY" -B scripts/dashboard_server.py --host "$HOST" --port "$PORT" >>"$LOG" 2>&1 < /dev/null &
  echo $! > "$PID"
  for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      echo "started: pid $(cat "$PID") · http://$HOST:$PORT/ · log $LOG"; return 0
    fi
    running || { echo "failed to start; see $LOG" >&2; tail -20 "$LOG" >&2; rm -f "$PID"; return 1; }
    sleep 1
  done
  echo "started (pid $(cat "$PID")) but /health not answering yet; see $LOG" >&2
}

stop() {
  if ! running; then echo "not running"; rm -f "$PID"; return 0; fi
  local p; p=$(cat "$PID")
  kill "$p"
  for _ in $(seq 1 20); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
  kill -0 "$p" 2>/dev/null && kill -9 "$p"
  rm -f "$PID"; echo "stopped pid $p"
}

status() {
  if running; then
    echo "running: pid $(cat "$PID") · http://$HOST:$PORT/"
    curl -fsS "http://127.0.0.1:$PORT/health" && echo
  else
    echo "not running"; return 1
  fi
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  once|--once) exec "$PY" -B scripts/dashboard_server.py --once ;;
  *) echo "usage: $0 start|stop|restart|status|once" >&2; exit 2 ;;
esac
