#!/usr/bin/env bash
# Start the kao web app: talk to Moshi and watch AURA-1.3B render its face.
#   ./start.sh                 three L40S on your Modal account (default; about $5.9 per hour while running)
#   ./start.sh --mock          local mock server, no GPU and no model (for working on the page)
#   ./start.sh --max-minutes N stop on its own after N minutes (default 60)
#   ./start.sh --chunk base    1 s face chunks as released (default fpb2w2: 0.5 s chunks, less lag)
# Ctrl-C stops everything; on Modal the GPUs are released when this script exits.
set -euo pipefail
cd "$(dirname "$0")"

MODE=modal; MAX_MIN=60; CHUNK=fpb2w2
while [ $# -gt 0 ]; do
  case "$1" in
    --modal) MODE=modal ;;
    --mock) MODE=mock ;;
    --max-minutes) MAX_MIN="$2"; shift ;;
    --chunk) CHUNK="$2"; shift ;;
    -h|--help) sed -n 2,7p "$0"; exit 0 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
  shift
done

VENV=.venv
PY="$VENV/bin/python"
[ -x "$PY" ] || { echo "no $VENV: create it first (uv venv; uv pip install modal numpy aiohttp pillow)"; exit 1; }
PIDS=""
cleanup() {
  for p in $PIDS; do pkill -P "$p" 2>/dev/null || true; kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
  # A `modal serve` killed from a script can leave its ephemeral app (and the GPUs) running: stop it by id.
  if [ -n "${LOG:-}" ] && [ -f "$LOG" ]; then
    local id
    id=$(grep -oE 'ap-[A-Za-z0-9]{10,}' "$LOG" | head -1 || true)
    if [ -n "$id" ]; then
      "$VENV/bin/modal" app stop -y "$id" >/dev/null 2>&1 || true
      echo "stopped Modal app $id"
    fi
  fi
  PIDS=""; LOG=""
}
trap cleanup EXIT INT TERM HUP
open_url() {
  if command -v open >/dev/null 2>&1; then open "$1"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$1" >/dev/null 2>&1
  else echo "open this in your browser: $1"; fi
}
wait_ready() {  # wait_ready <health url> <server pid> <label>
  local url="$1" pid="$2" label="$3" t0=$SECONDS s
  until curl -sf --max-time 20 "$url" >/dev/null 2>&1; do
    s=$((SECONDS - t0))
    kill -0 "$pid" 2>/dev/null || { echo; [ -n "${LOG:-}" ] && tail -30 "$LOG"; echo "server exited"; exit 1; }
    if [ $s -gt 900 ]; then echo; echo "no answer after 15 minutes${LOG:+ (log: $LOG)}; stopping."; exit 1; fi
    if [ -t 1 ]; then printf "\r\033[K  %s  %d:%02d" "$label" $((s / 60)) $((s % 60)); fi
    sleep 3
  done
  s=$((SECONDS - t0))
  if [ -t 1 ]; then printf "\r\033[K"; fi
  echo "  $label: done in $((s / 60)):$(printf %02d $((s % 60)))"
}

case "$CHUNK" in fpb2w2|base) ;; *) echo "--chunk must be fpb2w2 or base"; exit 2 ;; esac

if [ "$MODE" = mock ]; then
  nice -n 10 "$PY" app/mock_server.py --port 8770 --chunk "$CHUNK" &
  SERVER=$!; PIDS="$SERVER"
  wait_ready http://127.0.0.1:8770/api/health "$SERVER" "starting the mock server"
  URL="http://127.0.0.1:8770/"
else
  TOKEN=$("$PY" -c 'import secrets; print(secrets.token_urlsafe(16))')
  LOG=$(mktemp -t kao-app.XXXX)
  KAO_TOKEN="$TOKEN" KAO_CHUNK="$CHUNK" "$VENV/bin/modal" serve app/modal_app.py >"$LOG" 2>&1 &
  SERVER=$!; PIDS="$SERVER"
  REMOTE=""
  until [ -n "$REMOTE" ]; do
    sleep 2
    if ! kill -0 "$SERVER" 2>/dev/null; then cat "$LOG"; echo "modal serve exited"; exit 1; fi
    REMOTE=$(grep -oE 'https://[A-Za-z0-9.-]+\.modal\.run' "$LOG" | head -1 || true)
  done
  echo "starting three L40S on your Modal account: $REMOTE (log: $LOG)"
  echo "(loading Moshi and compiling AURA takes a few minutes)"
  wait_ready "$REMOTE/api/health" "$SERVER" "starting the model server"
  URL="$REMOTE/?token=$TOKEN"
fi

# hard stop after MAX_MIN minutes, so a forgotten terminal cannot run up a bill
( sleep $((MAX_MIN * 60)); echo; echo "reached --max-minutes $MAX_MIN; stopping."; kill "$SERVER" 2>/dev/null ) &
PIDS="$PIDS $!"

echo "ready: $URL"
echo "Ctrl-C to stop (stops on its own after $MAX_MIN minutes)."
open_url "$URL"
wait "$SERVER" || true
