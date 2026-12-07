#!/usr/bin/env bash
# LiveKit path end to end without GPUs: app/modal_mock.py (echo voice + synthetic face, one CPU container) and
# headless Chrome (muted) joining with ?transport=lk; then stop the app by id. Cents.
#   caffeinate -i -m scripts/lk_mock_smoke.sh [seconds] [out.json]
set -uo pipefail
cd "$(dirname "$0")/.."
S="${1:-25}"; OUT="${2:-}"
LOG=$(mktemp -t kao-lkmock.XXXX)
.venv/bin/modal serve app/modal_mock.py >"$LOG" 2>&1 &
SERVER=$!
( sleep 900; kill "$SERVER" 2>/dev/null ) & WD=$!
stop() {
  kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; pkill -P "$WD" 2>/dev/null; kill "$WD" 2>/dev/null
  ID=$(grep -oE 'ap-[A-Za-z0-9]{10,}' "$LOG" | head -1)
  [ -n "$ID" ] && .venv/bin/modal app stop -y "$ID" >/dev/null 2>&1 && echo "stopped Modal app $ID"
  echo "server log: $LOG"
}
trap stop EXIT
URL=""
until [ -n "$URL" ]; do sleep 2; kill -0 "$SERVER" 2>/dev/null || { tail -30 "$LOG"; exit 1; }
  URL=$(grep -oE 'https://[A-Za-z0-9.-]+\.modal\.run' "$LOG" | head -1 || true); done
until curl -sf --max-time 30 "$URL/api/health" >/dev/null; do sleep 3; done
echo "mock healthy: $URL"
.venv/bin/python scripts/browser_smoke.py --server "$URL" --seconds "$S" --transport lk ${EXTRA:+--extra "$EXTRA"} ${OUT:+--out "$OUT"}
