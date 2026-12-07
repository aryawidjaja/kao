#!/usr/bin/env bash
# One bounded smoke test of the web app on Modal (3x L40S, about $5.9/h): start app/modal_app.py, wait for health,
# stream a LibriSpeech clip as the caller with app/test_client.py, save the client's JSON, then stop the app by id
# and list Modal apps. Also a slow-link run (600 kbit/s down) and a headless-Chrome call. Hard stop after 20 minutes.
#   scripts/app_smoke.sh [fpb2w2|base] [seconds]      e.g. scripts/app_smoke.sh fpb2w2 20
set -uo pipefail
cd "$(dirname "$0")/.."
CHUNK="${1:-fpb2w2}"; SECONDS_STREAM="${2:-20}"
case "$CHUNK" in fpb2w2|base) ;; *) echo "chunk must be fpb2w2 or base"; exit 2 ;; esac
OUT="results/app_smoke_$(TZ=Asia/Jakarta date +%Y%m%d_%H%M)_${CHUNK}.json"
LOG=$(mktemp -t kao-smoke.XXXX)
TOKEN=$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(16))')
T0=$SECONDS
KAO_TOKEN="$TOKEN" KAO_CHUNK="$CHUNK" .venv/bin/modal serve app/modal_app.py >"$LOG" 2>&1 &
SERVER=$!
( sleep 1200; echo "WATCHDOG: 20 min reached, stopping" >>"$LOG"; kill "$SERVER" 2>/dev/null ) &
WD=$!
stop() {
  kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null
  pkill -P "$WD" 2>/dev/null; kill "$WD" 2>/dev/null
  ID=$(grep -oE 'ap-[A-Za-z0-9]{10,}' "$LOG" | head -1)
  # killing `modal serve` from a script can leave the ephemeral app and its GPUs running: stop it explicitly
  [ -n "$ID" ] && .venv/bin/modal app stop -y "$ID" >/dev/null 2>&1 && echo "stopped Modal app $ID"
  echo "server log: $LOG"
  .venv/bin/modal app list 2>&1 | grep -A2 "kao-app" | head -6
}
trap stop EXIT
REMOTE=""
until [ -n "$REMOTE" ]; do
  sleep 2
  kill -0 "$SERVER" 2>/dev/null || { echo "modal serve exited"; tail -40 "$LOG"; exit 1; }
  REMOTE=$(grep -oE 'https://[A-Za-z0-9.-]+\.modal\.run' "$LOG" | head -1 || true)
done
echo "url after $((SECONDS - T0)) s: $REMOTE"
until curl -sf --max-time 30 "$REMOTE/api/health" >/dev/null; do
  kill -0 "$SERVER" 2>/dev/null || { echo "modal serve exited"; tail -60 "$LOG"; exit 1; }
  if [ $((SECONDS - T0)) -gt 1020 ]; then echo "server not ready after 17 min"; tail -80 "$LOG"; exit 1; fi
  sleep 5
done
echo "healthy after $((SECONDS - T0)) s"
grep -E "face JPEG path|face ready|Moshi ready" "$LOG"
.venv/bin/python app/test_client.py --server "$REMOTE" --token "$TOKEN" --seconds "$SECONDS_STREAM" --tail 6 --out "$OUT"
RC=$?
echo "test_client exit $RC, $((SECONDS - T0)) s since start; result $OUT"
# the 2026-11-29 failure: a link carrying ~600 kbit/s down, voice as Opus (as browsers get it). Voice must stay on
# time; video steps down or drops.
SLOW="${OUT%.json}_slow600k.json"
.venv/bin/python app/test_client.py --server "$REMOTE" --token "$TOKEN" --seconds "$SECONDS_STREAM" --tail 6 \
  --down-kbps 600 --opus --out "$SLOW"
RC2=$?
echo "slow-link test_client exit $RC2; result $SLOW"
# a real browser (Opus via WebCodecs, the page's own adaptive delay), clip as the microphone
BR="${OUT%.json}_chrome.json"
.venv/bin/python scripts/browser_smoke.py --server "$REMOTE" --token "$TOKEN" --seconds "$SECONDS_STREAM" --out "$BR"
RC3=$?
echo "browser exit $RC3; result $BR; $((SECONDS - T0)) s since start"
exit $(( RC || RC2 || RC3 ))
