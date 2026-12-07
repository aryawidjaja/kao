#!/usr/bin/env bash
# A/B of the face codec on one live server (3x L40S on Modal, about $5.9/h; hard stop after 25 minutes):
# JPEG (one image per frame) vs H.264 (app/face_codec.py). One server, so both see the same GPUs and the same hour of
# network; calls alternate J H J H so a slow drift in the link does not favour either. Then a 600 kbit/s link
# (the 2026-11-29 failure) for each, and a real Chrome call for each. 8 calls of SECONDS each.
#   caffeinate -i -m scripts/h264_ab.sh [seconds]          PLAN=flow ... for the flow-control A/B (F fixed vs A adaptive)
set -uo pipefail
cd "$(dirname "$0")/.."
S="${1:-25}"
STAMP=$(TZ=Asia/Jakarta date +%Y%m%d_%H%M)
PRE="results/$(case "${PLAN:-codec}" in flow) echo flowab;; diag) echo diag;; all) echo ab;; lk) echo lkab;; chrome) echo chrome${KAO_STEPS:+_s$KAO_STEPS};; *) echo h264ab;; esac)_${STAMP}"
LOG=$(mktemp -t kao-h264ab.XXXX)
TOKEN=$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(16))')
T0=$SECONDS
# Serve a frozen copy: `modal serve` hot-reloads (restarts the GPU container) whenever a file under app/, bench/ or
# media/ changes, and other sessions may add files there mid-run (2026-12-04 20:39 run: several restarts, invalid).
SNAP=.cache/serve_snapshot
mkdir -p "$SNAP"
rsync -a --delete --exclude __pycache__ app bench media "$SNAP"/
export KAO_GIT="$(git describe --always --dirty 2>/dev/null || echo unknown)"
KAO_TOKEN="$TOKEN" KAO_CHUNK=fpb2w2 .venv/bin/modal serve "$SNAP/app/modal_app.py" >"$LOG" 2>&1 &
SERVER=$!
( sleep 1800; echo "WATCHDOG: 30 min reached, stopping" >>"$LOG"; kill "$SERVER" 2>/dev/null ) &
WD=$!
stop() {
  kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null
  pkill -P "$WD" 2>/dev/null; kill "$WD" 2>/dev/null
  ID=$(grep -oE 'ap-[A-Za-z0-9]{10,}' "$LOG" | head -1)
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
  if [ $((SECONDS - T0)) -gt 1080 ]; then echo "server not ready after 18 min"; tail -80 "$LOG"; exit 1; fi
  sleep 5
done
echo "healthy after $((SECONDS - T0)) s"
grep -E "face JPEG path|face ready|Moshi ready|H.264" "$LOG"
RC=0
netcheck() {  # Wi-Fi channel + 20 pings before each call: a band switch or outage invalidates that call
  local ch; ch=$(system_profiler SPAirPortDataType 2>/dev/null | sed -n '/Current Network Information/,/Other Local/p' | grep -m1 "Channel" | sed 's/^ *//')
  echo "$1 $(TZ=Asia/Jakarta date +%H:%M:%S) ${ch} | $(ping -c 20 -i 0.2 -q 1.1.1.1 | tail -2 | tr '\n' ' ')" >> "${PRE}_network.txt"
}
tc() {  # tc <name> <video> [extra args]
  local name="$1" video="$2"; shift 2
  netcheck "$name"
  .venv/bin/python app/test_client.py --server "$REMOTE" --token "$TOKEN" --seconds "$S" --tail 6 --opus \
    --video "$video" --out "${PRE}_${name}.json" "$@" > "${LOG}.${name}" 2>&1
  local r=$?; RC=$((RC || r))
  echo "$name ($video $*): exit $r, $((SECONDS - T0)) s since start"
  grep -E "AssertionError" "${LOG}.${name}" | head -2
}
if [ "${PLAN:-codec}" = chrome ]; then  # N Chrome calls on the websocket (H.264), e.g. to measure a server setting
  for i in $(seq 1 "${CALLS:-2}"); do
    name="chrome_ws${i}"; netcheck "$name"
    .venv/bin/python scripts/browser_smoke.py --server "$REMOTE" --token "$TOKEN" --seconds "$S" --out "${PRE}_${name}.json" \
      > "${LOG}.${name}" 2>&1
    r=$?; RC=$((RC || r)); echo "$name: exit $r, $((SECONDS - T0)) s since start"; tail -3 "${LOG}.${name}" | grep -E "Error|assert" | head -2
    sleep 20  # the server holds the call lock while the face process resets after a call (app/server.py chat finally)
  done
  tc H1 h264  # one test_client call: per-chunk face content check (nan / px_std) and server D
  CHROME=""
elif [ "${PLAN:-codec}" = lk ]; then  # transport A/B in Chrome: websocket (H.264) vs LiveKit, interleaved
  for i in 1 2 3; do
    for tr in ${TRANSPORTS:-ws lk}; do
      name="chrome_${tr}${i}"; netcheck "$name"
      .venv/bin/python scripts/browser_smoke.py --server "$REMOTE" --token "$TOKEN" --seconds "$S" --transport "$tr" \
        --out "${PRE}_${name}.json" > "${LOG}.${name}" 2>&1
      r=$?; RC=$((RC || r)); echo "$name: exit $r, $((SECONDS - T0)) s since start"; tail -3 "${LOG}.${name}" | grep -E "Error|assert" | head -2
      [ "$tr" = lk ] && sleep 20  # LiveKit notices the closed browser after some seconds; the server is busy until then
    done
  done
  CHROME=""
elif [ "${PLAN:-codec}" = all ]; then  # codec pairs (adaptive flow), flow pairs (H.264), slow pair, Chrome both
  tc J1 jpeg; tc H1 h264; tc J2 jpeg; tc H2 h264
  tc F1 h264 --flow fixed; tc A1 h264; tc F2 h264 --flow fixed; tc A2 h264
  tc J_slow jpeg --down-kbps 600; tc H_slow h264 --down-kbps 600
  CHROME="auto jpeg"
elif [ "${PLAN:-codec}" = diag ]; then  # content check: 4 back-to-back H.264 calls, one frame per second saved to look at
  for i in 1 2 3 4; do mkdir -p "${FRAMES:-/tmp}/D$i"; tc "D$i" h264 --save-frames "${FRAMES:-/tmp}/D$i"; done
  CHROME=""
elif [ "${PLAN:-codec}" = flow ]; then  # flow-control A/B: old fixed window (F) vs adaptive (A), all H.264
  tc F1 h264 --flow fixed; tc A1 h264; tc F2 h264 --flow fixed; tc A2 h264; tc F3 h264 --flow fixed; tc A3 h264
  tc F_slow h264 --down-kbps 600 --flow fixed; tc A_slow h264 --down-kbps 600
  CHROME="auto"
else
  tc J1 jpeg; tc H1 h264; tc J2 jpeg; tc H2 h264
  tc J_slow jpeg --down-kbps 600; tc H_slow h264 --down-kbps 600
  CHROME="auto jpeg"
fi
for v in $CHROME; do
  name="chrome_$([ $v = auto ] && echo H || echo J)"
  netcheck "$name"
  .venv/bin/python scripts/browser_smoke.py --server "$REMOTE" --token "$TOKEN" --seconds "$S" --video "$v" \
    --out "${PRE}_${name}.json" > "${LOG}.${name}" 2>&1
  r=$?; RC=$((RC || r)); echo "$name: exit $r, $((SECONDS - T0)) s since start"
done
echo "results: ${PRE}_*.json"
exit $RC
