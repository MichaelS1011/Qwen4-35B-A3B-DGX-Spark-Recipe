#!/bin/bash
# Reproduces the prose sweep in section 5.7 (the "prose profile").
#
# Restarts one bench instance per flag combination, runs bench_ref.py on the
# prose prompt (1 warm-up + 3 measured runs) and stops the instance again.
# The production unit on :8000 is stopped for the duration and started again
# afterwards - the bench needs the RAM and the bandwidth.
#
# Usage:  ./sweep_prose.sh
# Env:    BIN, MODEL, MMPROJ, DRAFT, OUT (defaults below), PORT=8021
#
# Roughly 12 minutes for the eleven combinations listed. Every run is
# temperature=0, thinking off, 400 generated tokens. Each session is n=3;
# the profile rows in 5.7 rest on several sessions, so run the script twice.

set -u

BIN=${BIN:-$HOME/llama-qwen4/build/bin/llama-server}
MODEL=${MODEL:-$HOME/models/Qwen4-35B-A3B/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf}
MMPROJ=${MMPROJ:-$HOME/models/Qwen4-35B-A3B/mmproj-F16.gguf}
DRAFT=${DRAFT:-$HOME/models/qwen4-mtp/mtp-Q8-headQ2_K.gguf}
OUT=${OUT:-$HOME/sweep_prose.log}
SRVLOG=${SRVLOG:-$HOME/sweep_prose_server.log}
PORT=${PORT:-8021}
SERVICE=${SERVICE:-qwen4-llama.service}
HERE=$(cd "$(dirname "$0")" && pwd)

: > "$OUT"; : > "$SRVLOG"
SRV=""

wait_ready() {
  # /health answers 200 while the model is still loading. A one-token chat
  # request is the only honest readiness signal.
  local code i
  for i in $(seq 1 300); do
    code=$(curl -s -o /dev/null -w '%{http_code}' -m 8 \
      -H 'Content-Type: application/json' \
      -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}],"max_tokens":1}' \
      "http://127.0.0.1:$PORT/v1/chat/completions" 2>/dev/null)
    [ "$code" = "200" ] && return 0
    kill -0 "$SRV" 2>/dev/null || return 2
    sleep 2
  done
  return 1
}

start_srv() {
  local n=$1 p=$2
  "$BIN" -m "$MODEL" --mmproj "$MMPROJ" --alias Qwen4-35B-A3B -ngl 99 \
    --ctx-size 393216 --parallel 3 --kv-unified --batch-size 4096 --ubatch-size 2048 \
    --cache-ram 24576 --jinja --flash-attn on --lazy-mode on \
    -ot per_layer_token_embd=CPU --spec-type draft-mtp \
    --spec-draft-n-max "$n" --spec-draft-p-min "$p" \
    --model-draft "$DRAFT" --threads 20 --host 127.0.0.1 --port "$PORT" --metrics \
    >> "$SRVLOG" 2>&1 &
  SRV=$!
  wait_ready
}

stop_srv() {
  [ -n "$SRV" ] || return 0
  kill "$SRV" 2>/dev/null
  wait "$SRV" 2>/dev/null
  SRV=""
  sleep 5
}

cleanup() { stop_srv; systemctl --user start "$SERVICE"; }
trap cleanup EXIT INT TERM

echo "### stop live $(date +%H:%M:%S)" | tee -a "$OUT"
systemctl --user stop "$SERVICE"
sleep 10

run_one() {
  set -- $1
  N=$1; P=$2
  echo "### combo n=$N p=$P $(date +%H:%M:%S)" | tee -a "$OUT"
  start_srv "$N" "$P"
  rc=$?
  if [ "$rc" != 0 ]; then
    echo "### START FAILED rc=$rc n=$N p=$P" | tee -a "$OUT"
    tail -5 "$SRVLOG" >> "$OUT"
    stop_srv
    return
  fi
  echo "### ready $(date +%H:%M:%S)" | tee -a "$OUT"
  sleep 2
  python3 "$HERE/bench_ref.py" "$PORT" prose 1 >> "$OUT" 2>&1
  python3 "$HERE/bench_ref.py" "$PORT" prose 3 >> "$OUT" 2>&1
  stop_srv
}

# first table: n_max sweep
for combo in "5 0.3" "4 0.3" "3 0.3" "2 0.3" "1 0.3" "2 0.5" "3 0.5"; do
  run_one "$combo"
done

# second table: p_min sweep at n_max 2
for combo in "2 0.35" "2 0.38" "2 0.4" "2 0.45"; do
  run_one "$combo"
done

echo "### start live $(date +%H:%M:%S)" | tee -a "$OUT"
systemctl --user start "$SERVICE"
for i in $(seq 1 120); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}' \
    "http://127.0.0.1:8000/v1/chat/completions" 2>/dev/null)
  [ "$code" = "200" ] && break
  sleep 2
done
echo "### live chat http=$code $(date +%H:%M:%S)" | tee -a "$OUT"
echo "### done $(date +%H:%M:%S)" | tee -a "$OUT"
