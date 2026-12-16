#!/bin/bash
# E3, P17 revision (3 Dec 2026): an implemented and evaluated remedy, using knobs the
# runtime already has. llama-server takes -t (threads for single-token decode) and
# -tb (threads for batched prompt processing). The paper's prefill/decode contrast
# implies a phase split: prefill on every core, decode at its own optimum.
#
# Answers TPDS R3 point 3 and the AE ("an implemented and evaluated scheduling remedy"),
# and R1 point 2 ("claims about interactive latency targets would need per-token latency
# measurements"): requests are streamed and every token's arrival time is recorded,
# so per-token latency percentiles come from measurement, not from run averages.
#
# Raspberry Pi 5, Qwen2.5-0.5B Q4_K_M (sha256 74a4da8c...). Configurations:
#   t4_tb4  uniform 4 threads (the runtime default on this board)
#   t3_tb3  uniform 3 threads (the decode optimum, applied to both phases)
#   t3_tb4  phase split: prefill 4, decode 3
#   t2_tb4  phase split: prefill 4, decode 2 (the energy-leaning choice)
# Per pass the configurations run in a seeded permutation; each gets a fresh server,
# one warm-up request, then N measured requests (512-token prompt, 128 generated
# tokens, ignore_eos, cache_prompt false so every request pays its prefill).
set -u
BIN=~/llm/llama.cpp/build/bin
M=~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
WORK=~/p17rev/e3
OUT=$WORK/pi_phase_split.jsonl
PASSES=3
NREQ=8
PORT=18617
COOL=20
mkdir -p "$WORK"
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$WORK/run.log"; }
load1=$(cut -d' ' -f1 /proc/loadavg)
python3 -c "import sys; sys.exit(0 if float('$load1') < 0.8 else 1)" || { log "PREFLIGHT FAIL: load $load1"; exit 1; }
SHA=$(sha256sum "$M" | cut -d' ' -f1)
: > "$OUT"; rm -f "$WORK/DONE"
log "=== E3 phase split: sha=${SHA:0:12} passes=$PASSES nreq=$NREQ ==="
SPID=""
stop_server(){ [ -n "$SPID" ] && kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; SPID=""; sleep 2; }
trap 'stop_server' EXIT INT TERM

for pass in $(seq 1 "$PASSES"); do
  order=$(python3 -c "
import random
random.seed(3700 + $pass)
a = ['t4_tb4', 't3_tb3', 't3_tb4', 't2_tb4']
random.shuffle(a); print(' '.join(a))")
  log "pass $pass order: $order"
  pos=0
  for cfg in $order; do
    pos=$((pos + 1))
    t=$(echo "$cfg" | sed 's/t\([0-9]\)_tb\([0-9]\)/\1/'); tb=$(echo "$cfg" | sed 's/t\([0-9]\)_tb\([0-9]\)/\2/')
    "$BIN/llama-server" -m "$M" -t "$t" -tb "$tb" -c 2048 -np 1 --port "$PORT" --host 127.0.0.1 \
        --no-webui > "$WORK/server_${cfg}_${pass}.log" 2>&1 &
    SPID=$!
    for k in $(seq 1 60); do
      curl -s "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q ok && break; sleep 1; done
    python3 "$WORK/client.py" "$PORT" "$cfg" "$t" "$tb" "$pass" "$pos" "$NREQ" "$SHA" >> "$OUT" 2>>"$WORK/run.log"
    stop_server
    log "  $cfg pass=$pass pos=$pos temp=$(vcgencmd measure_temp | tr -dc '0-9.') thr=$(vcgencmd get_throttled | sed 's/.*=//')"
    sleep "$COOL"
  done
done
log "=== E3 DONE ==="
date > "$WORK/DONE"
