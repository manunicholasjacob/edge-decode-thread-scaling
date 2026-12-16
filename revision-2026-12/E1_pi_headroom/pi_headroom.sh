#!/bin/bash
# E1, P17 revision (3 Dec 2026): does occupying a spare core on HOMOGENEOUS cores
# reproduce the laptop's oversubscription spread?
#
# Answers TPDS R1 comment 4 and the AE: "To establish that heterogeneous cores are
# necessary for the variability, apply a comparable spare-core load on the Pi or
# qualify that conclusion." This is the Pi analogue of the laptop headroom test
# (headroom_test.sh, Table III): same model file (sha256 74a4da8c...), same
# llama-bench settings (-p 128 -n 128 -r 10), arms permuted per pass.
#
# Arms (Raspberry Pi 5, four Cortex-A76 cores):
#   A_t3_free     3 threads masked to cores 0-2 (--cpu-strict 1), core 3 idle
#   B_t3_loaded   same, with one busy-loop spinner pinned to core 3
#   C_t4_free     4 threads unmasked, nothing else running (0 cores spare)
#   D_t4_loaded   4 threads unmasked plus one unpinned spinner (5 runnable on 4 cores)
#   U_t3_free     3 threads unmasked, nothing else (masked vs unmasked baseline)
#
# Safety (Pi rules): one job, nohup, preflight on load average, spinners are
# self-limiting (timeout) and killed by PID, completion sentinel written at end.
set -u
BIN=~/llm/llama.cpp/build/bin
M=~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
WORK=~/p17rev/e1
OUT=$WORK/pi_headroom.jsonl
PASSES=4
REPS=10
COOL=30
mkdir -p "$WORK"
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$WORK/run.log"; }

load1=$(cut -d' ' -f1 /proc/loadavg)
if python3 -c "import sys; sys.exit(0 if float('$load1') < 0.5 else 1)"; then :; else
  log "PREFLIGHT FAIL: load average $load1"; exit 1; fi
BYTES=$(stat -c %s "$M"); SHA=$(sha256sum "$M" | cut -d' ' -f1)
: > "$OUT"; rm -f "$WORK/DONE"
log "=== E1 pi headroom: bytes=$BYTES sha=${SHA:0:12} passes=$PASSES reps=$REPS ==="

state(){ printf '%s %s' "$(vcgencmd measure_temp | tr -dc '0-9.')" "$(vcgencmd get_throttled | sed 's/.*=//')"; }

SPID=""
spin_up(){   # $1 = taskset core list or "any"
  if [ "$1" = "any" ]; then
    timeout 900 python3 -c "while True: pass" & SPID=$!
  else
    timeout 900 taskset -c "$1" python3 -c "while True: pass" & SPID=$!
  fi
  sleep 1
}
spin_down(){ [ -n "$SPID" ] && kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; SPID=""; sleep 1; }
trap 'spin_down' EXIT INT TERM

run_arm(){   # arm threads maskarg spinmode pass pos
  local arm=$1 th=$2 mask=$3 spin=$4 pass=$5 pos=$6 pre post load_pre
  load_pre=$(cut -d' ' -f1 /proc/loadavg)
  [ "$spin" != "none" ] && spin_up "$spin"
  pre=$(state)
  if [ "$mask" = "none" ]; then
    "$BIN/llama-bench" -m "$M" -p 128 -n 128 -t "$th" -r "$REPS" -o json > "$WORK/c_${arm}_${pass}.json" 2>>"$WORK/run.log"
  else
    "$BIN/llama-bench" -m "$M" -p 128 -n 128 -t "$th" -r "$REPS" -C "$mask" --cpu-strict 1 -o json > "$WORK/c_${arm}_${pass}.json" 2>>"$WORK/run.log"
  fi
  post=$(state)
  [ "$spin" != "none" ] && spin_down
  python3 - "$WORK/c_${arm}_${pass}.json" "$arm" "$th" "$mask" "$spin" "$pass" "$pos" "$BYTES" "$SHA" "$pre" "$post" "$load_pre" >> "$OUT" <<'PY'
import json, sys, statistics as st, time
f, arm, th, mask, spin, p, pos, byts, sha, pre, post, lp = sys.argv[1:13]
pt, pth = pre.split(); qt, qth = post.split()
try: rows = json.load(open(f))
except Exception as e:
    print(json.dumps({"arm": arm, "pass": int(p), "error": str(e)})); raise SystemExit
for r in rows:
    s = r.get("samples_ts") or []
    print(json.dumps({"arm": arm, "threads": r["n_threads"], "cpu_mask": mask, "spinner": spin,
        "pass": int(p), "position_in_pass": int(pos),
        "phase": "decode" if r.get("n_gen", 0) > 0 else "prefill",
        "bytes": int(byts), "sha256": sha, "build": r.get("build_commit"),
        "load1_pre": float(lp), "temp_pre_C": float(pt), "temp_post_C": float(qt),
        "throttled_pre": pth, "throttled_post": qth, "read_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "reps": len(s), "tok_s_mean": r["avg_ts"], "tok_s_stddev": r.get("stddev_ts"),
        "tok_s_median": st.median(s) if s else None, "tok_s_min": min(s) if s else None,
        "samples_ts": s}))
PY
  log "  $arm pass=$pass pos=$pos pre=[$pre] post=[$post]"
}

for pass in $(seq 1 "$PASSES"); do
  order=$(python3 -c "
import random
random.seed(1700 + $pass)
a = ['A_t3_free', 'B_t3_loaded', 'C_t4_free', 'D_t4_loaded', 'U_t3_free']
random.shuffle(a); print(' '.join(a))")
  log "pass $pass order: $order"
  pos=0
  for arm in $order; do
    pos=$((pos + 1))
    case "$arm" in
      A_t3_free)   run_arm "$arm" 3 0x7 none "$pass" "$pos" ;;
      B_t3_loaded) run_arm "$arm" 3 0x7 3 "$pass" "$pos" ;;
      C_t4_free)   run_arm "$arm" 4 none none "$pass" "$pos" ;;
      D_t4_loaded) run_arm "$arm" 4 none any "$pass" "$pos" ;;
      U_t3_free)   run_arm "$arm" 3 none none "$pass" "$pos" ;;
    esac
    sleep "$COOL"
  done
done
log "=== E1 DONE ==="
date > "$WORK/DONE"
