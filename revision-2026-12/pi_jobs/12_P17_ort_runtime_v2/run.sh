#!/bin/bash
# Job 12_P17_ort_runtime_v2 (see README.txt). v2 of job 11: job 11 had every measured cell killed by the
# memory watchdog during the 128-token prefill (the int8 export materialises full-vocabulary logits per prompt
# token). v2 uses a 16-token prompt (the smoke test and warm-up at 16 tokens fitted), arena and memory pattern off.. Runner calls: cd <jobdir> && timeout MAX_MIN bash run.sh
set -u
JD="$(cd "$(dirname "$0")" && pwd)"; R=$JD/results; mkdir -p "$R"
PY=~/e3venv/bin/python
M=$JD/model_int8.onnx
URL=https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/resolve/main/onnx/model_int8.onnx
OUT=$R/ort_runtime.jsonl
PASSES=3; REPS=3; COOL=20
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/run.log"; }
state(){ printf '%s %s' "$(vcgencmd measure_temp | tr -dc '0-9.')" "$(vcgencmd get_throttled | sed 's/.*=//')"; }
SPID=""; WPID=""
spin_up(){ if [ "$1" = any ]; then timeout 900 python3 -c "while True: pass" & SPID=$!; else timeout 900 taskset -c "$1" python3 -c "while True: pass" & SPID=$!; fi; sleep 1; }
spin_down(){ [ -n "$SPID" ] && kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; SPID=""; sleep 1; }
cleanup(){ spin_down; [ -n "$WPID" ] && kill "$WPID" 2>/dev/null; pkill -f ort_decode.py 2>/dev/null; rm -f "$M" "$M.part"; }
trap cleanup EXIT INT TERM
# memory watchdog: a Pi 5 with 2 GB that swaps hard can hang and needs a power cycle
( while sleep 1; do a=$(awk '/MemAvailable/{print $2}' /proc/meminfo); if [ "$a" -lt 204800 ]; then pkill -9 -f ort_decode.py && echo "[$(date +%H:%M:%S)] WATCHDOG kill MemAvailable=${a}kB" >> "$R/run.log"; fi; done ) & WPID=$!
rm -f "$JD/DONE"; : > "$OUT"
log "=== P4 ORT runtime: passes=$PASSES reps=$REPS governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) ==="
if [ ! -s "$M" ]; then
  curl -sSL --retry 5 --retry-delay 20 --connect-timeout 30 -o "$M.part" "$URL" && mv "$M.part" "$M" || { log "download failed"; exit 2; }
fi
echo "$(basename "$M") bytes=$(stat -c %s "$M") sha256=$(sha256sum "$M" | cut -d' ' -f1) url=$URL" | tee "$R/model_info.txt" >> "$R/run.log"
"$PY" "$JD/ort_decode.py" --model "$M" --threads 4 --smoke > "$R/smoke.json" 2>>"$R/run.log" || { log "smoke failed (see run.log)"; exit 3; }
cat "$R/smoke.json" >> "$R/run.log"; sleep "$COOL"
for pass in $(seq 1 "$PASSES"); do
  order=$(python3 -c "
import random
random.seed(4400 + $pass)
a = ['T1', 'T2', 'T3', 'T4', 'A_t3', 'B_t3_loaded', 'D_t4_loaded']
random.shuffle(a); print(' '.join(a))")
  log "pass $pass order: $order"; pos=0
  for arm in $order; do
    pos=$((pos + 1))
    case $arm in
      T*) th=${arm#T}; pin=""; spin=none ;;
      A_t3) th=3; pin="taskset -c 0-2"; spin=none ;;
      B_t3_loaded) th=3; pin="taskset -c 0-2"; spin=3 ;;
      D_t4_loaded) th=4; pin=""; spin=any ;;
    esac
    l1=$(cut -d' ' -f1 /proc/loadavg)
    [ "$spin" != none ] && spin_up "$spin"
    pre=$(state)
    res=$($pin "$PY" "$JD/ort_decode.py" --model "$M" --threads "$th" --reps "$REPS" --prompt 16 --warm 8 2>>"$R/run.log"); rc=$?
    post=$(state)
    [ "$spin" != none ] && spin_down
    python3 - "$arm" "$th" "$spin" "$pass" "$pos" "$pre" "$post" "$l1" "$rc" "$res" >> "$OUT" <<'PY'
import json, sys, time
arm, th, spin, p, pos, pre, post, l1, rc, res = sys.argv[1:11]
pt, pth = pre.split(); qt, qth = post.split()
row = {"arm": arm, "threads": int(th), "spinner": spin, "pass": int(p), "position_in_pass": int(pos),
       "load1_pre": float(l1), "temp_pre_C": float(pt), "temp_post_C": float(qt), "throttled_pre": pth,
       "throttled_post": qth, "rc": int(rc), "read_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
try: row.update(json.loads(res.strip().splitlines()[-1]))
except Exception as e: row["error"] = "no result: %s" % e
print(json.dumps(row))
PY
    log "  $arm t=$th pass=$pass pos=$pos rc=$rc pre=[$pre] post=[$post]"
    sleep "$COOL"
  done
done
python3 - "$OUT" > "$R/summary.txt" <<'PY'
import json, sys, statistics as st, collections
d = collections.defaultdict(list)
for l in open(sys.argv[1]):
    r = json.loads(l)
    for x in r.get("reps", []): d[r["arm"]].append(x["decode_tok_s"])
for k in sorted(d):
    v = d[k]; m = st.mean(v); print(k, "decode tok/s median=%.2f cv=%.1f%% n=%d" % (st.median(v), 100 * st.pstdev(v) / m, len(v)))
PY
grep -q decode_tok_s "$OUT" || { log "no measured cell survived; not writing DONE"; exit 4; }
log "=== DONE ==="; date > "$JD/DONE"
