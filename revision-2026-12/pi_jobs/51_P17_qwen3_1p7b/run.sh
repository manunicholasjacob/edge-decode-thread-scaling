#!/bin/bash
# Job 51_P17_qwen3_1p7b (see README.txt). Runner calls: cd <jobdir> && timeout MAX_MIN bash run.sh
set -u
JD="$(cd "$(dirname "$0")" && pwd)"; R=$JD/results; mkdir -p "$R"
BIN=~/llm/llama.cpp/build/bin
OLD=~/models/qwen2.5-1.5b-instruct-q4_0.gguf
NEW=$JD/Qwen3-1.7B-Q4_0.gguf
URL=https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_0.gguf
OUT=$R/qwen3_1p7b.jsonl
PASSES=5; REPS=5; COOL=20
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/run.log"; }
state(){ printf '%s %s' "$(vcgencmd measure_temp | tr -dc '0-9.')" "$(vcgencmd get_throttled | sed 's/.*=//')"; }
cleanup(){ rm -f "$NEW" "$NEW.part"; }
trap cleanup EXIT INT TERM
rm -f "$JD/DONE"; : > "$OUT"
log "=== P6b qwen3 1.7B vs qwen2.5 1.5B, Q4_0: passes=$PASSES reps=$REPS governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) ==="
sudo -n apt-get clean >/dev/null 2>&1
free=$(df -BM --output=avail ~ | tail -1 | tr -dc 0-9); [ "$free" -ge 1250 ] || { log "only ${free} MB free; need 1250 for the 1.06 GB file"; exit 5; }
if [ ! -s "$NEW" ]; then
  curl -sSL --retry 5 --retry-delay 20 --connect-timeout 30 -o "$NEW.part" "$URL" && mv "$NEW.part" "$NEW" || { log "download failed"; exit 2; }
fi
for f in "$OLD" "$NEW"; do echo "$(basename "$f") bytes=$(stat -c %s "$f") sha256=$(sha256sum "$f" | cut -d' ' -f1)" >> "$R/model_info.txt"; done
cat "$R/model_info.txt" | tee -a "$R/run.log"
"$BIN/llama-bench" --version >> "$R/run.log" 2>&1
# smoke: the build must load Qwen3
"$BIN/llama-bench" -m "$NEW" -p 16 -n 16 -t 4 -r 1 -o json > "$R/smoke.json" 2>>"$R/run.log" || { log "Qwen3 does not load in this build"; exit 3; }
sleep "$COOL"
for pass in $(seq 1 "$PASSES"); do
  order=$(python3 -c "
import random, itertools
random.seed(6700 + $pass)
c = ['%s:%d' % (m, t) for m, t in itertools.product(('qwen25', 'qwen3'), (1, 2, 3, 4))]
random.shuffle(c); print(' '.join(c))")
  log "pass $pass order: $order"; pos=0
  for cell in $order; do
    pos=$((pos + 1)); m=${cell%%:*}; th=${cell##*:}
    [ "$m" = qwen3 ] && f=$NEW || f=$OLD
    pre=$(state); l1=$(cut -d' ' -f1 /proc/loadavg)
    "$BIN/llama-bench" -m "$f" -p 128 -n 128 -t "$th" -r "$REPS" -o json > "$R/c_${m}_${th}_${pass}.json" 2>>"$R/run.log"
    post=$(state)
    python3 - "$R/c_${m}_${th}_${pass}.json" "$m" "$th" "$pass" "$pos" "$f" "$pre" "$post" "$l1" >> "$OUT" <<'PY'
import json, sys, statistics as st, time, os
f, m, th, p, pos, model, pre, post, l1 = sys.argv[1:10]
pt, pth = pre.split(); qt, qth = post.split()
try: rows = json.load(open(f))
except Exception as e:
    print(json.dumps({"model": m, "threads": int(th), "pass": int(p), "error": str(e)})); raise SystemExit
for r in rows:
    s = r.get("samples_ts") or []
    print(json.dumps({"model": m, "file": os.path.basename(model), "bytes": os.path.getsize(model), "threads": r["n_threads"],
        "pass": int(p), "position_in_pass": int(pos), "phase": "decode" if r.get("n_gen", 0) > 0 else "prefill",
        "build": r.get("build_commit"), "load1_pre": float(l1), "temp_pre_C": float(pt), "temp_post_C": float(qt),
        "throttled_pre": pth, "throttled_post": qth, "read_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "reps": len(s),
        "tok_s_mean": r["avg_ts"], "tok_s_stddev": r.get("stddev_ts"), "tok_s_median": st.median(s) if s else None,
        "samples_ts": s}))
PY
    log "  $m t=$th pass=$pass pos=$pos pre=[$pre] post=[$post]"
    sleep "$COOL"
  done
done
python3 - "$OUT" > "$R/summary.txt" <<'PY'
import json, sys, statistics as st, collections
d = collections.defaultdict(list)
for l in open(sys.argv[1]):
    r = json.loads(l)
    if "error" in r: continue
    d[(r["model"], r["phase"], r["threads"])].append(r["tok_s_median"])
for k in sorted(d): print(*k, "median_of_pass_medians=%.2f" % st.median(d[k]), "passes=%d" % len(d[k]))
PY
log "=== DONE ==="; date > "$JD/DONE"
