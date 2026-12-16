#!/bin/bash
# E2, P17 revision (3 Dec 2026): does the homogeneous-core thread optimum move when
# decode runs against a filled KV cache?
#
# Answers TPDS R3 (point 5) and the AE: "all experiments use a fixed 128-token prompt
# and 128-token generation, leaving out the KV-cache bandwidth pressures of realistic
# long-context workloads." Smallest test that answers it on hardware we have:
# Raspberry Pi 5, Qwen2.5-0.5B Q4_K_M (same sha256 as the paper's laptop runs),
# llama-bench decode of 128 tokens at KV depth 0, 1024 and 4096 (-d), threads 2-4.
# Cells (threads x depth) are visited in a seeded permutation per pass, so depth and
# thread count are not tied to elapsed time.
set -u
BIN=~/llm/llama.cpp/build/bin
M=~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
WORK=~/p17rev/e2
OUT=$WORK/pi_depth.jsonl
PASSES=2
REPS=3
COOL=20
mkdir -p "$WORK"
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$WORK/run.log"; }
load1=$(cut -d' ' -f1 /proc/loadavg)
python3 -c "import sys; sys.exit(0 if float('$load1') < 0.8 else 1)" || { log "PREFLIGHT FAIL: load $load1"; exit 1; }
BYTES=$(stat -c %s "$M"); SHA=$(sha256sum "$M" | cut -d' ' -f1)
: > "$OUT"; rm -f "$WORK/DONE"
log "=== E2 pi depth: sha=${SHA:0:12} passes=$PASSES reps=$REPS ==="
state(){ printf '%s %s' "$(vcgencmd measure_temp | tr -dc '0-9.')" "$(vcgencmd get_throttled | sed 's/.*=//')"; }

for pass in $(seq 1 "$PASSES"); do
  order=$(python3 -c "
import random, itertools
random.seed(2700 + $pass)
c = ['%d:%d' % (t, d) for t, d in itertools.product((2, 3, 4), (0, 1024, 4096))]
random.shuffle(c); print(' '.join(c))")
  log "pass $pass order: $order"
  pos=0
  for cell in $order; do
    pos=$((pos + 1)); th=${cell%%:*}; dp=${cell##*:}
    pre=$(state)
    "$BIN/llama-bench" -m "$M" -p 128 -n 128 -d "$dp" -t "$th" -r "$REPS" -o json > "$WORK/c_${th}_${dp}_${pass}.json" 2>>"$WORK/run.log"
    post=$(state)
    python3 - "$WORK/c_${th}_${dp}_${pass}.json" "$th" "$dp" "$pass" "$pos" "$BYTES" "$SHA" "$pre" "$post" >> "$OUT" <<'PY'
import json, sys, statistics as st, time
f, th, dp, p, pos, byts, sha, pre, post = sys.argv[1:10]
pt, pth = pre.split(); qt, qth = post.split()
try: rows = json.load(open(f))
except Exception as e:
    print(json.dumps({"threads": int(th), "depth": int(dp), "pass": int(p), "error": str(e)})); raise SystemExit
for r in rows:
    s = r.get("samples_ts") or []
    print(json.dumps({"threads": r["n_threads"], "depth": r.get("n_depth", int(dp)), "pass": int(p),
        "position_in_pass": int(pos), "phase": "decode" if r.get("n_gen", 0) > 0 else "prefill",
        "n_gen": r.get("n_gen"), "bytes": int(byts), "sha256": sha, "build": r.get("build_commit"),
        "temp_pre_C": float(pt), "temp_post_C": float(qt), "throttled_pre": pth, "throttled_post": qth,
        "read_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "reps": len(s), "tok_s_mean": r["avg_ts"],
        "tok_s_stddev": r.get("stddev_ts"), "tok_s_median": st.median(s) if s else None, "samples_ts": s}))
PY
    log "  t=$th d=$dp pass=$pass pos=$pos pre=[$pre] post=[$post]"
    sleep "$COOL"
  done
done
log "=== E2 DONE ==="
date > "$WORK/DONE"
