#!/bin/bash
# Job 50_P17_dram_traffic (see README.txt). Runner calls: cd <jobdir> && timeout MAX_MIN bash run.sh
set -u
JD="$(cd "$(dirname "$0")" && pwd)"; R=$JD/results; mkdir -p "$R"
BIN=~/llm/llama.cpp/build/bin; OUT=$R/dram_traffic.jsonl; PASSES=2; COOL=10
EV=ll_cache_miss_rd,l3d_cache_refill,bus_access,inst_retired,cpu_cycles
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/run.log"; }
state(){ printf '%s %s' "$(vcgencmd measure_temp | tr -dc '0-9.')" "$(vcgencmd get_throttled | sed 's/.*=//')"; }
rm -f "$JD/DONE"; : > "$OUT"
declare -A MF=([q05_q4km]=qwen2.5-0.5b-instruct-q4_k_m.gguf [q05_q40]=qwen2.5-0.5b-instruct-q4_0.gguf [q05_q80]=qwen2.5-0.5b-instruct-q8_0.gguf [q15_q40]=qwen2.5-1.5b-instruct-q4_0.gguf [q3_q2k]=qwen2.5-3b-instruct-q2_k.gguf)
for k in "${!MF[@]}"; do f=~/models/${MF[$k]}; echo "$k ${MF[$k]} bytes=$(stat -c %s $f) sha256=$(sha256sum $f | cut -d' ' -f1)" >> "$R/model_info.txt"; done
log "=== P5 Pi DRAM traffic: governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) perf=$(perf --version) ==="
sudo -n true || { log "no sudo"; exit 2; }
for pass in $(seq 1 $PASSES); do
  order=$(python3 -c "
import random, itertools
random.seed(5500 + $pass)
c = ['%s:%d:%d' % x for x in itertools.product(('q05_q4km','q05_q40','q05_q80','q15_q40','q3_q2k'), (1,2,3,4), (64,192))]
random.shuffle(c); print(' '.join(c))")
  pos=0
  for cell in $order; do
    pos=$((pos + 1)); IFS=: read m th n <<< "$cell"; f=~/models/${MF[$m]}
    pre=$(state); tag=${m}_${th}_${n}_${pass}
    sudo -n perf stat -a -x, -e $EV -o "$R/perf_$tag.csv" -- "$BIN/llama-bench" -m "$f" -p 0 -n "$n" -t "$th" -r 1 -o json > "$R/c_$tag.json" 2>>"$R/run.log"
    post=$(state); sudo -n chown "$(id -u):$(id -g)" "$R/perf_$tag.csv" 2>/dev/null
    python3 - "$R/c_$tag.json" "$R/perf_$tag.csv" "$m" "$th" "$n" "$pass" "$pos" "$pre" "$post" "$(stat -c %s $f)" >> "$OUT" <<'PY'
import json, sys, time
cj, pc, m, th, n, p, pos, pre, post, byts = sys.argv[1:11]
row = {"model": m, "threads": int(th), "n_gen": int(n), "pass": int(p), "position_in_pass": int(pos),
       "file_bytes": int(byts), "temp_pre_C": float(pre.split()[0]), "temp_post_C": float(post.split()[0]),
       "throttled_pre": pre.split()[1], "throttled_post": post.split()[1], "read_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
try:
    r = [x for x in json.load(open(cj)) if x.get("n_gen", 0) > 0][0]
    row.update({"tok_s": r["avg_ts"], "samples_ts": r.get("samples_ts"), "build": r.get("build_commit")})
except Exception as e: row["bench_error"] = str(e)
for line in open(pc):
    f = line.strip().split(",")
    if len(f) > 2 and f[0].replace(".", "").isdigit(): row[f[2]] = int(float(f[0]))
print(json.dumps(row))
PY
    log "  $m t=$th n=$n pass=$pass pos=$pos pre=[$pre] post=[$post]"; sleep $COOL
  done
done
python3 - "$OUT" > "$R/summary.txt" <<'PY'
import json, sys, statistics as st, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(dict)
for r in rows:
    if "ll_cache_miss_rd" in r and "tok_s" in r: by[(r["model"], r["threads"], r["pass"])][r["n_gen"]] = r
agg = collections.defaultdict(list)
for (m, t, p), d in by.items():
    if 64 in d and 192 in d:
        b = (d[192]["ll_cache_miss_rd"] - d[64]["ll_cache_miss_rd"]) * 64 / 128
        agg[(m, t)].append((b, b / d[192]["file_bytes"], b * d[192]["tok_s"] / 1e9))
print("model threads bytes_per_token_MB ratio_to_file achieved_GBps (median over passes)")
for k in sorted(agg):
    v = agg[k]
    print(k[0], k[1], "%.1f" % (st.median(x[0] for x in v) / 1e6), "%.3f" % st.median(x[1] for x in v), "%.2f" % st.median(x[2] for x in v), "n=%d" % len(v))
PY
log "=== DONE ==="; date > "$JD/DONE"
