#!/bin/bash
# E4, P17 revision (3 Dec 2026), i7-12700H under Windows 11.
#
# (a) TPDS R1 comment 1, R2 and the AE: "the six-thread baseline does not enforce
#     P-core-only placement". Arms P6 and P12 pin decode to performance cores, using
#     the CPU-set map in cpu_map.csv (logical 0-11 = six P-cores x 2 SMT, efficiency
#     class 1; logical 12-19 = eight E-cores, class 0). P6 = one logical per P-core
#     (mask 0x555), P12 = every P-core logical (0xFFF).
# (b) R1 comment 1 and the AE: "the processor-occupancy experiment cannot separate
#     scheduling interference from frequency or package-power effects". Arms A16 and
#     B16 repeat headroom arms A and B (16 threads on logical 0-15; B adds four
#     spinners on the E-core cluster 16-19) while freq_sampler.ps1 logs every logical
#     processor's effective performance (% of base clock) once a second.
#
# Same file as the paper (Qwen2.5-0.5B-Instruct q4_k_m, sha256 74a4da8c...), same
# build as the paper's laptop runs, llama-bench -p 128 -n 128 -r 10, arms in a seeded
# permutation per pass. Background CPU load from other user processes is recorded
# before every cell, because this machine was not otherwise idle on 3 Dec.
set -u
BIN=/c/llmpc/bin
M=/c/llmpc/models/hr.gguf
WORK=/c/llmpc/p17rev_e4
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=$WORK/laptop_pcore.jsonl
PASSES=4
REPS=10
COOL=20
mkdir -p "$WORK"
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$WORK/run.log"; }
BYTES=$(stat -c %s "$M"); SHA=$(sha256sum "$M" | cut -d' ' -f1)
[ "$SHA" = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db" ] || { log "SHA MISMATCH $SHA"; exit 1; }
: > "$OUT"
log "=== E4 laptop pcore + freq: passes=$PASSES reps=$REPS ==="
SPIN_STARTED=0
spin_up(){ powershell -NoProfile -ExecutionPolicy Bypass -File C:/llmpc/spin_up.ps1 -Seconds 600 >> "$WORK/run.log" 2>&1; SPIN_STARTED=1; sleep 2; }
spin_down(){ [ "$SPIN_STARTED" -eq 0 ] && return; powershell -NoProfile -ExecutionPolicy Bypass -File C:/llmpc/spin_down.ps1 >> "$WORK/run.log" 2>&1; SPIN_STARTED=0; sleep 2; }
trap 'spin_down; touch "$WORK/stop.flag"' EXIT INT TERM

bgload(){ powershell -NoProfile -Command "[math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 4).CounterSamples | Measure-Object CookedValue -Average).Average, 1)" 2>/dev/null | tr -d '\r'; }

run_arm(){   # arm threads mask loaded pass pos
  local arm=$1 th=$2 mask=$3 loaded=$4 pass=$5 pos=$6 bg
  bg=$(bgload)
  [ "$loaded" = "1" ] && spin_up
  rm -f "$WORK/stop.flag"
  powershell -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$HERE/freq_sampler.ps1")" \
      -Out "$(cygpath -w "$WORK/freq_${arm}_${pass}.csv")" -Stop "$(cygpath -w "$WORK/stop.flag")" -MaxSeconds 300 &
  local fpid=$!
  sleep 3
  if [ "$mask" = "none" ]; then
    "$BIN/llama-bench.exe" -m "$M" -p 128 -n 128 -t "$th" -r "$REPS" -o json > "$WORK/c_${arm}_${pass}.json" 2>>"$WORK/run.log"
  else
    "$BIN/llama-bench.exe" -m "$M" -p 128 -n 128 -t "$th" -r "$REPS" -C "$mask" --cpu-strict 1 -o json > "$WORK/c_${arm}_${pass}.json" 2>>"$WORK/run.log"
  fi
  touch "$WORK/stop.flag"; wait "$fpid" 2>/dev/null
  [ "$loaded" = "1" ] && spin_down
  python - "$WORK/c_${arm}_${pass}.json" "$arm" "$th" "$mask" "$loaded" "$pass" "$pos" "$BYTES" "$SHA" "$bg" >> "$OUT" <<'PY'
import json, sys, statistics as st, time
f, arm, th, mask, loaded, p, pos, byts, sha, bg = sys.argv[1:11]
try: rows = json.load(open(f))
except Exception as e:
    print(json.dumps({"arm": arm, "pass": int(p), "error": str(e)})); raise SystemExit
for r in rows:
    s = r.get("samples_ts") or []
    print(json.dumps({"arm": arm, "threads": r["n_threads"], "cpu_mask": mask, "spinners_16_19": int(loaded),
        "pass": int(p), "position_in_pass": int(pos), "phase": "decode" if r.get("n_gen", 0) > 0 else "prefill",
        "bytes": int(byts), "sha256": sha, "build": r.get("build_commit"),
        "background_cpu_pct_before": float(bg) if bg else None, "read_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "reps": len(s), "tok_s_mean": r["avg_ts"], "tok_s_stddev": r.get("stddev_ts"),
        "tok_s_median": st.median(s) if s else None, "tok_s_min": min(s) if s else None, "samples_ts": s}))
PY
  log "  $arm pass=$pass pos=$pos bg=${bg}%"
}

for pass in $(seq 1 "$PASSES"); do
  order=$(python -c "
import random
random.seed(4700 + $pass)
a = ['U6', 'P6', 'P12', 'U16', 'A16', 'B16']
random.shuffle(a); print(' '.join(a))")
  log "pass $pass order: $order"
  pos=0
  for arm in $order; do
    pos=$((pos + 1))
    case "$arm" in
      U6)  run_arm U6 6 none 0 "$pass" "$pos" ;;
      P6)  run_arm P6 6 0x555 0 "$pass" "$pos" ;;
      P12) run_arm P12 12 0xfff 0 "$pass" "$pos" ;;
      U16) run_arm U16 16 none 0 "$pass" "$pos" ;;
      A16) run_arm A16 16 0xffff 0 "$pass" "$pos" ;;
      B16) run_arm B16 16 0xffff 1 "$pass" "$pos" ;;
    esac
    sleep "$COOL"
  done
done
log "=== E4 DONE ==="
date > "$WORK/DONE"
