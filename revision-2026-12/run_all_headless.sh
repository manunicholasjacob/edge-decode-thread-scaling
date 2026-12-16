#!/bin/bash
# P17 revision headless chain (3 Dec 2026). Runs on the Pi, survives the laptop going away.
# Step 0: wait for E1 (already running under nohup) to write ~/p17rev/e1/DONE.
# Step 1: E2 context depth. Step 2: E3 phase split. One heavy job at a time; each step's
# own script preflights the load average and logs temperature and throttle flags.
# Progress: ~/p17rev/CHAIN.log ; per-step markers: ~/p17rev/e2/DONE, ~/p17rev/e3/DONE ; final: ~/p17rev/ALL_DONE
set -u
R=~/p17rev
log(){ echo "[$(date +%Y-%m-%dT%H:%M:%S)] $*" >> "$R/CHAIN.log"; }
rm -f "$R/ALL_DONE"
log "chain start; waiting for E1"
for i in $(seq 1 720); do [ -f "$R/e1/DONE" ] && break; sleep 10; done
[ -f "$R/e1/DONE" ] || { log "E1 never finished (2 h wait); stopping"; exit 1; }
if pgrep -f pi_headroom.sh >/dev/null; then log "E1 script still alive after DONE; waiting"; sleep 30; fi
log "E1 done; cooldown 120 s"; sleep 120
log "temp=$(vcgencmd measure_temp) throttled=$(vcgencmd get_throttled) load=$(cut -d' ' -f1-3 /proc/loadavg)"
log "E2 start"; bash "$R/e2/pi_depth.sh" > "$R/e2/nohup.out" 2>&1; log "E2 exit $? marker=$(ls $R/e2/DONE 2>/dev/null)"
log "cooldown 120 s"; sleep 120
log "temp=$(vcgencmd measure_temp) throttled=$(vcgencmd get_throttled) load=$(cut -d' ' -f1-3 /proc/loadavg)"
log "E3 start"; bash "$R/e3/pi_phase_split.sh" > "$R/e3/nohup.out" 2>&1; log "E3 exit $? marker=$(ls $R/e3/DONE 2>/dev/null)"
date > "$R/ALL_DONE"; log "ALL DONE"
