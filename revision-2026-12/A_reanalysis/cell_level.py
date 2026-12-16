#!/usr/bin/env python3
"""Is the high-thread-count spread a property of runs or of cells?

Each laptop cell is one llama-bench invocation (3 repetitions) at one thread count
in one pass. If the spread past the peak came from individual runs being unlucky,
it would sit inside cells. If it came from episodes of competing load lasting
longer than a cell, whole cells would be slow and the variance would sit between
passes. This splits the variance of every (model, thread count) into a
between-cell and a within-cell share, and counts slow cells.

Reads released records read-only; writes cell_level.json.
"""
import collections
import json
import os
import statistics as st
import sys

SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (data/, code/)
sys.path.insert(0, os.path.join(SRC, "code"))
from analyze_headroom_sizes import stall_excluded  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
files = {"qwen0.5b": "randomized_sweep.jsonl", "sizes": "randomized_sweep_sizes.jsonl",
         "qwen7b": "randomized_sweep_7b.jsonl"}
rows_by_tag = collections.defaultdict(list)
for k, f in files.items():
    for l in open(os.path.join(SRC, "data", f)):
        if l.strip():
            r = json.loads(l)
            rows_by_tag[r["tag"]].append(r)

out = {}
for tag, rows in sorted(rows_by_tag.items()):
    drop, *_ = stall_excluded(rows)
    cells = collections.defaultdict(list)
    for r in rows:
        if r.get("phase") == "decode" and "error" not in r and (r["pass"], r["position_in_pass"]) not in drop:
            cells[(r["threads"], r["pass"])] = r["samples_ts"]
    ts = sorted({t for t, _ in cells})
    medall = {t: st.median([x for (tt, _), v in cells.items() if tt == t for x in v]) for t in ts}
    peak_t = max(medall, key=medall.get)
    res = {}
    for t in ts:
        cs = [v for (tt, _), v in cells.items() if tt == t]
        allv = [x for v in cs for x in v]
        gm = st.mean(allv)
        tot = sum((x - gm) ** 2 for x in allv)
        within = sum((x - st.mean(v)) ** 2 for v in cs for x in v)
        between = tot - within
        slow = sum(1 for v in cs if st.median(v) < 0.8 * medall[peak_t])
        res[t] = {"between_cell_share": round(between / tot, 3) if tot > 0 else None,
                  "cells": len(cs), "cells_below_80pct_of_peak": slow,
                  "cell_medians": [round(st.median(v), 2) for v in cs]}
    out[tag] = {"peak_t": peak_t, "by_threads": res}
    hi = [t for t in ts if t >= peak_t]
    print("%-10s peak t=%d" % (tag, peak_t))
    for t in hi:
        print("   t=%2d between-cell share %s, slow cells %d/%d, cell medians %s"
              % (t, res[t]["between_cell_share"], res[t]["cells_below_80pct_of_peak"], res[t]["cells"], res[t]["cell_medians"]))
    # pooled over thread counts above the peak
    tot_slow = sum(res[t]["cells_below_80pct_of_peak"] for t in hi if t > peak_t)
    tot_c = sum(res[t]["cells"] for t in hi if t > peak_t)
    out[tag]["slow_cells_above_peak"] = [tot_slow, tot_c]
    print("   slow cells above the peak: %d of %d" % (tot_slow, tot_c))
json.dump(out, open(os.path.join(HERE, "cell_level.json"), "w"), indent=1)
