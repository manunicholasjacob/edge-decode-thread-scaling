#!/usr/bin/env python3
"""P17 7.6B grid, clean rerun of 5 Dec 2026 (raw/randomized_sweep_7b_clean_5dec.jsonl), summarised with the SAME definitions as
A_reanalysis/reanalyze.py (cluster bootstrap over passes, 10,000 replicates, seed 20261203; peak t = highest pooled
median; CV ratio = CV at 20 threads / CV at the peak; ratio of ratios 0.5B/7.6B from independent bootstraps).
Compares with the 22 Sep run and the 4 Dec morning run. Prints only and writes summary_clean7b.json beside itself.
usage: python analyze_clean7b.py
"""
import collections, json, os, random, statistics as st, sys

SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (data/, code/)
sys.path.insert(0, os.path.join(SRC, "code"))
from analyze_headroom_sizes import stall_excluded  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
B = 10000
RNG = random.Random(20261203)


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def cv(v):
    return 100.0 * st.pstdev(v) / st.mean(v)


def pct(vals, p):
    s = sorted(vals); k = (len(s) - 1) * p / 100.0; lo = int(k); hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def ci(vals):
    return [round(pct(vals, 2.5), 3), round(pct(vals, 97.5), 3)]


def by_pass(rows, drop=frozenset()):
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r.get("phase") != "decode" or "error" in r:
            continue
        if (r["pass"], r["position_in_pass"]) in drop:
            continue
        d[r["threads"]][r["pass"]].extend(r["samples_ts"])
    return d


def pooled(d, t):
    return [x for p in d[t].values() for x in p]


def boot(d, fn):
    passes = sorted({p for t in d for p in d[t]}); out = []
    for _ in range(B):
        draw = [RNG.choice(passes) for _ in passes]
        r = {t: [x for p in draw for x in d[t].get(p, [])] for t in d}
        try: out.append(fn(r))
        except (ZeroDivisionError, st.StatisticsError, ValueError): pass
    return out


def summary(name, rows, drop=frozenset()):
    d = by_pass(rows, drop); ts = sorted(d)
    med = {t: st.median(pooled(d, t)) for t in ts}
    pk = max(med, key=med.get); top = max(ts)
    res = {"cells": sum(len(v) for v in d.values()), "peak_t": pk, "peak_median": round(med[pk], 3),
           "median_20": round(med[top], 3), "fall_pct": round(100 * (1 - med[top] / med[pk]), 1),
           "cv_peak": round(cv(pooled(d, pk)), 2), "cv_20": round(cv(pooled(d, top)), 2),
           "slow_cells_above_peak": sum(1 for t in ts if t > pk for p, v in d[t].items() if st.median(v) < 0.8 * med[pk]),
           "medians": {t: round(m, 3) for t, m in med.items()}}
    res["cv_ratio"] = round(res["cv_20"] / res["cv_peak"], 2)
    res["ci95_cv_ratio"] = ci(boot(d, lambda r: cv(r[top]) / cv(r[pk])))
    res["ci95_fall_pct"] = ci(boot(d, lambda r: 100 * (1 - st.median(r[top]) / st.median(r[pk]))))
    pkb = boot(d, lambda r: max(r, key=lambda t: st.median(r[t])))
    res["peak_t_bootstrap_freq"] = {str(k): round(v / len(pkb), 3) for k, v in collections.Counter(pkb).most_common(4)}
    print(f"{name:28s} cells {res['cells']:3d}  t*={pk:2d} peak {med[pk]:.2f} tok/s  fall {res['fall_pct']}% {res['ci95_fall_pct']}  "
          f"CV t* {res['cv_peak']}  CV20 {res['cv_20']}  ratio {res['cv_ratio']} {res['ci95_cv_ratio']}  slow {res['slow_cells_above_peak']}  t* freq {res['peak_t_bootstrap_freq']}")
    return res, d


out = {}
clean = load(os.path.join(HERE, "raw", "randomized_sweep_7b_clean_5dec.jsonl"))
old = load(os.path.join(HERE, "raw", "randomized_sweep_7b_sep22_dec4.jsonl"))
runs = {"clean_5dec": clean, "sep22": old[:150], "dec4_morning": old[150:300]}
ds = {}
for k, rows in runs.items():
    out[k + "_all"], ds[k] = summary(k + " all cells", rows)
    drop, *_ = stall_excluded(rows)
    if drop:
        out[k + "_stall_excl"], ds[k + "_x"] = summary(k + f" stall-excl ({len(drop)})", rows, drop)
# per-cell background before each clean cell
bg = [l for l in open(os.path.join(HERE, "raw", "cell_bg.log")) if "bg_before=" in l]
vals = [float(l.split("bg_before=")[1]) for l in bg if l.split("bg_before=")[1].strip() not in ("NA", "")]
out["clean_cell_bg_before"] = {"n": len(bg), "n_valid": len(vals), "median": round(st.median(vals), 1) if vals else None,
                               "max": max(vals) if vals else None, "n_at_or_above_8": sum(v >= 8 for v in vals)}
print("clean cells: background before cell", out["clean_cell_bg_before"])
# ratio of ratios 0.5B / 7.6B (0.5B: the paper's randomized sweep, CV20/CV16)
d05 = by_pass(load(os.path.join(SRC, "data", "randomized_sweep.jsonl")))
r05 = boot(d05, lambda r: cv(r[20]) / cv(r[16]))
p05 = cv(pooled(d05, 20)) / cv(pooled(d05, 16))
for k in ("clean_5dec", "sep22"):
    for suf in ("", "_x"):
        if k + suf not in ds: continue
        res = out[k + ("_stall_excl" if suf else "_all")]; d7 = ds[k + suf]; pk = res["peak_t"]
        r7 = boot(d7, lambda r: cv(r[20]) / cv(r[pk]))
        ror = [a / b for a, b in zip(r05, r7)]
        key = f"ratio_of_ratios_0p5b_over_7b_{k}{'_stall_excl' if suf else '_all'}"
        out[key] = {"point": round(p05 / res["cv_ratio"], 2), "ci95": ci(ror)}
        print(key, out[key])
json.dump(out, open(os.path.join(HERE, "summary_clean7b.json"), "w"), indent=1)
