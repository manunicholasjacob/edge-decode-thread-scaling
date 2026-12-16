#!/usr/bin/env python3
"""P17 revision re-analysis of EXISTING records (no new measurement).

Answers TPDS review points that need only the data already on disk:
  R1.2  uncertainty across randomized passes for the median and CV comparisons
  R1.2  7.6B sweep: sensitivity to excluding 7 of 75 cells
  R1.3  model tie rule, throughput cost of the predicted count, the five Llama
        artifacts as an out-of-sample test, identifiability of BWmax
  R1.4 / R3.4 / AE  the three intermediate models next to the two extremes, with
        uncertainty, so the size contrast can be judged honestly

Reads the released records read-only from data/ in this repository and writes
results.json plus a plain-text log next to this script.

Uncertainty method: cluster bootstrap over PASSES (the randomization unit). Each
replicate resamples passes with replacement and pools the samples of the drawn
passes, exactly as the paper pools them; 95% percentile intervals, 10,000
replicates, fixed seed.
"""
import collections
import itertools
import json
import os
import random
import statistics as st
import sys

SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (data/, code/)
DATA = os.path.join(SRC, "data")
sys.path.insert(0, os.path.join(SRC, "code"))
from analyze_headroom_sizes import stall_excluded  # noqa: E402
# Bytes per token: the bytes decode streams (GGUF header; token-embedding table left out when the file also
# stores a separate output matrix), not the file size. Changed 6 Dec 2026 (JPDC revision).
from streamed_bytes import streamed  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}
B = 10000
RNG = random.Random(20261203)
BW_LAPTOP = 53.9e9


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def cv(v):
    return 100.0 * st.pstdev(v) / st.mean(v)


def pct(vals, p):
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def ci(vals):
    return [round(pct(vals, 2.5), 3), round(pct(vals, 97.5), 3)]


def by_pass(rows, drop=frozenset()):
    """thread -> pass -> list of decode samples."""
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


def boot(d, stat_fn):
    """stat_fn(resampled d) -> float. Resample passes per thread count jointly
    (same drawn pass labels for every thread count, so a pass that was bad for
    the whole machine stays bad everywhere)."""
    passes = sorted({p for t in d for p in d[t]})
    out = []
    for _ in range(B):
        draw = [RNG.choice(passes) for _ in passes]
        r = {t: [x for p in draw for x in d[t].get(p, [])] for t in d}
        try:
            out.append(stat_fn(r))
        except (ZeroDivisionError, st.StatisticsError, ValueError):
            pass
    return out


def size_summary(name, rows, drop=frozenset(), roof_bytes=None):
    d = by_pass(rows, drop)
    ts = sorted(d)
    med = {t: st.median(pooled(d, t)) for t in ts}
    peak_t = max(med, key=med.get)
    top = max(ts)
    res = {
        "peak_t": peak_t, "peak_median": round(med[peak_t], 3),
        "median_top": round(med[top], 3),
        "median_fall_pct": round(100 * (1 - med[top] / med[peak_t]), 1),
        "cv_peak": round(cv(pooled(d, peak_t)), 2), "cv_top": round(cv(pooled(d, top)), 2),
        "cv_18": round(cv(pooled(d, 18)), 2) if 18 in d else None,
        "passes_per_t": {t: len(d[t]) for t in ts},
        "n_samples_per_t": {t: len(pooled(d, t)) for t in ts},
    }
    res["cv_ratio"] = round(res["cv_top"] / res["cv_peak"], 2)
    if roof_bytes:
        res["streamed_bytes_x_rate_GBps"] = round(roof_bytes * med[peak_t] / 1e9, 2)
        res["roof_frac_streamed_estimate_pct"] = round(100 * roof_bytes * med[peak_t] / BW_LAPTOP, 0)
    # bootstrap: peak t held at the full-data peak (the paper's definition)
    bc = boot(d, lambda r: cv(r[top]) / cv(r[peak_t]))
    bp = boot(d, lambda r: cv(r[peak_t]))
    bt = boot(d, lambda r: cv(r[top]))
    bm = boot(d, lambda r: 100 * (1 - st.median(r[top]) / st.median(r[peak_t])))
    res["ci95"] = {"cv_ratio": ci(bc), "cv_peak": ci(bp), "cv_top": ci(bt),
                   "median_fall_pct": ci(bm)}
    # leave-one-pass-out range of the CV ratio
    lopo = []
    for p in sorted({p for t in d for p in d[t]}):
        r = {t: [x for q, v in d[t].items() if q != p for x in v] for t in d}
        lopo.append(round(cv(r[top]) / cv(r[peak_t]), 2))
    res["cv_ratio_leave_one_pass_out"] = lopo
    print("%-10s peak t=%2d med %.2f  CVpk %.1f [%s]  CV20 %.1f [%s]  ratio %.2f [%s]  LOPO %s"
          % (name, peak_t, med[peak_t], res["cv_peak"], res["ci95"]["cv_peak"], res["cv_top"],
             res["ci95"]["cv_top"], res["cv_ratio"], res["ci95"]["cv_ratio"], lopo))
    return res, d, med


# ---------------------------------------------------------------- 1. laptop 0.5B
print("=" * 78)
print("1. Laptop Qwen2.5-0.5B, randomized sweep: medians and CVs with uncertainty")
rows05 = load(os.path.join(DATA, "randomized_sweep.jsonl"))
res05, d05, med05 = size_summary("qwen0.5b", rows05, roof_bytes=streamed(rows05[0]["sha256"]))
OUT["laptop_0p5b"] = res05
tab = {}
for t in sorted(d05):
    v = pooled(d05, t)
    bmed = boot(d05, lambda r, t=t: st.median(r[t]))
    bcv = boot(d05, lambda r, t=t: cv(r[t]))
    per_pass_med = [round(st.median(x), 1) for _, x in sorted(d05[t].items())]
    tab[t] = {"median": round(st.median(v), 1), "median_ci95": ci(bmed),
              "cv": round(cv(v), 1), "cv_ci95": ci(bcv), "per_pass_medians": per_pass_med, "n": len(v)}
    print("  t=%2d median %6.1f %s  CV %5.1f %s  per-pass medians %s"
          % (t, tab[t]["median"], tab[t]["median_ci95"], tab[t]["cv"], tab[t]["cv_ci95"], per_pass_med))
OUT["laptop_0p5b_table"] = tab
# rule cost (t=6 vs peak 16) and 16 vs 20 median loss
rc = boot(d05, lambda r: 100 * (1 - st.median(r[6]) / st.median(r[16])))
ml = boot(d05, lambda r: 100 * (1 - st.median(r[20]) / st.median(r[16])))
ml18 = boot(d05, lambda r: 100 * (1 - st.median(r[18]) / st.median(r[16])))
OUT["laptop_0p5b_rule_cost_pct"] = {"point": round(100 * (1 - med05[6] / med05[16]), 1), "ci95": ci(rc)}
OUT["laptop_0p5b_median_loss_16_to_20_pct"] = {"point": round(100 * (1 - med05[20] / med05[16]), 1), "ci95": ci(ml)}
OUT["laptop_0p5b_median_loss_16_to_18_pct"] = {"point": round(100 * (1 - med05[18] / med05[16]), 1), "ci95": ci(ml18)}
# is 16 the peak in the resamples?
pk = boot(d05, lambda r: max(r, key=lambda t: st.median(r[t])))
OUT["laptop_0p5b_peak_t_bootstrap_freq"] = {str(k): round(v / len(pk), 3) for k, v in collections.Counter(pk).most_common()}
print("  rule cost (6 vs 16): %s ; median loss 16->20: %s ; 16->18: %s"
      % (OUT["laptop_0p5b_rule_cost_pct"], OUT["laptop_0p5b_median_loss_16_to_20_pct"], OUT["laptop_0p5b_median_loss_16_to_18_pct"]))
print("  bootstrap peak-t frequency:", OUT["laptop_0p5b_peak_t_bootstrap_freq"])
# share of t>=18 samples below 50% of the t=16 median
slow = {t: sum(x < 0.5 * med05[16] for x in pooled(d05, t)) for t in (16, 18, 20)}
OUT["laptop_0p5b_samples_below_half_peak"] = {t: [slow[t], len(pooled(d05, t))] for t in slow}
print("  samples below half the t=16 median:", OUT["laptop_0p5b_samples_below_half_peak"])

# ---------------------------------------------------------------- 2. sizes
print("=" * 78)
print("2. All five sizes under the randomized protocol (laptop)")
rows_sz = load(os.path.join(DATA, "randomized_sweep_sizes.jsonl"))
sizes = {"qwen0.5b": res05}
by_tag = collections.defaultdict(list)
for r in rows_sz:
    by_tag[r["tag"]].append(r)
for tag, rr in sorted(by_tag.items()):
    drop, *_ = stall_excluded(rr)
    rr_bytes = next(r["bytes"] for r in rr if "bytes" in r)
    rr_stream = streamed(next(r["sha256"] for r in rr if "sha256" in r))
    res, _, _ = size_summary(tag, rr, drop, roof_bytes=rr_stream)
    res["cells_dropped"] = len(drop)
    res["file_bytes"] = rr_bytes
    res["streamed_bytes"] = rr_stream
    sizes[tag] = res
rows7 = load(os.path.join(DATA, "randomized_sweep_7b.jsonl"))
drop7, thresh7, dur7, thr7 = stall_excluded(rows7)
res7, d7, med7 = size_summary("qwen7b", rows7, drop7, roof_bytes=streamed(rows7[0]["sha256"]))
res7["cells_dropped"] = len(drop7)
sizes["qwen7b"] = res7
res7all, d7all, med7all = size_summary("qwen7b_ALL", rows7, frozenset(), roof_bytes=streamed(rows7[0]["sha256"]))
sizes["qwen7b_no_exclusion"] = res7all
OUT["sizes"] = sizes
# 7B: per-thread effect of the exclusion
cmp7 = {}
for t in sorted(d7all):
    a = pooled(d7all, t)
    b = pooled(d7, t)
    cmp7[t] = {"median_all": round(st.median(a), 2), "median_excl": round(st.median(b), 2),
               "cv_all": round(cv(a), 1), "cv_excl": round(cv(b), 1), "n_all": len(a), "n_excl": len(b)}
OUT["qwen7b_exclusion_sensitivity"] = cmp7
print("  7B exclusion sensitivity (t: median all/excl, CV all/excl):")
for t, v in cmp7.items():
    print("   t=%2d  %.2f / %.2f   CV %.1f / %.1f   n %d / %d"
          % (t, v["median_all"], v["median_excl"], v["cv_all"], v["cv_excl"], v["n_all"], v["n_excl"]))
# ratio of ratios with CI (0.5B vs 7B, independent bootstraps)
r05 = boot(d05, lambda r: cv(r[20]) / cv(r[16]))
r7 = boot(d7, lambda r: cv(r[20]) / cv(r[res7["peak_t"]]))
ror = [a / b for a, b in zip(r05, r7)]
OUT["ratio_of_ratios_0p5b_over_7b"] = {"point": round(res05["cv_ratio"] / res7["cv_ratio"], 2), "ci95": ci(ror)}
print("  ratio of CV ratios 0.5B/7.6B:", OUT["ratio_of_ratios_0p5b_over_7b"])

# ---------------------------------------------------------------- 3. the model
print("=" * 78)
print("3. Two-term model: tie rule, cost of the predicted count, out-of-sample Llama")
F_HZ = 2.4e9
TH = (1, 2, 3, 4)


def curves(paths):
    c = collections.defaultdict(dict)
    for p in paths:
        for r in load(os.path.join(DATA, p)):
            if r.get("phase") == "decode":
                c[(r["params_B"], r["tag"])][r["threads"]] = r["tok_s"]
    return c


def arts(perf_paths, curve):
    out = []
    for p in perf_paths:
        for r in load(os.path.join(DATA, p)):
            if "inst_per_token" not in r:
                continue
            v = curve.get((r["params_B"], r["tag"]))
            if not v or len(v) < 4:
                continue
            out.append(dict(tag=r["tag"], params=r["params_B"], B=float(streamed(r["sha256"])),
                            I=r["inst_per_token"], ipc=r["ipc_decode"], tp=v, peak=max(v, key=v.get)))
    return out


cq = curves(["homo_sweep.jsonl", "homo_sweep_add.jsonl", "homo_sweep_add_15b.jsonl"])
train = arts(["homo_perf.jsonl", "homo_perf_15b.jsonl"], cq)
cl = curves(["homo_sweep_add_llama.jsonl"])
llama = arts(["homo_perf_llama.jsonl"], cl)


def tvec(a, b1, bw):
    return [max(a["B"] / min(n * b1, bw), a["I"] / (a["ipc"] * F_HZ * n)) for n in TH]


def predict(a, b1, bw):
    t = tvec(a, b1, bw)
    m = min(t)
    return TH[next(i for i, x in enumerate(t) if x <= m + 1e-12)]   # first on the plateau


def is_tie(a, b1, bw):
    t = tvec(a, b1, bw)
    m = min(t)
    return sum(1 for x in t if abs(x - m) <= 1e-12 * max(1.0, m)) > 1


g1 = [x * 1e8 for x in range(10, 141, 2)]
gm = [x * 1e8 for x in range(60, 201, 2)]
grid = [(sum(predict(a, x, y) == a["peak"] for a in train), x, y) for x, y in itertools.product(g1, gm)]
best = max(grid, key=lambda z: (z[0], -z[2]))
hit, b1, bw = best
plateau = [(x, y) for s, x, y in grid if s == hit]
OUT["model"] = {
    "n_train": len(train), "hits": hit, "b1_GBps": round(b1 / 1e9, 2), "BWmax_GBps": round(bw / 1e9, 2),
    "tie_rule": "smallest thread count attaining the minimum predicted time (first point on the plateau)",
    "monotone_note": "both terms are non-increasing in n, so predicted time never rises; the model predicts the knee, not a decline",
    "n_grid_points_with_best_score": len(plateau),
    "BWmax_range_with_best_score_GBps": [round(min(y for _, y in plateau) / 1e9, 2), round(max(y for _, y in plateau) / 1e9, 2)],
    "b1_range_with_best_score_GBps": [round(min(x for x, _ in plateau) / 1e9, 2), round(max(x for x, _ in plateau) / 1e9, 2)],
}
print("  fit: %d/%d, b1=%.2f BWmax=%.2f ; best-score plateau: %d grid points, BWmax %s, b1 %s"
      % (hit, len(train), b1 / 1e9, bw / 1e9, len(plateau), OUT["model"]["BWmax_range_with_best_score_GBps"],
         OUT["model"]["b1_range_with_best_score_GBps"]))
# bytes-only model: argmin of B/min(n b1, BWmax) with first-on-plateau is ceil(BWmax/b1), independent of B
bo = set()
for x, y in itertools.product(g1, gm):
    bo.add(len({min(n for n in TH if min(n * x, y) >= min(4 * x, y) - 1e-6) for a in train}))
OUT["model"]["bytes_only_predicts_same_count_for_every_artifact"] = (bo == {1})


def cost_rows(pool, b1, bw):
    rows = []
    for a in pool:
        pr = predict(a, b1, bw)
        loss = 100 * (1 - a["tp"][pr] / a["tp"][a["peak"]])
        rows.append({"tag": a["tag"], "params": a["params"], "measured_peak": a["peak"], "predicted": pr,
                     "tie": is_tie(a, b1, bw), "throughput_loss_pct": round(loss, 2),
                     "loss_at_4_threads_pct": round(100 * (1 - a["tp"][4] / a["tp"][a["peak"]]), 2)})
    return rows


tr = cost_rows(train, b1, bw)
OUT["model"]["train_rows"] = tr
OUT["model"]["train_ties"] = sum(r["tie"] for r in tr)
OUT["model"]["train_mean_loss_pct"] = round(st.mean(r["throughput_loss_pct"] for r in tr), 2)
OUT["model"]["train_max_loss_pct"] = round(max(r["throughput_loss_pct"] for r in tr), 2)
OUT["model"]["train_mean_loss_if_always_4_pct"] = round(st.mean(r["loss_at_4_threads_pct"] for r in tr), 2)
print("  in-sample: ties in %d of %d ; loss from using predicted count: mean %.2f%% max %.2f%% (always-4: mean %.2f%%)"
      % (OUT["model"]["train_ties"], len(tr), OUT["model"]["train_mean_loss_pct"], OUT["model"]["train_max_loss_pct"],
         OUT["model"]["train_mean_loss_if_always_4_pct"]))
ll = cost_rows(llama, b1, bw)
OUT["model"]["llama_out_of_sample"] = ll
OUT["model"]["llama_hits"] = sum(r["predicted"] == r["measured_peak"] for r in ll)
OUT["model"]["llama_mean_loss_pct"] = round(st.mean(r["throughput_loss_pct"] for r in ll), 2) if ll else None
modal = collections.Counter(a["peak"] for a in train).most_common(1)[0][0]
OUT["model"]["llama_modal_baseline_hits"] = sum(a["peak"] == modal for a in llama)
print("  Llama out-of-sample (params frozen): %d/%d exact, mean loss %.2f%% ; modal(t=%d) baseline %d/%d"
      % (OUT["model"]["llama_hits"], len(ll), OUT["model"]["llama_mean_loss_pct"], modal,
         OUT["model"]["llama_modal_baseline_hits"], len(ll)))
for r in ll:
    print("    ", r)
# Also: across ALL grid points on the best-score plateau, how do Llama predictions vary?
lh = collections.Counter(sum(predict(a, x, y) == a["peak"] for a in llama) for x, y in plateau)
OUT["model"]["llama_hits_across_plateau_fits"] = dict(sorted(lh.items()))
print("  Llama hits across all equally good fits:", dict(sorted(lh.items())))
for r in tr:
    if r["predicted"] != r["measured_peak"]:
        print("   train miss:", r)

with open(os.path.join(HERE, "results.json"), "w") as f:
    json.dump(OUT, f, indent=1, default=str)
print("\nwrote results.json")
