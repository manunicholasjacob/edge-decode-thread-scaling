"""Recompute every P17 number that uses bytes per token, with file size (as printed) and with streamed bytes.

Streamed bytes per token = tensor bytes in the GGUF header, less the token-embedding table when the file also
stores a separate output.weight (untied: decode gathers one embedding row per token and streams output.weight).
For a tied file (no output.weight) the single table is streamed in full as the output matrix, so streamed = all
tensor bytes. Headers: gguf_tensor_tables_4dec.jsonl (gguf_tensor_table.py), matched to the records by sha256
via hf_tree.txt. Read-only on every P17 file. Usage: python -I recompute_p17_streamed.py
"""
import collections, itertools, json, math, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data")
EXP = os.path.dirname(HERE)
load = lambda p: [json.loads(l) for l in open(p) if l.strip()]

# ---------------- header table -> streamed bytes by sha256
sha_of = {}
for l in open(os.path.join(HERE, "hf_tree.txt")):
    repo, fn, size, oid = l.split()
    sha_of[fn] = (oid, int(size))
hdr = load(os.path.join(HERE, "gguf_tensor_tables_4dec.jsonl"))
by_file = {h["file"]: h for h in hdr}
STREAM, INFO = {}, {}
# 7.6B: two shards; the records give shard 1's sha256 and the sum of both shard sizes
s1 = by_file["qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"]; s2 = by_file["qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf"]
for h in hdr:
    if "00002-of" in h["file"]:
        continue
    tb = h["tensor_bytes"] + (s2["tensor_bytes"] if h is s1 else 0)
    fsize = sha_of[h["file"]][1] + (sha_of[s2["file"]][1] if h is s1 else 0)
    tied = h["output"] is None
    te = h["token_embd"]["bytes"]
    streamed = tb if tied else tb - te
    sha = sha_of[h["file"]][0]
    STREAM[sha] = streamed
    INFO[sha] = dict(label=h["label"], file=h["file"], fsize=fsize, tb=tb, te=te, tet=h["token_embd"]["type"],
                     out=None if tied else (h["output"]["type"], h["output"]["bytes"]), tied=tied, streamed=streamed)

print("=" * 100)
print("A. Per-file bytes (MB = 1e6 B)")
print("%-26s %6s %9s %9s %-7s %8s %-12s %9s %7s" % ("label", "tied", "file", "tensors", "embd", "embd MB", "output", "streamed", "file/str"))
for sha, i in INFO.items():
    print("%-26s %6s %9.1f %9.1f %-7s %8.1f %-12s %9.1f %7.3f" % (
        i["label"], "TIED" if i["tied"] else "untied", i["fsize"] / 1e6, i["tb"] / 1e6, i["tet"], i["te"] / 1e6,
        "-" if i["tied"] else "%s %.1f" % (i["out"][0], i["out"][1] / 1e6), i["streamed"] / 1e6, i["fsize"] / i["streamed"]))

# ---------------- B. laptop fractions of the 53.9 GB/s ceiling
print("=" * 100)
print("B. Laptop: peak median x bytes / 53.9 GB/s (peak medians from A_reanalysis/results.json)")
R = json.load(open(os.path.join(EXP, "A_reanalysis", "results.json")))
LAPSHA = {"qwen0.5b": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
          "llama1.2b": "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83",
          "qwen1.5b": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
          "qwen3b": "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
          "qwen7b": "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db"}
for tag in ("qwen0.5b", "llama1.2b", "qwen1.5b", "qwen3b", "qwen7b", "qwen7b_no_exclusion"):
    s = R["sizes"][tag]; sha = LAPSHA[tag.split("_")[0]]; i = INFO[sha]
    pk = s["peak_median"]
    f_old = i["fsize"] * pk / 53.9e9; f_new = i["streamed"] * pk / 53.9e9
    print("%-20s peak t=%2d %8.3f tok/s  file %.4f GB -> %.2f GB/s = %.1f%%   streamed %.4f GB -> %.2f GB/s = %.1f%%"
          "   roof line 53.9/B: %.2f -> %.2f tok/s" % (
              tag, s["peak_t"], pk, i["fsize"] / 1e9, i["fsize"] * pk / 1e9, 100 * f_old, i["streamed"] / 1e9,
              i["streamed"] * pk / 1e9, 100 * f_new, 53.9e9 / i["fsize"], 53.9e9 / i["streamed"]))

# ---------------- C. Pi format study: Table fam correlations and the matched pairs (fill_mech.py logic)
print("=" * 100)
print("C. Pi format study (fill_mech.py logic, bytes = file vs streamed)")
def pearson(x, y):
    mx, my = st.mean(x), st.mean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x)); sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)
curve = collections.defaultdict(dict)
for p in ("homo_sweep.jsonl", "homo_sweep_add.jsonl", "homo_sweep_add_15b.jsonl", "homo_sweep_add_llama.jsonl"):
    for r in load(os.path.join(PORT, p)):
        if r.get("phase") == "decode":
            curve[(r["params_B"], r["tag"])][r["threads"]] = r
perf = {}
for p in ("homo_perf.jsonl", "homo_perf_15b.jsonl", "homo_perf_llama.jsonl"):
    for r in load(os.path.join(PORT, p)):
        if "inst_per_token" in r:
            perf[(r["params_B"], r["tag"])] = r
recs = []
for k in sorted(perf, key=lambda k: (k[0], perf[k]["inst_per_token"])):
    v = curve.get(k)
    if not v or len(v) < 4:
        continue
    p = perf[k]; tp = {t: v[t]["tok_s"] for t in v}; pk = max(tp, key=tp.get)
    assert p["sha256"] in STREAM, k
    assert p["bytes"] == INFO[p["sha256"]]["fsize"], (k, p["bytes"], INFO[p["sha256"]]["fsize"])
    recs.append(dict(params=k[0], tag=k[1], inst=p["inst_per_token"], ipc=p["ipc_decode"], peak=pk,
                     decline=100 * (1 - tp[4] / tp[pk]), file=float(p["bytes"]), streamed=float(STREAM[p["sha256"]]),
                     tp=tp))
print("artifacts:", len(recs), "(all sha256-matched to a header; recorded bytes == HF file size for all)")
fams = {"Pooled": recs, "Fam (0.5B)": [r for r in recs if r["params"] == 0.5],
        "Fif (1.5B)": [r for r in recs if r["params"] == 1.5], "Lla (1.2B)": [r for r in recs if r["params"] == 1.24]}
for nm, fr in fams.items():
    for key in ("file", "streamed"):
        print("  %-11s n=%2d  bytes=%-8s r(bytes,peak)=%+.2f  r(bytes,decline)=%+.2f" % (
            nm, len(fr), key, pearson([r[key] for r in fr], [float(r["peak"]) for r in fr]),
            pearson([r[key] for r in fr], [r["decline"] for r in fr])))
def rec(tag, params=0.5):
    return next(r for r in recs if r["tag"] == tag and r["params"] == params)
for nm, a, b in (("Bytes F16/Q4_0", rec("F16"), rec("Q4_0")), ("Inst Q5_0/Q4_0", rec("Q5_0"), rec("Q4_0"))):
    print("  pair %-15s byte ratio file %.3f -> streamed %.3f   MB file %.0f/%.0f -> streamed %.0f/%.0f" % (
        nm, a["file"] / b["file"], a["streamed"] / b["streamed"], a["file"] / 1e6, b["file"] / 1e6,
        a["streamed"] / 1e6, b["streamed"] / 1e6))
f = rec("F16")
for key in ("file", "streamed"):
    print("  F16 %s GB %.2f ; beaten (fewer bytes, larger decline) %d ; wrong-sign count %d" % (
        key, f[key] / 1e9, len([r for r in recs if r[key] < f[key] and r["decline"] > f["decline"]]),
        sum(1 for a in recs if any(a[key] > b[key] * 1.1 and a["decline"] < b["decline"] - 1.0 for b in recs))))

# ---------------- D. two-term model (fit_model.py + reanalyze.py section 3 logic)
print("=" * 100)
print("D. Two-term model, B = file vs streamed")
F_HZ = 2.4e9; TH = (1, 2, 3, 4)
g1 = [x * 1e8 for x in range(10, 141, 2)]; gm = [x * 1e8 for x in range(60, 201, 2)]
def arts(paths, key):
    out = []
    for p in paths:
        for r in load(os.path.join(PORT, p)):
            if "inst_per_token" not in r:
                continue
            v = curve.get((r["params_B"], r["tag"]))
            if not v or len(v) < 4:
                continue
            tp = {t: v[t]["tok_s"] for t in TH}
            B = float(r["bytes"]) if key == "file" else float(STREAM[r["sha256"]])
            out.append(dict(tag=r["tag"], params=r["params_B"], B=B, I=r["inst_per_token"], ipc=r["ipc_decode"],
                            tp=tp, peak=max(tp, key=tp.get)))
    return out
def tvec(a, b1, bw):
    return [max(a["B"] / min(n * b1, bw), a["I"] / (a["ipc"] * F_HZ * n)) for n in TH]
def predict(a, b1, bw):
    t = tvec(a, b1, bw); m = min(t)
    return TH[next(i for i, x in enumerate(t) if x <= m + 1e-12)]
def predict_fm(a, b1, bw):   # fit_model.py's loop: strict improvement, same as first-on-plateau
    best, bt = None, None
    for n in TH:
        t = max(a["B"] / min(n * b1, bw), a["I"] / (a["ipc"] * F_HZ * n))
        if best is None or t < best - 1e-12:
            best, bt = t, n
    return bt
def is_tie(a, b1, bw):
    t = tvec(a, b1, bw); m = min(t)
    return sum(1 for x in t if abs(x - m) <= 1e-12 * max(1.0, m)) > 1
def fit(pool, pred=predict):
    grid = [(sum(pred(a, x, y) == a["peak"] for a in pool), x, y) for x, y in itertools.product(g1, gm)]
    return max(grid, key=lambda z: (z[0], -z[2])), grid
for key in ("file", "streamed"):
    train = arts(["homo_perf.jsonl", "homo_perf_15b.jsonl"], key)
    llama = arts(["homo_perf_llama.jsonl"], key)
    (hit, b1, bw), grid = fit(train)
    (hit2, b1b, bwb), _ = fit(train, predict_fm)
    plateau = [(x, y) for s, x, y in grid if s == hit]
    loo = sum(predict_fm(a, *fit(train[:i] + train[i + 1:], predict_fm)[0][1:]) == a["peak"] for i, a in enumerate(train))
    def pb(a, x, y):
        best, bt = None, None
        for n in TH:
            t = a["B"] / min(n * x, y)
            if best is None or t < best - 1e-12:
                best, bt = t, n
        return bt
    bonly = max(sum(pb(a, x, y) == a["peak"] for a in train) for x, y in itertools.product(g1, gm))
    errs = [abs(predict_fm(a, b1b, bwb) - a["peak"]) for a in train]
    loss = [100 * (1 - a["tp"][predict(a, b1, bw)] / a["tp"][a["peak"]]) for a in train]
    four = [100 * (1 - a["tp"][4] / a["tp"][a["peak"]]) for a in train]
    ties = sum(is_tie(a, b1, bw) for a in train)
    lh = sum(predict(a, b1, bw) == a["peak"] for a in llama)
    lloss = [100 * (1 - a["tp"][predict(a, b1, bw)] / a["tp"][a["peak"]]) for a in llama]
    lpred = [predict(a, b1, bw) for a in llama]
    lh_plateau = collections.Counter(sum(predict(a, x, y) == a["peak"] for a in llama) for x, y in plateau)
    print("  B=%-8s n=%d hits %d/%d (fit_model loop %d, b1 %.1f BWmax %.1f) b1=%.1f GB/s BWmax=%.1f GB/s = %.0f%% of 13.98 ;"
          " plateau %d pts BWmax %.1f..%.1f b1 %.1f..%.1f" % (
              key, len(train), hit, len(train), hit2, b1b / 1e9, bwb / 1e9, b1 / 1e9, bw / 1e9, 100 * bw / 1e9 / 13.98,
              len(plateau), min(y for _, y in plateau) / 1e9, max(y for _, y in plateau) / 1e9,
              min(x for x, _ in plateau) / 1e9, max(x for x, _ in plateau) / 1e9))
    print("     LOO %d/%d ; bytes-only %d/%d ; modal %s ; MAE %.2f max err %d ; ties %d/%d" % (
        loo, len(train), bonly, len(train), collections.Counter(a["peak"] for a in train).most_common(1),
        sum(errs) / len(errs), max(errs), ties, len(train)))
    print("     loss mean %.2f%% max %.2f%% ; always-4 mean %.2f%%" % (st.mean(loss), max(loss), st.mean(four)))
    print("     Llama: predicted %s measured %s hits %d/5 mean loss %.2f%% ; hits across plateau fits %s" % (
        lpred, [a["peak"] for a in llama], lh, st.mean(lloss), dict(lh_plateau)))
    print("     table rows (tag, B GB, meas, pred):", [("%.1f %s" % (a["params"], a["tag"]), round(a["B"] / 1e9, 2),
          a["peak"], predict_fm(a, b1b, bwb)) for a in sorted(train, key=lambda a: (a["params"], a["I"]))])

# ---------------- E. Pi job 50 (gen_numbers_dram.py logic) with streamed denominators
print("=" * 100)
print("E. Pi job 50 measured traffic vs file and vs streamed")
J = load(os.path.join(EXP, "pi_jobs", "50_P17_dram_traffic", "results", "dram_traffic.jsonl"))
J50 = {"q05_q80": "qwen2.5-0.5b-instruct-q8_0.gguf", "q05_q40": "qwen2.5-0.5b-instruct-q4_0.gguf",
       "q05_q4km": "qwen2.5-0.5b-instruct-q4_k_m.gguf", "q15_q40": "qwen2.5-1.5b-instruct-q4_0.gguf"}
str50 = {m: INFO[sha_of[f][0]]["streamed"] for m, f in J50.items()}
str50["q3_q2k"] = 1268799488   # 3B Q2_K header read by R1 (gguf_headers_4dec.txt); not in the paper's format study
cell = collections.defaultdict(dict)
for r in J:
    cell[(r["model"], r["threads"], r["pass"])][r["n_gen"]] = r
per = collections.defaultdict(list)
for (m, t, p), d in cell.items():
    lo, hi = d[64], d[192]
    b = (hi["ll_cache_miss_rd"] - lo["ll_cache_miss_rd"]) * 64 / 128
    per[(m, t)].append((b, b / hi["file_bytes"], b / str50[m], hi["tok_s"], hi["file_bytes"]))
med = {k: tuple(st.median(x[i] for x in v) for i in range(5)) for k, v in per.items()}
rf = [med[k][1] for k in med]; rs = [med[k][2] for k in med]
print("  measured/file %.3f..%.3f (macro RatioMin/Max %.0f/%.0f) ; measured/streamed %.3f..%.3f" % (
    min(rf), max(rf), 100 * min(rf), 100 * max(rf), min(rs), max(rs)))
for m in ["q05_q80", "q05_q40", "q05_q4km", "q15_q40", "q3_q2k"]:
    pk = max((1, 2, 3, 4), key=lambda t: med[(m, t)][3])
    fb = med[(m, pk)][4]
    print("  %-9s file %.1f MB streamed %.1f MB ; at peak t=%d: file x rate %.1f%% of 13.98, streamed x rate %.1f%%,"
          " measured %.1f%% ; median ratio file %.2f streamed %.3f" % (
              m, fb / 1e6, str50[m] / 1e6, pk, 100 * fb * med[(m, pk)][3] / 1e9 / 13.98,
              100 * str50[m] * med[(m, pk)][3] / 1e9 / 13.98, 100 * med[(m, pk)][0] * med[(m, pk)][3] / 1e9 / 13.98,
              st.median(med[(m, t)][1] for t in (1, 2, 3, 4)), st.median(med[(m, t)][2] for t in (1, 2, 3, 4))))
    for t in (1, 2, 3, 4):
        print("      t=%d tok/s %.2f file x rate %.2f GB/s (%.1f%%)  streamed x rate %.2f GB/s (%.1f%%)" % (
            t, med[(m, t)][3], fb * med[(m, t)][3] / 1e9, 100 * fb * med[(m, t)][3] / 1e9 / 13.98,
            str50[m] * med[(m, t)][3] / 1e9, 100 * str50[m] * med[(m, t)][3] / 1e9 / 13.98))

# ---------------- F. Pi format study: bytes x peak decode rate / 13.98 GB/s (not printed in P17; M8.1 context)
print("=" * 100)
print("F. Pi format study: peak decode rate x bytes as a share of the 13.98 GB/s ceiling")
for r in sorted(recs, key=lambda r: (r["params"], r["tag"])):
    pk = r["tp"][r["peak"]]; t1 = r["tp"][1]
    print("  %-4s %-7s peak t=%d %.2f tok/s: file %.1f%% streamed %.1f%%   | t=1 %.2f tok/s: file %.2f GB/s (%.1f%%) streamed %.2f GB/s (%.1f%%)" % (
        r["params"], r["tag"], r["peak"], pk, 100 * r["file"] * pk / 1e9 / 13.98, 100 * r["streamed"] * pk / 1e9 / 13.98,
        t1, r["file"] * t1 / 1e9, 100 * r["file"] * t1 / 1e9 / 13.98, r["streamed"] * t1 / 1e9, 100 * r["streamed"] * t1 / 1e9 / 13.98))

# ---------------- G. exact values behind rounded macros
print("=" * 100)
print("G. Unrounded values behind the macros")
for tag in ("qwen0.5b", "qwen7b"):
    s = R["sizes"][tag]; i = INFO[LAPSHA[tag]]
    print("  %s EstFrac file %.4f%% streamed %.4f%% ; RoofFrac (peak / (53.9/B)) file %.4f streamed %.4f" % (
        tag, 100 * i["fsize"] * s["peak_median"] / 53.9e9, 100 * i["streamed"] * s["peak_median"] / 53.9e9,
        100 * s["peak_median"] / (53.9e9 / i["fsize"]), 100 * s["peak_median"] / (53.9e9 / i["streamed"])))
for nm, fr in fams.items():
    print("  %-11s r(bytes,peak) %+.4f -> %+.4f ; r(bytes,decline) %+.4f -> %+.4f" % (
        nm, pearson([r["file"] for r in fr], [float(r["peak"]) for r in fr]),
        pearson([r["streamed"] for r in fr], [float(r["peak"]) for r in fr]),
        pearson([r["file"] for r in fr], [r["decline"] for r in fr]),
        pearson([r["streamed"] for r in fr], [r["decline"] for r in fr])))
