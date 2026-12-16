P17 plan item P5, Pi version (TPDS R1.4: "97% of the DRAM ceiling is file size times rate, not measured traffic").
Measures DRAM read traffic per decoded token on the Pi 5 with the PMU event P9 validated as a byte proxy
(ll_cache_miss_rd x 64, exact to 0.7% on known-traffic kernels, P9 RESULTS_22nov E1), by difference:
(count at -n 192 minus count at -n 64) / 128 tokens, so model load, repacking and warm-up cancel.
Models already on the Pi: Qwen2.5-0.5B Q4_K_M, Q4_0, Q8_0; Qwen2.5-1.5B Q4_0; Qwen2.5-3B Q2_K. Threads 1 to 4,
2 passes, seeded order. Output per cell: bytes/token, ratio to file bytes, achieved GB/s (bytes/token x tok/s).
Expected about 70 min. Feeds: the "file-bytes estimate" label in Sec. VII (the Pi now has measured traffic, the
laptop figure stays an estimate), triage row 17, the format-study sentence "bytes set the knee".
Results: results/dram_traffic.jsonl, results/summary.txt, results/run.log
