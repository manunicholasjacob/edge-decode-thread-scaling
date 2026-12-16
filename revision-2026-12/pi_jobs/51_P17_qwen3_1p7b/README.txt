P17 plan item P6, second size (TPDS R2.6). Qwen3-1.7B Q4_0 (unsloth GGUF, 1.06 GB, downloaded here, sha256 recorded,
deleted at the end) against Qwen2.5-1.5B Q4_0 already on the Pi: same format, same build, llama-bench -p 128 -n 128
-r 5, threads 1 to 4, both models interleaved in a seeded permutation per pass, 5 passes. Needs 1,250 MB free disk
(checks, exits otherwise). Expected about 70 min. Feeds: the same scope sentence as job 10 (newer family at a
second size). Results: results/qwen3_1p7b.jsonl, results/summary.txt, results/model_info.txt
