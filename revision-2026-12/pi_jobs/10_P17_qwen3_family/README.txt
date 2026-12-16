P17 plan item P6 (TPDS R2.6: "models two years old"; newer model family).
Qwen3-0.6B Q8_0 (official Qwen GGUF, downloaded here, sha256 recorded, deleted at the end) against the
Qwen2.5-0.5B Q8_0 already on the Pi, same format, same build, llama-bench -p 128 -n 128 -r 5,
threads 1 to 4, both models interleaved in a seeded permutation per pass, 5 passes (40 cells).
Expected about 50 min. Feeds: P17 scope sentence on model age (Limitations "Qwen3 named as future work")
and the knee statement (bytes set the knee): does the thread optimum of the newer family match the older one.
Results: results/qwen3_family.jsonl, results/run.log, results/model_info.txt
