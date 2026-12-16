P17 plan item P4 (TPDS AE and R3.2: "single runtime; evaluate ONNX Runtime, MLC-LLM or Ollama").
Second runtime on the same Pi 5: plain ONNX Runtime 1.24.4 (~/e3venv, MLAS kernels, its own intra-op
thread pool, not ggml's barrier) decoding Qwen2.5-0.5B-Instruct int8 (onnx-community model_int8.onnx,
512 MB, sha256 recorded, deleted at the end), fixed 16-token seeded prompt (v2: 128 tokens ran out of memory in job 11), 128 greedy decode steps,
3 reps per cell, per-step times recorded. Arms per pass (seeded permutation, 3 passes):
T1..T4 = 1 to 4 intra-op threads unpinned; A_t3 = 3 threads on cores 0-2 (taskset), core 3 idle;
B_t3_loaded = A_t3 plus a busy spinner pinned to core 3; D_t4_loaded = 4 threads plus one unpinned spinner.
These are the E1 arms, so the result says whether the oversubscription collapse is a llama.cpp/ggml
property or happens in another runtime too. Same-format llama.cpp reference: job 10 (Q8_0, threads 1 to 4).
Expected about 40 min. Feeds: P17 Limitations "single runtime" sentence and triage row 25; a small
table next to tab:pihead if it is clean. Memory watchdog kills the cell if MemAvailable < 200 MB.
Results: results/ort_runtime.jsonl, results/run.log, results/model_info.txt, results/smoke.json
