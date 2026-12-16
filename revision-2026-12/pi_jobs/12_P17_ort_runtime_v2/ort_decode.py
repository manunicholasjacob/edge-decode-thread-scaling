"""Greedy decode of a transformers.js-style ONNX decoder (onnx-community export) with plain ONNX Runtime.
No tokenizer: the prompt is a fixed seeded list of token ids, which is all a throughput test needs.
Prints one JSON line with per-step decode times for each repetition."""
import argparse, json, os, resource, sys, time
import numpy as np
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--threads", type=int, required=True)
ap.add_argument("--prompt", type=int, default=128); ap.add_argument("--gen", type=int, default=128)
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--warm", type=int, default=16)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()

so = ort.SessionOptions()
so.intra_op_num_threads = a.threads
so.inter_op_num_threads = 1
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.enable_cpu_mem_arena = False
so.enable_mem_pattern = False
t0 = time.perf_counter()
sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
load_s = time.perf_counter() - t0
ins = {i.name: i for i in sess.get_inputs()}
outs = [o.name for o in sess.get_outputs()]
past_names = [n for n in ins if n.startswith("past_key_values")]
dt = {"tensor(float)": np.float32, "tensor(float16)": np.float16}

def empty_past():
    feed = {}
    for n in past_names:
        shp = ins[n].shape   # e.g. ['batch_size', 2, 'past_sequence_length', 64]
        dims = [1 if i == 0 else (d if isinstance(d, int) else 0) for i, d in enumerate(shp)]
        feed[n] = np.zeros(dims, dtype=dt.get(ins[n].type, np.float32))
    return feed

def present_to_past(res):
    m = dict(zip(outs, res))
    return {n: m[n.replace("past_key_values", "present")] for n in past_names}, m["logits"]

def step(ids, past, total_len):
    feed = {"input_ids": np.array([ids], dtype=np.int64)}
    if "attention_mask" in ins: feed["attention_mask"] = np.ones((1, total_len), dtype=np.int64)
    if "position_ids" in ins:
        feed["position_ids"] = np.arange(total_len - len(ids), total_len, dtype=np.int64)[None, :]
    feed.update(past)
    return present_to_past(sess.run(None, feed))

rng = np.random.default_rng(1700)
prompt = [int(x) for x in rng.integers(1000, 30000, size=a.prompt)]

def generate(n_new, n_prompt):
    past = empty_past(); ids = prompt[:n_prompt]
    t = time.perf_counter(); past, logits = step(ids, past, len(ids)); pre = time.perf_counter() - t
    tok = int(np.argmax(logits[0, -1])); L = len(ids); steps = []
    for _ in range(n_new):
        L += 1; t = time.perf_counter(); past, logits = step([tok], past, L); steps.append(time.perf_counter() - t)
        tok = int(np.argmax(logits[0, -1]))
    return pre, steps

if a.smoke:
    pre, steps = generate(8, 16)
    print(json.dumps({"smoke": True, "load_s": load_s, "prefill_s": pre, "steps": steps,
        "inputs": list(ins), "n_past": len(past_names), "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}))
    sys.exit(0)
generate(a.warm, 16)
reps = []
for r in range(a.reps):
    pre, steps = generate(a.gen, a.prompt)
    s = np.array(steps)
    reps.append({"prefill_s": pre, "prefill_tok_s": a.prompt / pre, "decode_tok_s": len(s) / s.sum(),
                 "step_ms_median": float(np.median(s) * 1e3), "step_ms_p95": float(np.percentile(s, 95) * 1e3),
                 "step_ms_max": float(s.max() * 1e3), "steps_ms": [round(x * 1e3, 3) for x in steps]})
print(json.dumps({"ort_version": ort.__version__, "threads": a.threads, "load_s": load_s,
    "allow_spinning": "default(1)", "affinity": sorted(os.sched_getaffinity(0)),
    "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "reps": reps}))
