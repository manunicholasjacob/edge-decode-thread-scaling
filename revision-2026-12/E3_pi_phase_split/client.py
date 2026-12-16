#!/usr/bin/env python3
"""Streaming client for E3. Records every token's arrival time.

Usage: client.py PORT CFG T TB PASS POS NREQ SHA  -> one JSON line per measured request.
Standard library only. The prompt is a fixed, deterministic text of about 512 tokens.
"""
import json
import sys
import time
import urllib.request

port, cfg, t, tb, p, pos, nreq, sha = sys.argv[1:9]
URL = "http://127.0.0.1:%s/completion" % port
BASE = ("The memory system of a small computer moves data between the processor and main "
        "memory over a shared bus, and the rate at which it can do so limits how quickly a "
        "language model can produce each new word. ")
PROMPT = BASE * 13   # roughly 500 to 520 tokens with the Qwen2.5 tokenizer


def run(n_predict):
    body = json.dumps({"prompt": PROMPT, "n_predict": n_predict, "ignore_eos": True, "stream": True,
                       "cache_prompt": False, "temperature": 0.0, "seed": 1}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    arrivals, timings, n_prompt = [], None, None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            now = time.perf_counter()
            if d.get("content"):
                arrivals.append(now - t0)
            if d.get("stop"):
                timings = d.get("timings")
                n_prompt = d.get("tokens_evaluated")
                break
    return arrivals, timings, n_prompt, time.perf_counter() - t0


run(16)  # warm-up, discarded
for i in range(int(nreq)):
    arr, tim, npr, total = run(128)
    gaps = [b - a for a, b in zip(arr, arr[1:])]
    print(json.dumps({"cfg": cfg, "threads": int(t), "threads_batch": int(tb), "pass": int(p),
                      "position_in_pass": int(pos), "request": i, "sha256": sha,
                      "read_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "ttft_s": arr[0] if arr else None, "total_s": total, "n_tokens_streamed": len(arr),
                      "n_prompt_tokens": npr, "server_timings": tim, "inter_token_s": gaps}))
    sys.stdout.flush()
