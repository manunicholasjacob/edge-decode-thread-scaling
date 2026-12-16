# Records added for the revised manuscript (December 2026)

These are the records and scripts the revised manuscript adds to the first version. `ARTIFACT_MAP.md`
maps every table and figure of the revised manuscript to its records, its script and its macro file.

| Folder | What it holds |
|---|---|
| `E1_pi_headroom/` | Raspberry Pi 5 spare-core and oversubscription test: five arms, four passes (`pi_headroom.jsonl`, runner, run log) |
| `E2_pi_context_depth/` | Pi decode at KV depths 0, 1,024 and 4,096, threads 2 to 4, two randomized passes |
| `E3_pi_phase_split/` | Separate prefill and decode thread counts through `llama-server`, with streamed per-token latency (runner and client) |
| `E4_laptop_pcore/` | i7-12700H P-core pinning with a per-core frequency log: CPU-set map, per-cell records, frequency samples, background-load trace |
| `A_reanalysis/` | Re-analysis of the first version's records: cluster bootstrap over passes, model tie rule and held-out Llama, cell-level variance split |
| `clean7b_5dec/` | Clean rerun of the 7.6B grid (5 Dec 2026) with its raw records in `raw/`, summarised with the same definitions |
| `bytes/` | Bytes streamed per decoded token, from each model file's GGUF header; writes `code/streamed_bytes.py` |
| `pi_jobs/` | Pi jobs cited in the text: Qwen3 family (10, 51), ONNX Runtime as a second runtime (12), measured DRAM traffic (50) |
| `fig/` | Figure 1 of the revised manuscript |
| `macros/` | `numbers_rev.tex`, `numbers_dram.tex` and `numbers_repeat.tex`, as generated |

`run_all_headless.sh` and `CHAIN.log` are the Pi chain that ran E1 to E3 back to back on 3 Dec 2026.

## Regenerating the revision's macro files

Standard library only, from the repository root:

```bash
python revision-2026-12/A_reanalysis/reanalyze.py        # about a minute (bootstrap)
python revision-2026-12/A_reanalysis/cell_level.py
python revision-2026-12/clean7b_5dec/analyze_clean7b.py
python revision-2026-12/clean7b_5dec/gen_numbers_repeat.py
python revision-2026-12/gen_numbers_rev.py
python revision-2026-12/gen_numbers_dram.py
git diff --exit-code
```

The bootstrap seeds are fixed, so the JSON summaries and the three macro files come back unchanged.
`python revision-2026-12/bytes/recompute_p17_streamed.py` recomputes every bytes-per-token number both
ways, by file size and by streamed bytes; its output is `bytes/recompute_p17_streamed_4dec.txt`.

## Change to the first version's code

Since the revision, bytes per token in `code/fill_mech.py` and `code/fit_model.py` are the bytes decode
streams (`code/streamed_bytes.py`), not the file size. The token-embedding table is left out when a file
also stores a separate output matrix. This changes the byte correlations in `paper/numbers_mech.tex` and
the bytes column and bandwidth figures in `paper/numbers_model.tex`. Only numbers derived from bytes per
token change; no throughput or timing number does.

## Notes

- Model files are not included. Each record carries the file's sha256 or byte count, and
  `bytes/hf_tree.txt` lists the Hugging Face files with their sizes and hashes.
- In the E4 background-load trace (`bg_trace_E4_a2.csv`, `bgwatch_meta_a2.json`) the names of the
  background processes are replaced by `(names removed)`. The CPU percentages are unchanged.
- The scripts' paths were changed from the author's working folders to paths in this repository.
