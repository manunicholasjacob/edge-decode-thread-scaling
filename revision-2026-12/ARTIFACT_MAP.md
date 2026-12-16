# Revised manuscript (December 2026): where every table and figure comes from

Paths under `data/`, `code/` and `tools/` are the records and scripts released with the first version.
Paths under `revision-2026-12/` are the records and scripts added for the revision. Macro files named
`numbers_rev.tex`, `numbers_dram.tex` and `numbers_repeat.tex` are written to `revision-2026-12/macros/`;
the other `numbers_*.tex` files are in `paper/`.

| Item in the revised manuscript | Records | Script that computes it | Macro file |
|---|---|---|---|
| Fig. 1 | `data/randomized_sweep.jsonl`, `data/randomized_sweep_7b.jsonl`, `data/homo_sweep*.jsonl` | `revision-2026-12/fig/gen_fig_threads_jpdc.py`, a copy of `code/gen_fig_threads.py` with three cosmetic label changes (same data and filters; stall exclusion imported from `code/analyze_headroom_sizes.py`); since 6 Dec the centre panel's horizontal line is 53.9 GB/s over the streamed bytes (`code/streamed_bytes.py`), 12.33 tok/s instead of 11.51 | none (PDF) |
| Table 1, laptop curve with intervals | `data/randomized_sweep.jsonl` | `revision-2026-12/A_reanalysis/reanalyze.py` (cluster bootstrap over passes) | `numbers_rev.tex` (`\nrTableLapCI`) |
| Sec. 4 slow cells, between-cell share | `data/randomized_sweep*.jsonl` | `revision-2026-12/A_reanalysis/cell_level.py` | `numbers_rev.tex` |
| Sec. 5 / Table on P-core placement and frequency (E4) | `revision-2026-12/E4_laptop_pcore/laptop_pcore.jsonl`, `freq_*.csv`, `cpu_map.csv` | `revision-2026-12/E4_laptop_pcore/laptop_pcore.sh`, `freq_sampler.ps1`, `cpu_map.ps1`; numbers by `revision-2026-12/gen_numbers_rev.py` | `numbers_rev.tex` (`\nrTableEfour`) |
| Table 2, prefill | `data/randomized_sweep.jsonl` | `code/fill_laptop_rand.py` | `numbers_laptop.tex` |
| Table 3, laptop spare-processor test | `data/headroom_test.jsonl` | `code/analyze_headroom_sizes.py` | `numbers_new.tex` |
| Pi spare-core and oversubscription test (E1) | `revision-2026-12/E1_pi_headroom/pi_headroom.jsonl` | `revision-2026-12/E1_pi_headroom/pi_headroom.sh`; `revision-2026-12/gen_numbers_rev.py` | `numbers_rev.tex` (`\nrTableEone`) |
| Table on model size | `data/randomized_sweep.jsonl`, `data/randomized_sweep_sizes.jsonl`, `data/randomized_sweep_7b.jsonl` | `revision-2026-12/A_reanalysis/reanalyze.py`, `cell_level.py` | `numbers_rev.tex` (`\nrTableSizes`) |
| Table on model size, 7.6B repeat row (clean rerun of 5 Dec 2026) | `revision-2026-12/clean7b_5dec/raw/randomized_sweep_7b_clean_5dec.jsonl`, `cell_bg.log`; the September and 4 Dec runs in `randomized_sweep_7b_sep22_dec4.jsonl` for comparison | `revision-2026-12/clean7b_5dec/analyze_clean7b.py`, then `gen_numbers_repeat.py` | `numbers_repeat.tex` (`\nrTableSizesRepeat`) |
| Within-family correlations, format study table | `data/homo_sweep*.jsonl`, `data/homo_perf*.jsonl` | `code/fill_mech.py` (bytes per token = streamed bytes from `code/streamed_bytes.py` since 6 Dec) | `numbers_mech.tex` |
| Two-term model numbers (tie rule, cost, Llama out of sample) | `data/homo_sweep*.jsonl`, `data/homo_perf*.jsonl` | `revision-2026-12/A_reanalysis/reanalyze.py` (section 3); fit as in `code/fit_model.py`; $B$ = streamed bytes (`code/streamed_bytes.py`) since 6 Dec | `numbers_rev.tex`, `numbers_model.tex` |
| Energy table | `data/homo_sweep*.jsonl` (PMIC fields) | `code/fill_energy.py` | `numbers_energy.tex` |
| Context depth (E2) | `revision-2026-12/E2_pi_context_depth/pi_depth.jsonl` | `revision-2026-12/E2_pi_context_depth/pi_depth.sh`; `revision-2026-12/gen_numbers_rev.py` | `numbers_rev.tex` (`\nrTableEtwo`) |
| Phase split and per-token latency (E3) | `revision-2026-12/E3_pi_phase_split/pi_phase_split.jsonl` | `revision-2026-12/E3_pi_phase_split/pi_phase_split.sh`, `client.py`; `revision-2026-12/gen_numbers_rev.py` | `numbers_rev.tex` (`\nrTableEthree`) |
| Table dram (measured DRAM traffic, Pi job 50) and the Method's traffic sentences | `revision-2026-12/pi_jobs/50_P17_dram_traffic/results/dram_traffic.jsonl` | `revision-2026-12/gen_numbers_dram.py` | `numbers_dram.tex` |
| Streamed bytes per token (Method "Bandwidth estimate.", Sec. sizes fractions, Table fam, two-term model, Fig. 1 line) | GGUF header reads: `revision-2026-12/bytes/gguf_tensor_tables_4dec.jsonl` (from `gguf_tensor_table.py`), `hf_tree.txt` (sizes and sha256), `header_slices_sha256_4dec.txt` | `revision-2026-12/bytes/make_streamed_bytes.py` writes `code/streamed_bytes.py`; `revision-2026-12/bytes/recompute_p17_streamed.py` recomputes every number both ways (log `recompute_p17_streamed_4dec.txt`) | used by the scripts above |
| Model families (Limitations; Qwen3 at two sizes) | `revision-2026-12/pi_jobs/10_P17_qwen3_family/`, `revision-2026-12/pi_jobs/51_P17_qwen3_1p7b/results/qwen3_1p7b.jsonl` | summary in each job folder | typed in text |
| Second runtime (Limitations, ONNX Runtime) | `revision-2026-12/pi_jobs/12_P17_ort_runtime_v2/results/ort_runtime.jsonl` | `summary.txt` in the job folder | typed in text |
| Pi order control (text) | `data/pi_order_control.jsonl` | `code/pi_order_control.sh` (summary printed at end) | typed in text, checked against the file |
| Laptop sequential falls 15.2 to 61.4% (text) | `data/laptop_sweep_seq.jsonl`, `data/laptop_sweep_rerun.jsonl`, `data/order_control.jsonl` | `tools/order_control.py` | typed in text |

The manuscript's copies of the macro files differ from the generated ones only in two cosmetic hand edits:
the generated comment line's double hyphen became a semicolon, and the energy table's "--" (no penalty)
became "none".

The 53.9 GB/s laptop ceiling and the 13.98 GB/s Pi ceiling are constants measured once with a separate
bandwidth probe; they are not recomputable from these files.
