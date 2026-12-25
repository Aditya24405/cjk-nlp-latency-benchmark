# Reproduction guide

All commands are for Windows 11 PowerShell from the repository root with the virtual environment active. The benchmarks were run on an Intel Core i7-13650HX laptop with an NVIDIA RTX 4060 Laptop GPU (8 GB), plugged in and in performance mode, with nothing else running.

## 1. Environment

```powershell
.\scripts\setup_env.ps1
.\.venv\Scripts\Activate.ps1
. .\scripts\set_env.ps1
```

The benchmarks refuse to start unless the thread variables of `scripts/set_env.ps1` are set. Dot-source the script in every new shell. Tested with Python 3.10.11, torch 2.6.0+cu124, transformers 4.48.3 and onnxruntime-gpu 1.23.2. The environment of the reported run is recorded in `results/env_manifest.json`.

## 2. Corpora and models

```powershell
python -m src.data.build_ja_corpus
python -m src.data.build_opus_corpus --lang zh
python -m src.data.build_opus_corpus --lang ko
python -m src.data.corpus_audit
python -m src.models.export_onnx
```

The Japanese pool must be created first, see `docs/DATA_NOTICE.md`.

## 3. Smoke test

```powershell
python -m src.benchmarks.run_all --smoke-test
python -m src.stats.run_stats --smoke-test
```

## 4. Full benchmark

```powershell
python -m src.benchmarks.run_all
python -m src.fidelity.fidelity_audit
python -m src.fidelity.flag_diagnostic
python -m src.benchmarks.local_tuned
python -m src.benchmarks.local_gpu_baselines
python -m src.benchmarks.hybrid_heldout --run-id 0
```

Run `hybrid_heldout` for run ids 0 to 4. The local, HTTP and hybrid phases of `run_all` each take five runs. Keep the laptop plugged in and idle during every timed run.

## 5. Statistics, figures and checks

```powershell
python -m src.stats.run_stats
python -m src.stats.hybrid_run_level
python -m src.stats.tuned_stats
python -m src.stats.tuned_slow_blocks
python -m src.stats.gpu_baseline_stats
python -m src.stats.hybrid_heldout_stats
python -m src.figures.make_figures
python -m src.figures.figure_tuned
python -m src.audit.reconcile_extra
```

## 6. Manuscript tables and figures

All files named below are written under `results/tables/stats` unless stated otherwise.

| Manuscript item | Result file | Produced by |
|---|---|---|
| Tables 1 and 2, corpus statistics | `results/tables/corpus` | `src.data.corpus_audit` |
| Table 3, request counts | `config/benchmark_config.json` and the HTTP and hybrid logs | `src.benchmarks.run_all` |
| Table 4, local latency | `local_descriptives.csv` | `src.stats.run_stats` |
| Table 5, speed ratios | `local_paired_comparisons.csv` | `src.stats.run_stats` |
| Table 6, timing boundary | `local_timing_boundary_sensitivity.csv` | `src.stats.run_stats` |
| Tables 7 and 8, tuned rerun | `tuned_selected_threads.csv`, `tuned_descriptives.csv`, `tuned_slow_block_sensitivity.csv`, `tuned_comparison.csv` | `src.benchmarks.local_tuned`, `src.stats.tuned_stats`, `src.stats.tuned_slow_blocks` |
| Tables 9 and 10, GPU comparators | `gpu_baseline_descriptives.csv`, `gpu_baseline_comparison.csv` | `src.benchmarks.local_gpu_baselines`, `src.stats.gpu_baseline_stats` |
| Table 11, sequential HTTP | `http_sequential.csv` | `src.stats.run_stats` |
| Table 12, concurrency | `http_concurrency.csv` | `src.stats.run_stats` |
| Table 13, fidelity by language | `fidelity_by_language.csv` | `src.fidelity.fidelity_audit`, `src.stats.run_stats` |
| Table 14, quantization variants | `ablation_variant_fidelity.csv` | `src.benchmarks.ablation_bench`, `src.stats.run_stats` |
| Tables B1 and B2, punctuation diagnostic | `results/tables/diagnostics` | `src.fidelity.flag_diagnostic` |
| Tables C1 and C2, hybrid cells and cost model | `hybrid_cells_aggregate.csv`, `hybrid_cost_model_run_level.csv` | `src.stats.run_stats`, `src.stats.hybrid_run_level` |
| Tables C3 and C4, hybrid tails | `hybrid_tail_pooled.csv`, `hybrid_tail_per_run.csv` | `src.stats.hybrid_run_level` |
| Table C5, held-out rerun | `hybrid_heldout_summary.csv`, `hybrid_heldout_thresholds.csv` | `src.benchmarks.hybrid_heldout`, `src.stats.hybrid_heldout_stats` |
| Table D1, thread sensitivity | `ablation_thread_scaling.csv` | `src.benchmarks.ablation_bench`, `src.stats.run_stats` |
| Table D2, block medians | `tuned_block_medians.csv` | `src.stats.tuned_slow_blocks` |
| Table D3, GPU exclusion sensitivity | `gpu_baseline_comparison_excl_slow.csv` | `src.stats.gpu_baseline_stats` |
| Figure 1, architecture | `results/assets/fig1_architecture` | `src.figures.make_figures` |
| Figure 2, local latency | `results/assets/fig2_local_latency` | `src.figures.make_figures` |
| Figure 3, stage breakdown | `results/assets/fig3_stage_breakdown` | `src.figures.make_figures` |
| Figure 4, tuned rerun | `results/assets/fig8_tuned_rerun` | `src.figures.figure_tuned` |
| Figure 5, HTTP concurrency | `results/assets/fig5_http_concurrency` | `src.figures.make_figures` |
| Figure 6, fidelity | `results/assets/fig4_fidelity` | `src.figures.make_figures` |
| Figure A1, latency ECDF | `results/assets/figS2_latency_ecdf` | `src.figures.make_figures` |
| Figure A2, handler modes | `results/assets/figS1_handler_modes` | `src.figures.make_figures` |
| Figure C1, hybrid | `results/assets/fig6_hybrid` | `src.figures.make_figures` |
| Figure D1, thread scaling | `results/assets/fig7_thread_scaling` | `src.figures.make_figures` |

The tuned, comparator and held-out analyses are checked against the raw logs by `python -m src.audit.reconcile_extra`, and the citation list of the manuscript by `python -m src.audit.citation_audit <manuscript.docx> --crossref --contact <email>`.

## 7. Known limitations of the measurements

- One laptop, one operating system, batch size one, a single server worker and a load generator on the same machine.
- The GPU backends showed slow episodes in several blocks, and the cause was not investigated. All-run results are primary and the exclusion analyses are post hoc sensitivity checks.
- ONNX Runtime on the GPU was used without I/O binding, CUDA graphs, TensorRT or batching.
- Fidelity is measured on hidden-state similarity and replaced-token flags, not on a linguistic task.
