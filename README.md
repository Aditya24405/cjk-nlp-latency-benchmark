# CJK NLP Latency Benchmark

Batch-one CPU inference and HTTP serving of quantized Japanese, Chinese and Korean ELECTRA encoders, benchmarked against eager PyTorch and ONNX Runtime GPU baselines, with a per-language fidelity audit.

Companion code, configuration and result tables for the manuscript **"Batch-One CPU Inference and HTTP Serving of Quantized CJK ELECTRA Encoders: Latency Against Tested GPU Baselines, Serving Cost and Language-Dependent Fidelity"** by Aditya Vashistha and Faizan Ahmed Khan (Department of Computer Science and Engineering (Data Science), IES IPS Academy, Indore, India).

## What this repository contains

- A controlled benchmark of dynamic INT8 ONNX Runtime CPU inference for three ELECTRA-Small discriminators (Japanese, Chinese, Korean) against eager FP32 and FP16 PyTorch on CUDA, ONNX Runtime FP32 on CPU and GPU, and dictionary parsers (MeCab, Jieba, Kiwi).
- A thread-tuned rerun and an additional GPU comparator run, with sentence-bootstrap confidence intervals and slow-block sensitivity analyses.
- A single-worker FastAPI/uvicorn serving benchmark with closed-loop concurrency and a two-tier hybrid endpoint, including a held-out natural-policy rerun.
- A representation-fidelity audit of FP32 versus INT8 per language, a quantization-variant ablation and a Japanese terminal-punctuation diagnostic.
- Statistics, figure and audit scripts that regenerate every table and figure of the manuscript from the raw measurement logs.

## Headline results

All values are medians or ratios from one laptop (Intel Core i7-13650HX, 24 GB RAM, NVIDIA RTX 4060 Laptop GPU 8 GB, Windows 11), batch size one, 2,000 sentences per language and five runs.

| Result | Japanese | Chinese | Korean |
|---|---|---|---|
| INT8 CPU median end-to-end latency (ms) | 1.39 | 1.69 | 1.24 |
| INT8 speedup over eager FP32 CUDA (14 threads) | 4.35 | 3.36 | 4.62 |
| INT8 speedup over thread-tuned ONNX FP32 CPU | 1.54 | 1.49 | 1.59 |
| INT8 speedup over ONNX Runtime FP32 CUDA | 1.87 | 1.61 | 1.59 |
| Token-mean cosine, FP32 versus INT8 | 0.9993 | 0.9342 | 0.9908 |

The speedups depend on the comparator and are limited to batch size one, this laptop and the tested configurations. ONNX Runtime on the GPU was used without I/O binding, CUDA graphs, TensorRT or batching. The study measures latency, serving cost and representational fidelity, not linguistic accuracy. See the manuscript and `docs/REPRODUCE.md` for the details and caveats.

## Repository layout

| Path | Content |
|---|---|
| `config/` | Benchmark and phase configuration (seed, sample sizes, thread counts, serving settings) |
| `src/data/` | Corpus builders and the corpus audit |
| `src/models/` | Hugging Face loaders and the ONNX export with INT8 quantization |
| `src/benchmarks/` | Local, tuned, GPU comparator, ablation, HTTP and hybrid benchmarks and the orchestrator `run_all` |
| `src/fidelity/` | Fidelity audit and the flag diagnostic |
| `src/stats/` | Statistics for every experiment and the reconciliation checks |
| `src/figures/` | Figure scripts |
| `src/audit/` | Citation audit and extended reconciliation |
| `results/` | Raw measurement logs, result tables, environment manifest |
| `docs/` | Reproduction guide and data notice |
| `scripts/` | Environment setup helpers |

## Quick start (Windows 11, PowerShell)

```powershell
git clone https://github.com/Aditya24405/cjk-nlp-latency-benchmark.git
cd cjk-nlp-latency-benchmark
.\scripts\setup_env.ps1
.\.venv\Scripts\Activate.ps1
python -m src.benchmarks.run_all --smoke-test
```

The smoke test runs every phase on a few sentences and checks the setup. It needs the corpora, which are not distributed and must be rebuilt first (see docs/REPRODUCE.md, section 2, and docs/DATA_NOTICE.md). The full benchmark, the statistics and the figures are described step by step in [docs/REPRODUCE.md](docs/REPRODUCE.md), which also maps each table and figure of the manuscript to the script and result file that produce it.

## Data notice

The Japanese sentences come from two public AnkiWeb decks that state no author and no licence, and the Chinese and Korean sentences and the Japanese top-up come from OPUS-100. The raw sentence files are not redistributed. The corpus builders, the cleaning and sampling scripts, the counts at every filtering step and all aggregate result tables are included. See [docs/DATA_NOTICE.md](docs/DATA_NOTICE.md).

## Versions

The `main` branch holds the current version, which is aligned with the manuscript. The earlier version of the project is kept in the `legacy` branch and under the tag `legacy-v1`. A tagged release of the current version is published on the Releases page.

## Citation

If you use this repository, please cite it through the metadata in [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

The code is released under the MIT License, see [LICENSE](LICENSE). The licence does not apply to third-party corpora or models, which keep their own terms.
