# Changelog

## 1.0.0

First tagged release of the rebuilt repository, aligned with the manuscript.

- Main benchmark: INT8 and FP32 ONNX Runtime on CPU, eager PyTorch on CPU and CUDA, dictionary parsers, five runs, 2,000 sentences per language.
- Thread-tuned rerun with a 300-sentence tuning split and a 1,700-sentence evaluation split, and slow-block sensitivity analysis.
- Additional GPU comparator run with ONNX Runtime CUDA FP32 and eager FP16.
- HTTP serving benchmark in two handler modes, hybrid endpoint, and held-out natural-policy rerun.
- Fidelity audit, quantization-variant ablation and Japanese punctuation diagnostic.
- Reconciliation scripts that recompute the reported numbers from the raw logs, and a citation audit.

## Earlier version

The previous version of the project is preserved in the `legacy` branch and the `legacy-v1` tag.
