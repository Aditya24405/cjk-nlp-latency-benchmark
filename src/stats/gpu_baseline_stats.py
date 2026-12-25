import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.stats.tuned_slow_blocks import paired_ratio

PAIRS = [
    ("onnx_int8_cpu", "torch_cuda_fp32", "INT8 over eager CUDA FP32"),
    ("onnx_int8_cpu", "torch_cuda_fp16", "INT8 over eager CUDA FP16"),
    ("onnx_int8_cpu", "ort_cuda_fp32", "INT8 over ORT CUDA FP32"),
    ("onnx_int8_cpu", "onnx_fp32_cpu", "INT8 over ONNX FP32 CPU"),
    ("onnx_fp32_cpu", "ort_cuda_fp32", "ONNX FP32 CPU over ORT CUDA FP32"),
    ("ort_cuda_fp32", "torch_cuda_fp32", "ORT CUDA FP32 over eager CUDA FP32"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--slow-threshold-ms", type=float, default=8.0)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    results = Path(args.results_dir)
    df = pd.read_csv(results / "raw" / "local_gpu" / "local_gpu.csv")
    rng = np.random.default_rng(args.seed)
    blocks = df.groupby(["language", "family", "run_id"], as_index=False).agg(median_ms=("total_ms", "median"), fwd_median_ms=("fwd_ms", "median"), p95_ms=("total_ms", lambda s: float(np.percentile(s, 95))))
    desc = df.groupby(["language", "family"], as_index=False).agg(median_ms=("total_ms", "median"), mean_ms=("total_ms", "mean"), p95_ms=("total_ms", lambda s: float(np.percentile(s, 95))), p99_ms=("total_ms", lambda s: float(np.percentile(s, 99))))
    rows = []
    for lang in sorted(df["language"].unique()):
        sub = df[df["language"] == lang]
        runs = sorted(sub["run_id"].unique().tolist())
        for fast, slow, name in PAIRS:
            out = paired_ratio(sub.assign(config="all"), fast, slow, runs, rng, args.bootstrap, [])
            out.update({"language": lang, "comparison": name})
            rows.append(out)
    table = pd.DataFrame(rows)[["language", "comparison", "n_runs", "n_sentences", "gm_ratio", "gm_lo", "gm_hi", "run_mean", "run_lo", "run_hi", "run_min", "run_max"]]
    torch_blocks = blocks[blocks["family"].isin(["torch_cuda_fp32", "torch_cuda_fp16"])]
    slow = torch_blocks[torch_blocks["median_ms"] > args.slow_threshold_ms][["language", "run_id"]].drop_duplicates()
    slow_rows = []
    kept_rows = []
    for lang in sorted(df["language"].unique()):
        sub = df[df["language"] == lang]
        drop = set(slow[slow["language"] == lang]["run_id"].tolist())
        keep = [r for r in sorted(sub["run_id"].unique().tolist()) if r not in drop]
        kept_rows.append({"language": lang, "excluded_runs": sorted(drop), "kept_runs": keep})
        if len(keep) < 2:
            continue
        for fast, slow_name, name in PAIRS:
            out = paired_ratio(sub.assign(config="all"), fast, slow_name, keep, rng, args.bootstrap, [])
            out.update({"language": lang, "comparison": name})
            slow_rows.append(out)
    excl = pd.DataFrame(slow_rows)[["language", "comparison", "n_runs", "n_sentences", "gm_ratio", "gm_lo", "gm_hi", "run_mean", "run_lo", "run_hi", "run_min", "run_max"]]
    out_dir = results / "tables" / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks.to_csv(out_dir / "gpu_baseline_block_medians.csv", index=False)
    desc.to_csv(out_dir / "gpu_baseline_descriptives.csv", index=False)
    table.to_csv(out_dir / "gpu_baseline_comparison.csv", index=False)
    excl.to_csv(out_dir / "gpu_baseline_comparison_excl_slow.csv", index=False)
    pd.DataFrame(kept_rows).to_csv(out_dir / "gpu_baseline_excluded_runs.csv", index=False)
    print(pd.DataFrame(kept_rows).to_string(index=False))
    print(excl.round(3).to_string(index=False))
    print(desc.round(3).to_string(index=False))
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
