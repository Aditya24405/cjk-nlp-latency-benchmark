import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PAIRS = [
    ("onnx_int8_cpu", "torch_cuda_fp32", "INT8 over CUDA"),
    ("onnx_int8_cpu", "onnx_fp32_cpu", "INT8 over ONNX FP32"),
    ("onnx_fp32_cpu", "torch_cuda_fp32", "ONNX FP32 over CUDA"),
]


def geo_boot(log_ratio: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float, float]:
    idx = rng.integers(0, len(log_ratio), size=(n_boot, len(log_ratio)))
    means = log_ratio[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.exp(log_ratio.mean())), float(np.exp(lo)), float(np.exp(hi))


def run_level(df: pd.DataFrame, fast: str, slow: str, label: str, lang: str) -> tuple[float, float, float, float, float]:
    ratios = []
    for run, g in df[df["language"] == lang].groupby("run_id"):
        a = g[(g["family"] == fast) & (g["config"] == label)].set_index("sentence_id")["total_ms"]
        b = g[(g["family"] == slow) & (g["config"] == label)].set_index("sentence_id")["total_ms"]
        common = a.index.intersection(b.index)
        ratios.append(float(np.exp(np.mean(np.log(b.loc[common].to_numpy() / a.loc[common].to_numpy())))))
    arr = np.array(ratios)
    half = float(stats.t.ppf(0.975, len(arr) - 1) * stats.sem(arr)) if len(arr) > 1 else float("nan")
    return float(arr.mean()), float(arr.mean() - half), float(arr.mean() + half), float(arr.min()), float(arr.max())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    results = Path(args.results_dir)
    df = pd.read_csv(results / "raw" / "local_tuned" / "local_tuned.csv")
    tuning = pd.read_csv(results / "tables" / "local_tuned" / "tuning_selection.csv")
    rng = np.random.default_rng(args.seed)
    medians = df.groupby(["language", "family", "config", "sentence_id"], as_index=False)["total_ms"].median()
    rows = []
    for lang in sorted(df["language"].unique()):
        for label in ("fixed", "tuned"):
            for fast, slow, name in PAIRS:
                a = medians[(medians["language"] == lang) & (medians["family"] == fast) & (medians["config"] == label)].set_index("sentence_id")["total_ms"]
                b = medians[(medians["language"] == lang) & (medians["family"] == slow) & (medians["config"] == label)].set_index("sentence_id")["total_ms"]
                common = a.index.intersection(b.index)
                log_ratio = np.log(b.loc[common].to_numpy() / a.loc[common].to_numpy())
                gm, lo, hi = geo_boot(log_ratio, rng, args.bootstrap)
                rm, rlo, rhi, rmin, rmax = run_level(df, fast, slow, label, lang)
                rows.append({"language": lang, "config": label, "comparison": name, "n_sentences": int(len(common)), "gm_ratio": gm, "gm_lo": lo, "gm_hi": hi, "run_mean": rm, "run_lo": rlo, "run_hi": rhi, "run_min": rmin, "run_max": rmax})
    comparisons = pd.DataFrame(rows)
    comparisons.to_csv(results / "tables" / "stats" / "tuned_comparison.csv", index=False)
    desc = df.groupby(["language", "family", "config", "threads"])["total_ms"].agg(["median", "mean", lambda s: s.quantile(0.95)]).reset_index()
    desc.columns = ["language", "family", "config", "threads", "median_ms", "mean_ms", "p95_ms"]
    desc.to_csv(results / "tables" / "stats" / "tuned_descriptives.csv", index=False)
    chosen = tuning.sort_values(["language", "family", "median_total_ms", "threads"]).groupby(["language", "family"], as_index=False).first()
    chosen.to_csv(results / "tables" / "stats" / "tuned_selected_threads.csv", index=False)
    print(comparisons.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
