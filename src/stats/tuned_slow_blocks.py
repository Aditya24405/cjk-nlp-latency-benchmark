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
CUDA = "torch_cuda_fp32"


def geo_boot(log_ratio: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float, float]:
    idx = rng.integers(0, len(log_ratio), size=(n_boot, len(log_ratio)))
    means = log_ratio[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.exp(log_ratio.mean())), float(np.exp(lo)), float(np.exp(hi))


def paired_ratio(sub: pd.DataFrame, fast: str, slow: str, runs: list[int], rng: np.random.Generator, n_boot: int, run_ratios: list) -> dict:
    sub = sub[sub["run_id"].isin(runs)]
    med = sub.groupby(["family", "sentence_id"])["total_ms"].median().unstack("family")
    log_ratio = np.log(med[slow].to_numpy() / med[fast].to_numpy())
    gm, lo, hi = geo_boot(log_ratio, rng, n_boot)
    per_run = []
    for run in runs:
        g = sub[sub["run_id"] == run].pivot_table(index="sentence_id", columns="family", values="total_ms")
        per_run.append(float(np.exp(np.mean(np.log(g[slow].to_numpy() / g[fast].to_numpy())))))
    arr = np.array(per_run)
    run_ratios.extend({"run_id": r, "ratio": v} for r, v in zip(runs, per_run))
    half = float(stats.t.ppf(0.975, len(arr) - 1) * stats.sem(arr)) if len(arr) > 1 else float("nan")
    return {
        "n_runs": len(runs),
        "n_sentences": int(len(med)),
        "gm_ratio": gm,
        "gm_lo": lo,
        "gm_hi": hi,
        "run_mean": float(arr.mean()),
        "run_lo": float(arr.mean() - half),
        "run_hi": float(arr.mean() + half),
        "run_min": float(arr.min()),
        "run_max": float(arr.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--slow-threshold-ms", type=float, default=8.0)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    results = Path(args.results_dir)
    df = pd.read_csv(results / "raw" / "local_tuned" / "local_tuned.csv")
    rng = np.random.default_rng(args.seed)
    blocks = df.groupby(["language", "config", "family", "run_id"], as_index=False).agg(
        median_ms=("total_ms", "median"),
        fwd_median_ms=("fwd_ms", "median"),
        share_above_threshold=("total_ms", lambda s: float((s > args.slow_threshold_ms).mean())),
    )
    blocks["slow"] = (blocks["family"] == CUDA) & (blocks["median_ms"] > args.slow_threshold_ms)
    cuda = blocks[blocks["family"] == CUDA]
    summary = {
        "cuda_blocks": int(len(cuda)),
        "slow_blocks": int(cuda["slow"].sum()),
        "slow_block_median_ms_min": float(cuda.loc[cuda["slow"], "median_ms"].min()),
        "slow_block_median_ms_max": float(cuda.loc[cuda["slow"], "median_ms"].max()),
        "normal_block_median_ms_min": float(cuda.loc[~cuda["slow"], "median_ms"].min()),
        "normal_block_median_ms_max": float(cuda.loc[~cuda["slow"], "median_ms"].max()),
        "slow_fwd_median_ms_min": float(cuda.loc[cuda["slow"], "fwd_median_ms"].min()),
        "slow_fwd_median_ms_max": float(cuda.loc[cuda["slow"], "fwd_median_ms"].max()),
        "normal_fwd_median_ms_min": float(cuda.loc[~cuda["slow"], "fwd_median_ms"].min()),
        "normal_fwd_median_ms_max": float(cuda.loc[~cuda["slow"], "fwd_median_ms"].max()),
    }
    rows = []
    run_rows = []
    for lang in sorted(df["language"].unique()):
        for label in ("fixed", "tuned"):
            sub = df[(df["language"] == lang) & (df["config"] == label)]
            all_runs = sorted(sub["run_id"].unique().tolist())
            slow_runs = cuda[(cuda["language"] == lang) & (cuda["config"] == label) & cuda["slow"]]["run_id"].tolist()
            kept = [r for r in all_runs if r not in slow_runs]
            for fast, slow, name in PAIRS:
                for scope, runs in (("all_runs", all_runs), ("slow_runs_excluded", kept)):
                    if not runs:
                        continue
                    collected: list = []
                    out = paired_ratio(sub, fast, slow, runs, rng, args.bootstrap, collected)
                    if scope == "all_runs":
                        for item in collected:
                            run_rows.append({"language": lang, "config": label, "comparison": name, "run_id": item["run_id"], "ratio": item["ratio"], "slow_cuda_block": item["run_id"] in slow_runs})
                    out.update({"language": lang, "config": label, "comparison": name, "scope": scope, "excluded_runs": ";".join(str(r) for r in slow_runs)})
                    rows.append(out)
    table = pd.DataFrame(rows)[["language", "config", "comparison", "scope", "excluded_runs", "n_runs", "n_sentences", "gm_ratio", "gm_lo", "gm_hi", "run_mean", "run_lo", "run_hi", "run_min", "run_max"]]
    out_dir = results / "tables" / "stats"
    pd.DataFrame(run_rows).to_csv(out_dir / "tuned_run_ratios.csv", index=False)
    blocks.to_csv(out_dir / "tuned_block_medians.csv", index=False)
    table.to_csv(out_dir / "tuned_slow_block_sensitivity.csv", index=False)
    pd.Series(summary).to_json(out_dir / "tuned_slow_block_summary.json", indent=2)
    print(pd.Series(summary).round(3).to_string())
    print(table[table["comparison"] == "INT8 over CUDA"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
