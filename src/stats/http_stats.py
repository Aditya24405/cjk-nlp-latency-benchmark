from typing import Any

import numpy as np
import pandas as pd

from src.stats.common import (
    KeyNumbers,
    Paths,
    bootstrap_stat,
    fmt_p,
    read_many,
    save_table,
    t_interval,
    wilcoxon_paired,
)


def load_http(paths: Paths) -> pd.DataFrame:
    df = read_many(paths.raw / "http", "run*_requests.csv", dtype={"sentence_id": str})
    df["end_ms"] = df["t_send_ms"] + df["latency_ms"]
    return df


def sequential_overhead(df: pd.DataFrame, keys: KeyNumbers) -> pd.DataFrame:
    seq = df[(df["phase"] == "sequential") & (df["status"] == "ok")].copy()
    seq["overhead_ms"] = seq["latency_ms"] - seq["server_ms"]
    rows = []
    for (mode, tier, lang), g in seq.groupby(["handler_mode", "tier", "language"], sort=False):
        per_run = g.groupby("run_id").agg(latency=("latency_ms", "median"), server=("server_ms", "median"), overhead=("overhead_ms", "median"))
        lat = t_interval(per_run["latency"])
        srv = t_interval(per_run["server"])
        ovh = t_interval(per_run["overhead"])
        share = (per_run["overhead"] / per_run["latency"]).to_numpy()
        row = {
            "handler_mode": mode,
            "tier": tier,
            "language": lang,
            "n_requests": int(len(g)),
            "n_runs": lat["n"],
            "latency_median_ms": lat["mean"],
            "latency_lo": lat["lo"],
            "latency_hi": lat["hi"],
            "server_median_ms": srv["mean"],
            "server_lo": srv["lo"],
            "server_hi": srv["hi"],
            "overhead_median_ms": ovh["mean"],
            "overhead_lo": ovh["lo"],
            "overhead_hi": ovh["hi"],
            "overhead_share": float(np.mean(share)),
            "latency_p95_ms": float(np.percentile(g["latency_ms"], 95)),
            "latency_p99_ms": float(np.percentile(g["latency_ms"], 99)),
        }
        rows.append(row)
        base = f"http.{mode}.{tier}.{lang}.sequential"
        keys.set(f"{base}.latency_median_ms", row["latency_median_ms"])
        keys.set(f"{base}.server_median_ms", row["server_median_ms"])
        keys.set(f"{base}.overhead_median_ms", row["overhead_median_ms"])
        keys.set(f"{base}.overhead_share", row["overhead_share"])
    return pd.DataFrame(rows)


def tier_increment(df: pd.DataFrame, keys: KeyNumbers) -> pd.DataFrame:
    seq = df[(df["phase"] == "sequential") & (df["status"] == "ok")]
    per_run = seq.groupby(["handler_mode", "language", "tier", "run_id"])["latency_ms"].median().unstack("tier")
    rows = []
    for (mode, lang), g in per_run.groupby(level=[0, 1]):
        diff = (g["tier2"] - g["tier1"]).to_numpy()
        ci = t_interval(diff)
        rows.append({"handler_mode": mode, "language": lang, "tier2_minus_tier1_ms": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "n_runs": ci["n"]})
        keys.set(f"http.{mode}.{lang}.tier2_minus_tier1_ms", ci["mean"])
    return pd.DataFrame(rows)


def concurrency_levels(df: pd.DataFrame, keys: KeyNumbers) -> tuple[pd.DataFrame, pd.DataFrame]:
    conc = df[(df["phase"] == "concurrency") & (df["status"] == "ok")]
    per_run_rows = []
    for (mode, tier, lang, level, run_id), g in conc.groupby(["handler_mode", "tier", "language", "level", "run_id"], sort=False):
        wall_ms = float(g["end_ms"].max() - g["t_send_ms"].min())
        per_run_rows.append(
            {
                "handler_mode": mode,
                "tier": tier,
                "language": lang,
                "level": int(level),
                "run_id": int(run_id),
                "n_ok": int(len(g)),
                "wall_s_est": wall_ms / 1000.0,
                "throughput_rps": len(g) / (wall_ms / 1000.0),
                "lat_mean": float(g["latency_ms"].mean()),
                "lat_median": float(g["latency_ms"].median()),
                "lat_p95": float(np.percentile(g["latency_ms"], 95)),
                "lat_p99": float(np.percentile(g["latency_ms"], 99)),
                "server_share": float((g["server_ms"] / g["latency_ms"]).median()),
            }
        )
    per_run = pd.DataFrame(per_run_rows)
    per_run["littles_ratio"] = per_run["throughput_rps"] * per_run["lat_mean"] / 1000.0 / per_run["level"]
    rows = []
    for (mode, tier, lang, level), g in per_run.groupby(["handler_mode", "tier", "language", "level"], sort=False):
        pooled = conc[(conc["handler_mode"] == mode) & (conc["tier"] == tier) & (conc["language"] == lang) & (conc["level"] == level)]["latency_ms"].to_numpy()
        thr = t_interval(g["throughput_rps"])
        row = {
            "handler_mode": mode,
            "tier": tier,
            "language": lang,
            "level": int(level),
            "n_requests": int(pooled.size),
            "n_runs": thr["n"],
            "throughput_rps": thr["mean"],
            "throughput_lo": thr["lo"],
            "throughput_hi": thr["hi"],
            "throughput_run_min": thr["min"],
            "throughput_run_max": thr["max"],
            "latency_mean_ms": float(pooled.mean()),
            "latency_median_ms": float(np.median(pooled)),
            "latency_p95_ms": float(np.percentile(pooled, 95)),
            "latency_p99_ms": float(np.percentile(pooled, 99)),
            "latency_max_ms": float(pooled.max()),
            "p99_over_median": float(np.percentile(pooled, 99) / np.median(pooled)),
            "p95_run_mean_ms": float(g["lat_p95"].mean()),
            "p95_run_sd_ms": float(g["lat_p95"].std(ddof=1)) if len(g) > 1 else float("nan"),
            "server_share_median": float(g["server_share"].mean()),
            "littles_ratio": float(g["littles_ratio"].mean()),
        }
        rows.append(row)
    out = pd.DataFrame(rows)
    base_thr = out[out["level"] == out["level"].min()].set_index(["handler_mode", "tier", "language"])["throughput_rps"]
    out["throughput_vs_level1"] = [r.throughput_rps / base_thr[(r.handler_mode, r.tier, r.language)] for r in out.itertuples()]
    out["efficiency"] = out["throughput_vs_level1"] / (out["level"] / out["level"].min())
    peaks = out.loc[out.groupby(["handler_mode", "tier", "language"])["throughput_rps"].idxmax()]
    for r in peaks.itertuples():
        keys.set(f"http.{r.handler_mode}.{r.tier}.{r.language}.peak_level", r.level)
        keys.set(f"http.{r.handler_mode}.{r.tier}.{r.language}.peak_throughput_rps", r.throughput_rps)
    for r in out.itertuples():
        base = f"http.{r.handler_mode}.{r.tier}.{r.language}.L{r.level}"
        keys.set(f"{base}.throughput_rps", r.throughput_rps)
        keys.set(f"{base}.latency_median_ms", r.latency_median_ms)
        keys.set(f"{base}.latency_p95_ms", r.latency_p95_ms)
        keys.set(f"{base}.latency_p99_ms", r.latency_p99_ms)
    return out, per_run


def async_vs_sync(per_run: pd.DataFrame, n_boot: int, seed: int, keys: KeyNumbers) -> pd.DataFrame:
    wide = per_run.pivot_table(index=["tier", "language", "level", "run_id"], columns="handler_mode", values=["throughput_rps", "lat_p95", "lat_median"])
    if ("throughput_rps", "async_blocking") not in wide.columns or ("throughput_rps", "sync_threadpool") not in wide.columns:
        return pd.DataFrame()
    rows = []
    metrics = [("throughput_rps", "throughput"), ("lat_median", "latency_median"), ("lat_p95", "latency_p95")]
    for metric, label in metrics:
        a = wide[(metric, "async_blocking")].to_numpy()
        s = wide[(metric, "sync_threadpool")].to_numpy()
        log_ratio = np.log(a / s)
        lo, hi = bootstrap_stat(log_ratio, np.mean, n_boot, seed)
        wil = wilcoxon_paired(a - s)
        rows.append(
            {
                "scope": "all_cells",
                "metric": label,
                "n_cells": int(len(a)),
                "gm_async_over_sync": float(np.exp(log_ratio.mean())),
                "lo": float(np.exp(lo)),
                "hi": float(np.exp(hi)),
                "share_async_higher": float(np.mean(a > s)),
                "wilcoxon_p": wil["p"],
                "wilcoxon_p_text": fmt_p(wil["p"]),
            }
        )
        keys.set(f"http.async_over_sync.{label}.gm_ratio", float(np.exp(log_ratio.mean())))
        keys.set(f"http.async_over_sync.{label}.gm_lo", float(np.exp(lo)))
        keys.set(f"http.async_over_sync.{label}.gm_hi", float(np.exp(hi)))
        for (tier, level), idx in wide.groupby(level=["tier", "level"]).groups.items():
            sub = wide.loc[idx]
            ratio = np.log(sub[(metric, "async_blocking")] / sub[(metric, "sync_threadpool")])
            rows.append(
                {
                    "scope": f"{tier}_L{level}",
                    "metric": label,
                    "n_cells": int(len(sub)),
                    "gm_async_over_sync": float(np.exp(ratio.mean())),
                    "lo": float("nan"),
                    "hi": float("nan"),
                    "share_async_higher": float((sub[(metric, "async_blocking")] > sub[(metric, "sync_threadpool")]).mean()),
                    "wilcoxon_p": float("nan"),
                    "wilcoxon_p_text": "",
                }
            )
    return pd.DataFrame(rows)


def status_counts(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["handler_mode", "phase", "status"]).size().reset_index(name="n")


def run(paths: Paths, n_boot: int, seed: int, keys: KeyNumbers) -> dict[str, Any]:
    df = load_http(paths)
    save_table(sequential_overhead(df, keys), paths.out, "http_sequential.csv")
    save_table(tier_increment(df, keys), paths.out, "http_tier_increment.csv")
    levels, per_run = concurrency_levels(df, keys)
    save_table(levels, paths.out, "http_concurrency.csv")
    save_table(per_run, paths.out, "http_concurrency_per_run.csv")
    save_table(async_vs_sync(per_run, n_boot, seed, keys), paths.out, "http_async_vs_sync.csv")
    save_table(status_counts(df), paths.out, "http_status_counts.csv")
    return {"rows": int(len(df)), "runs": int(df["run_id"].nunique())}
