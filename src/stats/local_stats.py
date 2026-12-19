from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.stats.common import (
    KeyNumbers,
    Paths,
    bootstrap_stat,
    fmt_p,
    holm_adjust,
    paired_ratio_summary,
    read_many,
    save_table,
    spearman_with_ci,
    t_interval,
)

BACKENDS = ["tier1", "onnx_int8_cpu", "onnx_fp32_cpu", "torch_cuda_fp32", "torch_cpu_fp32"]
COMPONENTS = ["tok_ms", "h2d_ms", "fwd_ms", "d2h_ms", "post_ms"]
PAIRS = [
    ("onnx_int8_cpu", "torch_cuda_fp32"),
    ("onnx_int8_cpu", "onnx_fp32_cpu"),
    ("onnx_int8_cpu", "torch_cpu_fp32"),
    ("onnx_fp32_cpu", "torch_cuda_fp32"),
    ("torch_cuda_fp32", "torch_cpu_fp32"),
]
LENGTH_BINS = [0, 8, 12, 16, 24, 40, 1000]


def load_local(paths: Paths) -> pd.DataFrame:
    df = read_many(paths.raw / "local", "run*_local.csv", dtype={"sentence_id": str})
    df["infer_ms"] = df["h2d_ms"] + df["fwd_ms"] + df["d2h_ms"]
    return df


def descriptives(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    run_rows = []
    for (lang, backend), g in df.groupby(["language", "backend"], sort=False):
        t = g["total_ms"].to_numpy()
        run_med = g.groupby("run_id")["total_ms"].median()
        for run_id, value in run_med.items():
            run_rows.append({"language": lang, "backend": backend, "run_id": int(run_id), "total_ms_median": float(value)})
        row = {
            "language": lang,
            "backend": backend,
            "n": int(t.size),
            "n_runs": int(g["run_id"].nunique()),
            "total_mean_ms": float(t.mean()),
            "total_median_ms": float(np.median(t)),
            "total_sd_ms": float(t.std(ddof=1)),
            "total_min_ms": float(t.min()),
            "total_p95_ms": float(np.percentile(t, 95)),
            "total_p99_ms": float(np.percentile(t, 99)),
            "total_max_ms": float(t.max()),
            "run_median_mean_ms": float(run_med.mean()),
            "run_median_sd_ms": float(run_med.std(ddof=1)) if len(run_med) > 1 else float("nan"),
            "run_median_min_ms": float(run_med.min()),
            "run_median_max_ms": float(run_med.max()),
            "run_median_cv": float(run_med.std(ddof=1) / run_med.mean()) if len(run_med) > 1 else float("nan"),
        }
        mean_total = float(t.mean())
        for comp in COMPONENTS:
            row[f"{comp}_median"] = float(g[comp].median())
            row[f"{comp}_mean"] = float(g[comp].mean())
            row[f"{comp}_share_of_mean_total"] = float(g[comp].mean() / mean_total) if mean_total > 0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(run_rows)


def sentence_level(df: pd.DataFrame, value: str) -> pd.DataFrame:
    return df.pivot_table(index=["language", "sentence_id"], columns="backend", values=value, aggfunc="median")


def paired_comparisons(df: pd.DataFrame, n_boot: int, seed: int, keys: KeyNumbers) -> pd.DataFrame:
    totals = sentence_level(df, "total_ms")
    rows = []
    for lang in df["language"].unique():
        sub = totals.loc[lang]
        for i, (a, b) in enumerate(PAIRS):
            if a not in sub.columns or b not in sub.columns:
                continue
            pair = sub[[a, b]].dropna()
            summary = paired_ratio_summary(pair[a], pair[b], n_boot, seed + i)
            run_ratios = []
            for run_id, g in df[df["language"] == lang].groupby("run_id"):
                ma = g.loc[g["backend"] == a, "total_ms"].median()
                mb = g.loc[g["backend"] == b, "total_ms"].median()
                run_ratios.append(mb / ma)
            run_ci = t_interval(run_ratios)
            row = {"language": lang, "faster_candidate": a, "baseline": b, **summary}
            row.update({"run_ratio_mean": run_ci["mean"], "run_ratio_min": run_ci["min"], "run_ratio_max": run_ci["max"], "run_ratio_lo": run_ci["lo"], "run_ratio_hi": run_ci["hi"], "n_runs": run_ci["n"]})
            rows.append(row)
    out = pd.DataFrame(rows)
    out["wilcoxon_p_holm"] = holm_adjust(out["wilcoxon_p"].tolist())
    out["wilcoxon_p_text"] = [fmt_p(p) for p in out["wilcoxon_p"]]
    out["wilcoxon_p_holm_text"] = [fmt_p(p) for p in out["wilcoxon_p_holm"]]
    for r in out.itertuples():
        base = f"local.{r.language}.{r.faster_candidate}_vs_{r.baseline}"
        keys.set(f"{base}.gm_speedup", r.gm_ratio)
        keys.set(f"{base}.gm_speedup_lo", r.gm_ratio_lo)
        keys.set(f"{base}.gm_speedup_hi", r.gm_ratio_hi)
        keys.set(f"{base}.run_speedup_min", r.run_ratio_min)
        keys.set(f"{base}.run_speedup_max", r.run_ratio_max)
        keys.set(f"{base}.rank_biserial", r.rank_biserial)
    return out


def timing_boundary(df: pd.DataFrame, n_boot: int, seed: int, keys: KeyNumbers) -> pd.DataFrame:
    values = {name: sentence_level(df, name) for name in ("total_ms", "fwd_ms", "infer_ms")}
    cases = [
        ("unified_total", "total_ms", "total_ms"),
        ("inference_only", "infer_ms", "infer_ms"),
        ("asymmetric_gpu_total_vs_ort_forward_only", "total_ms", "fwd_ms"),
    ]
    rows = []
    for lang in df["language"].unique():
        for i, (label, col_base, col_cand) in enumerate(cases):
            base = values[col_base].loc[lang]["torch_cuda_fp32"]
            cand = values[col_cand].loc[lang]["onnx_int8_cpu"]
            pair = pd.concat([cand, base], axis=1, keys=["cand", "base"]).dropna()
            s = paired_ratio_summary(pair["cand"], pair["base"], n_boot, seed + i)
            rows.append({"language": lang, "boundary": label, "speedup_gm": s["gm_ratio"], "speedup_lo": s["gm_ratio_lo"], "speedup_hi": s["gm_ratio_hi"], "speedup_median": s["median_ratio"]})
            keys.set(f"local.{lang}.boundary.{label}.gm_speedup", s["gm_ratio"])
    return pd.DataFrame(rows)


def length_models(df: pd.DataFrame, keys: KeyNumbers) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sub_words = (
        df[df["backend"] == "onnx_int8_cpu"].groupby(["language", "sentence_id"])["n_subwords"].first().rename("subwords").reset_index()
    )
    totals = df.groupby(["language", "backend", "sentence_id"])["total_ms"].median().reset_index().merge(sub_words, on=["language", "sentence_id"])
    slope_rows = []
    for (lang, backend), g in totals.groupby(["language", "backend"]):
        x = sm.add_constant(g["subwords"].astype(float))
        if g["subwords"].nunique() < 3:
            continue
        fit = sm.OLS(g["total_ms"].astype(float), x).fit(cov_type="HC3")
        ci = fit.conf_int()
        slope_rows.append(
            {
                "language": lang,
                "backend": backend,
                "n": int(len(g)),
                "slope_ms_per_subword": float(fit.params["subwords"]),
                "slope_lo": float(ci.loc["subwords", 0]),
                "slope_hi": float(ci.loc["subwords", 1]),
                "intercept_ms": float(fit.params["const"]),
                "r_squared": float(fit.rsquared),
            }
        )
        keys.set(f"local.{lang}.{backend}.slope_ms_per_subword", float(fit.params["subwords"]))
    adj_rows = []
    for backend, g in totals.groupby("backend"):
        langs = sorted(g["language"].unique())
        if len(langs) < 2 or "ja" not in langs:
            continue
        dummies = pd.get_dummies(g["language"], dtype=float).drop(columns=["ja"])
        x = sm.add_constant(pd.concat([g[["subwords"]].astype(float), dummies], axis=1))
        fit = sm.OLS(g["total_ms"].astype(float), x).fit(cov_type="HC3")
        ci = fit.conf_int()
        raw_means = g.groupby("language")["total_ms"].mean()
        for lang in dummies.columns:
            adj_rows.append(
                {
                    "backend": backend,
                    "language": lang,
                    "reference": "ja",
                    "unadjusted_mean_diff_ms": float(raw_means[lang] - raw_means["ja"]),
                    "adjusted_diff_ms": float(fit.params[lang]),
                    "adjusted_lo": float(ci.loc[lang, 0]),
                    "adjusted_hi": float(ci.loc[lang, 1]),
                    "subword_slope_ms": float(fit.params["subwords"]),
                }
            )
            keys.set(f"local.{backend}.{lang}_vs_ja.adjusted_diff_ms", float(fit.params[lang]))
            keys.set(f"local.{backend}.{lang}_vs_ja.unadjusted_diff_ms", float(raw_means[lang] - raw_means["ja"]))
    totals["bin"] = pd.cut(totals["subwords"], bins=LENGTH_BINS, right=False)
    matched = (
        totals.groupby(["backend", "bin", "language"], observed=True)["total_ms"]
        .agg(n="size", median_ms="median", mean_ms="mean")
        .reset_index()
    )
    matched["bin"] = matched["bin"].astype(str)
    matched.loc[matched["n"] < 30, ["median_ms", "mean_ms"]] = np.nan
    return pd.DataFrame(slope_rows), pd.DataFrame(adj_rows), matched


def tail_and_stability(df: pd.DataFrame, keys: KeyNumbers) -> pd.DataFrame:
    rows = []
    for (lang, backend), g in df.groupby(["language", "backend"], sort=False):
        med = float(g["total_ms"].median())
        per_run_slow = []
        for run_id, r in g.groupby("run_id"):
            per_run_slow.append(float((r["total_ms"] > 1.5 * med).mean()))
        p50, p95, p99 = np.percentile(g["total_ms"], [50, 95, 99])
        row = {
            "language": lang,
            "backend": backend,
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "p99_ms": float(p99),
            "max_ms": float(g["total_ms"].max()),
            "p99_over_p50": float(p99 / p50),
            "share_over_2x_median": float((g["total_ms"] > 2 * med).mean()),
            "slow_share_run_min": float(min(per_run_slow)),
            "slow_share_run_max": float(max(per_run_slow)),
            "slow_share_mean": float(np.mean(per_run_slow)),
        }
        rows.append(row)
        keys.set(f"local.{lang}.{backend}.p99_over_p50", row["p99_over_p50"])
        keys.set(f"local.{lang}.{backend}.slow_share_run_max", row["slow_share_run_max"])
    return pd.DataFrame(rows)


def order_effect(df: pd.DataFrame) -> pd.DataFrame:
    blocks = df.groupby(["language", "backend", "run_id", "backend_position"])["total_ms"].median().reset_index()
    overall = blocks.groupby(["language", "backend"])["total_ms"].transform("median")
    blocks["normalized"] = blocks["total_ms"] / overall
    rows = []
    for backend, g in blocks.groupby("backend"):
        s = spearman_with_ci(g["backend_position"], g["normalized"])
        rows.append({"backend": backend, "n_blocks": s["n"], "spearman_rho": s["rho"], "rho_lo": s["lo"], "rho_hi": s["hi"], "p": s["p"]})
    return pd.DataFrame(rows)


def run(paths: Paths, n_boot: int, seed: int, keys: KeyNumbers) -> dict[str, Any]:
    df = load_local(paths)
    desc, run_medians = descriptives(df)
    save_table(desc, paths.out, "local_descriptives.csv")
    save_table(run_medians, paths.out, "local_run_medians.csv")
    for r in desc.itertuples():
        base = f"local.{r.language}.{r.backend}"
        keys.set(f"{base}.total_median_ms", r.total_median_ms)
        keys.set(f"{base}.total_mean_ms", r.total_mean_ms)
        keys.set(f"{base}.total_p95_ms", r.total_p95_ms)
        keys.set(f"{base}.total_p99_ms", r.total_p99_ms)
        keys.set(f"{base}.run_median_min_ms", r.run_median_min_ms)
        keys.set(f"{base}.run_median_max_ms", r.run_median_max_ms)
        keys.set(f"{base}.run_median_cv", r.run_median_cv)
    pairs = paired_comparisons(df, n_boot, seed, keys)
    save_table(pairs, paths.out, "local_paired_comparisons.csv")
    boundary = timing_boundary(df, n_boot, seed + 100, keys)
    save_table(boundary, paths.out, "local_timing_boundary_sensitivity.csv")
    slopes, adjusted, matched = length_models(df, keys)
    save_table(slopes, paths.out, "local_length_slopes.csv")
    save_table(adjusted, paths.out, "local_language_adjusted.csv")
    save_table(matched, paths.out, "local_length_matched.csv")
    tail = tail_and_stability(df, keys)
    save_table(tail, paths.out, "local_tail_stability.csv")
    order = order_effect(df)
    save_table(order, paths.out, "local_order_effect.csv")
    return {"rows": int(len(df)), "runs": int(df["run_id"].nunique())}
