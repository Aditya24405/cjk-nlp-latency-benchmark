from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.stats.common import KeyNumbers, Paths, read_many, save_table, t_interval, wilson_interval


def load_hybrid(paths: Paths) -> pd.DataFrame:
    df = read_many(paths.raw / "hybrid", "run*_hybrid_requests.csv", dtype={"sentence_id": str})
    df["escalated_int"] = df["escalated"].astype(bool).astype(int)
    return df


def cost_model(df: pd.DataFrame, keys: KeyNumbers) -> pd.DataFrame:
    forced = df[(df["cell"] != "natural") & (df["status"] == "ok")]
    natural = df[(df["cell"] == "natural") & (df["status"] == "ok")]
    rows = []
    for lang, g in forced[forced["concurrency"] == forced["concurrency"].min()].groupby("language"):
        x = sm.add_constant(g["escalated_int"].astype(float))
        fit = sm.OLS(g["latency_ms"].astype(float), x).fit(cov_type="cluster", cov_kwds={"groups": g["run_id"].to_numpy()}) if g["run_id"].nunique() > 1 else sm.OLS(g["latency_ms"].astype(float), x).fit(cov_type="HC3")
        ci = fit.conf_int()
        cell_means = g.groupby(["run_id", "nominal_p"])["latency_ms"].mean().reset_index()
        slope_fit = sm.OLS(cell_means["latency_ms"], sm.add_constant(cell_means["nominal_p"].astype(float))).fit()
        tier2_cost = float(g.loc[g["escalated_int"] == 1, "tier2_ms"].astype(float).mean())
        tier1_cost = float(g["tier1_ms"].astype(float).mean())
        nat = natural[(natural["language"] == lang) & (natural["concurrency"] == natural["concurrency"].min())]
        realized = float(nat["escalated_int"].mean()) if len(nat) else float("nan")
        predicted = float(fit.params["const"] + fit.params["escalated_int"] * realized) if len(nat) else float("nan")
        observed = float(nat["latency_ms"].mean()) if len(nat) else float("nan")
        row = {
            "language": lang,
            "n_requests": int(len(g)),
            "intercept_ms": float(fit.params["const"]),
            "intercept_lo": float(ci.loc["const", 0]),
            "intercept_hi": float(ci.loc["const", 1]),
            "escalation_cost_ms": float(fit.params["escalated_int"]),
            "escalation_cost_lo": float(ci.loc["escalated_int", 0]),
            "escalation_cost_hi": float(ci.loc["escalated_int", 1]),
            "cell_slope_ms_per_unit_p": float(slope_fit.params["nominal_p"]),
            "cell_linear_r2": float(slope_fit.rsquared),
            "server_tier2_ms_mean": tier2_cost,
            "server_tier1_ms_mean": tier1_cost,
            "natural_realized_rate": realized,
            "natural_predicted_mean_ms": predicted,
            "natural_observed_mean_ms": observed,
            "natural_prediction_rel_error": (predicted - observed) / observed if observed else float("nan"),
        }
        rows.append(row)
        base = f"hybrid.{lang}"
        keys.set(f"{base}.tier1_only_latency_ms", row["intercept_ms"])
        keys.set(f"{base}.escalation_cost_ms", row["escalation_cost_ms"])
        keys.set(f"{base}.escalation_cost_lo", row["escalation_cost_lo"])
        keys.set(f"{base}.escalation_cost_hi", row["escalation_cost_hi"])
        keys.set(f"{base}.cell_linear_r2", row["cell_linear_r2"])
        keys.set(f"{base}.natural_prediction_rel_error", row["natural_prediction_rel_error"])
    return pd.DataFrame(rows)


def cell_aggregates(df: pd.DataFrame, keys: KeyNumbers) -> tuple[pd.DataFrame, pd.DataFrame]:
    ok = df[(df["cell"] != "natural") & (df["status"] == "ok")]
    per_run = (
        ok.groupby(["language", "concurrency", "nominal_p", "run_id"])
        .agg(
            n=("latency_ms", "size"),
            lat_mean=("latency_ms", "mean"),
            lat_median=("latency_ms", "median"),
            lat_p95=("latency_ms", lambda s: float(np.percentile(s, 95))),
            lat_p99=("latency_ms", lambda s: float(np.percentile(s, 99))),
            realized=("escalated_int", "mean"),
            t_first=("t_send_ms", "min"),
            t_last_end=("t_send_ms", "max"),
        )
        .reset_index()
    )
    end = ok.assign(end_ms=ok["t_send_ms"] + ok["latency_ms"]).groupby(["language", "concurrency", "nominal_p", "run_id"])["end_ms"].max().reset_index()
    per_run = per_run.merge(end, on=["language", "concurrency", "nominal_p", "run_id"])
    per_run["wall_s"] = (per_run["end_ms"] - per_run["t_first"]) / 1000.0
    per_run["throughput_rps"] = per_run["n"] / per_run["wall_s"]
    rows = []
    for (lang, conc, p), g in per_run.groupby(["language", "concurrency", "nominal_p"]):
        pooled = ok[(ok["language"] == lang) & (ok["concurrency"] == conc) & (ok["nominal_p"] == p)]["latency_ms"].to_numpy()
        thr = t_interval(g["throughput_rps"])
        rows.append(
            {
                "language": lang,
                "concurrency": int(conc),
                "nominal_p": float(p),
                "n_requests": int(pooled.size),
                "realized_escalation": float(g["realized"].mean()),
                "latency_mean_ms": float(pooled.mean()),
                "latency_median_ms": float(np.median(pooled)),
                "latency_p95_ms": float(np.percentile(pooled, 95)),
                "latency_p99_ms": float(np.percentile(pooled, 99)),
                "throughput_rps": thr["mean"],
                "throughput_lo": thr["lo"],
                "throughput_hi": thr["hi"],
            }
        )
    agg = pd.DataFrame(rows)
    effect_rows = []
    for (lang, conc), g in per_run.groupby(["language", "concurrency"]):
        for metric in ("lat_mean", "lat_p95", "throughput_rps"):
            fit = sm.OLS(g[metric].astype(float), sm.add_constant(g["nominal_p"].astype(float))).fit()
            ci = fit.conf_int()
            effect_rows.append(
                {
                    "language": lang,
                    "concurrency": int(conc),
                    "metric": metric,
                    "slope_per_unit_p": float(fit.params["nominal_p"]),
                    "lo": float(ci.loc["nominal_p", 0]),
                    "hi": float(ci.loc["nominal_p", 1]),
                    "p_value": float(fit.pvalues["nominal_p"]),
                    "r_squared": float(fit.rsquared),
                    "n_cells": int(len(g)),
                }
            )
    for r in agg.itertuples():
        keys.set(f"hybrid.{r.language}.c{r.concurrency}.p{int(round(r.nominal_p * 100))}.latency_mean_ms", r.latency_mean_ms)
        keys.set(f"hybrid.{r.language}.c{r.concurrency}.p{int(round(r.nominal_p * 100))}.latency_p95_ms", r.latency_p95_ms)
        keys.set(f"hybrid.{r.language}.c{r.concurrency}.p{int(round(r.nominal_p * 100))}.throughput_rps", r.throughput_rps)
    return agg, pd.DataFrame(effect_rows)


def natural_policy(df: pd.DataFrame, keys: KeyNumbers) -> pd.DataFrame:
    nat = df[(df["cell"] == "natural") & (df["status"] == "ok")]
    rows = []
    for lang, g in nat.groupby("language"):
        n = int(len(g))
        k = int(g["escalated_int"].sum())
        lo, hi = wilson_interval(k, n)
        per_run = g.groupby("run_id")["escalated_int"].mean()
        counts = g["reason"].value_counts().to_dict()
        row = {
            "language": lang,
            "n_requests": n,
            "n_runs": int(g["run_id"].nunique()),
            "escalated": k,
            "realized_rate": k / n,
            "wilson_lo": lo,
            "wilson_hi": hi,
            "run_rate_min": float(per_run.min()),
            "run_rate_max": float(per_run.max()),
            "none": int(counts.get("none", 0)),
            "length_only": int(counts.get("length", 0)),
            "unk_only": int(counts.get("unk", 0)),
            "length_and_unk": int(counts.get("length+unk", 0)),
            "latency_mean_ms": float(g["latency_ms"].mean()),
            "latency_p95_ms": float(np.percentile(g["latency_ms"], 95)),
        }
        rows.append(row)
        keys.set(f"hybrid.{lang}.natural.realized_rate", row["realized_rate"])
        keys.set(f"hybrid.{lang}.natural.wilson_lo", lo)
        keys.set(f"hybrid.{lang}.natural.wilson_hi", hi)
        keys.set(f"hybrid.{lang}.natural.unk_triggered_share", (row["unk_only"] + row["length_and_unk"]) / n)
        keys.set(f"hybrid.{lang}.natural.length_triggered_share", (row["length_only"] + row["length_and_unk"]) / n)
    return pd.DataFrame(rows)


def forced_exactness(df: pd.DataFrame, keys: KeyNumbers) -> pd.DataFrame:
    forced = df[(df["cell"] != "natural")]
    rows = []
    for (lang, p, conc, run_id), g in forced.groupby(["language", "nominal_p", "concurrency", "run_id"]):
        rows.append(
            {
                "language": lang,
                "nominal_p": float(p),
                "concurrency": int(conc),
                "run_id": int(run_id),
                "n": int(len(g)),
                "flagged": int(g["escalate_flag"].astype(bool).sum()),
                "realized": int(g["escalated"].astype(bool).sum()),
                "exact": bool(g["escalate_flag"].astype(bool).sum() == g["escalated"].astype(bool).sum()),
            }
        )
    out = pd.DataFrame(rows)
    keys.set("hybrid.forced_cells_total", int(len(out)))
    keys.set("hybrid.forced_cells_exact", int(out["exact"].sum()))
    return out


def run(paths: Paths, n_boot: int, seed: int, keys: KeyNumbers) -> dict[str, Any]:
    df = load_hybrid(paths)
    save_table(cost_model(df, keys), paths.out, "hybrid_cost_model.csv")
    agg, effects = cell_aggregates(df, keys)
    save_table(agg, paths.out, "hybrid_cells_aggregate.csv")
    save_table(effects, paths.out, "hybrid_escalation_effects.csv")
    save_table(natural_policy(df, keys), paths.out, "hybrid_natural_policy.csv")
    save_table(forced_exactness(df, keys), paths.out, "hybrid_forced_exactness.csv")
    return {"rows": int(len(df)), "runs": int(df["run_id"].nunique())}
