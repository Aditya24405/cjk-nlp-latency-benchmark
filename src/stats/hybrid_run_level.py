import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint


def load_requests(results_dir: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(results_dir / "raw" / "hybrid" / "run*_hybrid_requests.csv")))
    if not files:
        raise SystemExit(f"no hybrid request files under {results_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df[df["status"] == "ok"].copy()


def t_interval(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, float("nan"), float("nan")
    half = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - half, mean + half


def cost_model_run_level(df: pd.DataFrame) -> pd.DataFrame:
    forced = df[(df["cell"] != "natural") & (df["concurrency"] == df["concurrency"].min())].copy()
    forced["e"] = forced["escalated"].astype(int)
    natural = df[(df["cell"] == "natural") & (df["concurrency"] == df["concurrency"].min())]
    rows = []
    for lang, g in forced.groupby("language"):
        per_run = []
        for run, h in g.groupby("run_id"):
            slope, intercept = np.polyfit(h["e"], h["latency_ms"], 1)
            nat = natural[(natural["language"] == lang) & (natural["run_id"] == run)]
            rate = float(nat["escalated"].astype(int).mean())
            observed = float(nat["latency_ms"].mean())
            predicted = intercept + slope * rate
            per_run.append((intercept, slope, rate, predicted, observed))
        arr = np.array(per_run)
        b_mean, b_lo, b_hi = t_interval(arr[:, 1])
        a_mean, a_lo, a_hi = t_interval(arr[:, 0])
        err = (arr[:, 3] - arr[:, 4]) / arr[:, 4]
        nat_l = natural[natural["language"] == lang]
        unique_rate = nat_l.groupby("sentence_id")["escalated"].mean().round().astype(int)
        k = int(unique_rate.sum())
        n = int(len(unique_rate))
        lo, hi = proportion_confint(k, n, method="wilson")
        mixed = g[(g["e"] == 0) & (g["nominal_p"] > 0)]["latency_ms"].mean()
        pure = g[g["nominal_p"] == 0]["latency_ms"].mean()
        rows.append(
            {
                "language": lang,
                "n_runs": int(len(arr)),
                "n_requests": int(len(g)),
                "intercept_mean": a_mean,
                "intercept_lo": a_lo,
                "intercept_hi": a_hi,
                "cost_mean": b_mean,
                "cost_lo": b_lo,
                "cost_hi": b_hi,
                "natural_unique_sentences": n,
                "natural_escalated_sentences": k,
                "natural_rate": k / n,
                "natural_rate_lo": float(lo),
                "natural_rate_hi": float(hi),
                "predicted_run_mean": float(arr[:, 3].mean()),
                "observed_run_mean": float(arr[:, 4].mean()),
                "error_run_mean": float(err.mean()),
                "error_run_min": float(err.min()),
                "error_run_max": float(err.max()),
                "nonescalated_mean_in_mixed_cells": float(mixed),
                "nonescalated_mean_at_zero_escalation": float(pure),
                "natural_nonescalated_mean": float(natural[(natural["language"] == lang) & (natural["escalated"] == False)]["latency_ms"].mean()),
                "natural_escalated_mean": float(natural[(natural["language"] == lang) & (natural["escalated"] == True)]["latency_ms"].mean()),
                "natural_escalated_tokens": float(natural[(natural["language"] == lang) & (natural["escalated"] == True)]["n_tier1_tokens"].mean()),
                "forced_escalated_tokens": float(g[g["e"] == 1]["n_tier1_tokens"].mean()),
            }
        )
    return pd.DataFrame(rows)


def tail_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    forced = df[df["cell"] != "natural"]
    pooled_rows = []
    for (lang, users, p), g in forced.groupby(["language", "concurrency", "nominal_p"]):
        x = g["latency_ms"].to_numpy()
        pooled_rows.append(
            {
                "language": lang,
                "concurrency": int(users),
                "nominal_p": float(p),
                "n": int(len(x)),
                "mean_ms": float(x.mean()),
                "p95_ms": float(np.percentile(x, 95)),
                "p99_ms": float(np.percentile(x, 99)),
                "max_ms": float(x.max()),
                "share_over_50ms": float((x > 50).mean()),
            }
        )
    cell = forced[(forced["concurrency"] == 10) & (forced["nominal_p"] == 0)]
    run_rows = []
    for (lang, run), g in cell.groupby(["language", "run_id"]):
        x = g["latency_ms"].to_numpy()
        run_rows.append(
            {
                "language": lang,
                "run_id": int(run),
                "n": int(len(x)),
                "mean_ms": float(x.mean()),
                "p95_ms": float(np.percentile(x, 95)),
                "p99_ms": float(np.percentile(x, 99)),
                "max_ms": float(x.max()),
                "n_over_100ms": int((x > 100).sum()),
                "share_over_50ms": float((x > 50).mean()),
            }
        )
    return pd.DataFrame(pooled_rows), pd.DataFrame(run_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    results = Path(args.results_dir)
    out = results / "tables" / "stats"
    out.mkdir(parents=True, exist_ok=True)
    df = load_requests(results)
    cost_model_run_level(df).to_csv(out / "hybrid_cost_model_run_level.csv", index=False)
    pooled, per_run = tail_tables(df)
    pooled.to_csv(out / "hybrid_tail_pooled.csv", index=False)
    per_run.to_csv(out / "hybrid_tail_per_run.csv", index=False)
    print(f"wrote 3 tables to {out}")


if __name__ == "__main__":
    main()
