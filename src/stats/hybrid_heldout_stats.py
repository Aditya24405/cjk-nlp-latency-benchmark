import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def load(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files match {pattern}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df[df["status"] == "ok"].copy()


def per_run(df: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for (lang, run), g in df.groupby(["language", "run_id"]):
        lat = g["latency_ms"].to_numpy(dtype=float)
        rows.append(
            {
                "set": label,
                "language": lang,
                "run_id": int(run),
                "n": int(len(g)),
                "realized_escalation": float(g["escalated"].astype(int).mean()),
                "length_share": float(g["reason"].isin(["length", "length+unk"]).mean()),
                "unk_share": float(g["reason"].isin(["unk", "length+unk"]).mean()),
                "latency_mean_ms": float(lat.mean()),
                "latency_median_ms": float(np.median(lat)),
                "latency_p95_ms": float(np.percentile(lat, 95)),
                "latency_p99_ms": float(np.percentile(lat, 99)),
                "latency_max_ms": float(lat.max()),
                "n_over_50ms": int((lat > 50).sum()),
                "n_over_100ms": int((lat > 100).sum()),
            }
        )
    return pd.DataFrame(rows)


def interval(values: np.ndarray) -> tuple[float, float, float]:
    m = float(np.mean(values))
    if len(values) < 2:
        return m, float("nan"), float("nan")
    h = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return m, m - h, m + h


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    cols = ["realized_escalation", "latency_mean_ms", "latency_median_ms", "latency_p95_ms", "latency_p99_ms", "n_over_50ms", "n_over_100ms"]
    rows = []
    for (label, lang), g in runs.groupby(["set", "language"]):
        row = {"set": label, "language": lang, "n_runs": int(len(g)), "n_per_run": int(g["n"].iloc[0])}
        for c in cols:
            m, lo, hi = interval(g[c].to_numpy(dtype=float))
            row[c] = m
            row[c + "_lo"] = lo
            row[c + "_hi"] = hi
            row[c + "_min"] = float(g[c].min())
            row[c + "_max"] = float(g[c].max())
        rows.append(row)
    return pd.DataFrame(rows)


def threshold_report(results_dir: Path) -> pd.DataFrame:
    import json

    rows = []
    for label, pattern in (("in_sample", "tables/hybrid/run*_hybrid_meta.json"), ("heldout", "tables/hybrid_heldout/run*_heldout_meta.json")):
        files = sorted(glob.glob(str(results_dir / pattern)))
        for f in files:
            meta = json.load(open(f, encoding="utf-8"))
            for lang, thr in meta["server_info"]["length_threshold"].items():
                rows.append({"set": label, "run_id": meta["run_id"], "language": lang, "length_threshold": thr})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    results = Path(args.results_dir)
    out = Path(args.out_dir) if args.out_dir else results / "tables" / "stats"
    out.mkdir(parents=True, exist_ok=True)

    held = load(str(results / "raw" / "hybrid_heldout" / "run*_heldout_requests.csv"))
    held_runs = per_run(held, "heldout")
    parts = [held_runs]
    in_files = glob.glob(str(results / "raw" / "hybrid" / "run*_hybrid_requests.csv"))
    if in_files:
        ins = load(str(results / "raw" / "hybrid" / "run*_hybrid_requests.csv"))
        ins = ins[(ins["cell"] == "natural") & (ins["concurrency"] == ins["concurrency"].min())]
        parts.append(per_run(ins, "in_sample"))
    runs = pd.concat(parts, ignore_index=True)
    runs.to_csv(out / "hybrid_heldout_per_run.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(out / "hybrid_heldout_summary.csv", index=False)
    thr = threshold_report(results)
    thr.to_csv(out / "hybrid_heldout_thresholds.csv", index=False)

    ids = held.groupby("language")["sentence_id"].nunique()
    print("held-out distinct evaluation sentences per language:", ids.to_dict())
    print(summary[["set", "language", "n_runs", "n_per_run", "realized_escalation", "realized_escalation_min", "realized_escalation_max", "latency_median_ms", "latency_p99_ms", "n_over_50ms_max"]].to_string(index=False))
    if not thr.empty:
        print(thr.groupby(["set", "language"])["length_threshold"].agg(["min", "max"]).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
