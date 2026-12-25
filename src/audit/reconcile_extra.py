import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-6
rows = []


def check(name: str, ok: bool, detail: str) -> None:
    rows.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})


def close(a: float, b: float, tol: float = TOL) -> bool:
    return bool(np.isclose(a, b, rtol=tol, atol=tol))


def blocks_match(raw: pd.DataFrame, keys: list[str], table: pd.DataFrame, label: str) -> None:
    calc = raw.groupby(keys, as_index=False)["total_ms"].median().rename(columns={"total_ms": "calc"})
    merged = calc.merge(table, on=keys, how="outer", indicator=True)
    missing = int((merged["_merge"] != "both").sum())
    diff = float((merged["calc"] - merged["median_ms"]).abs().max()) if missing == 0 else float("nan")
    check(f"{label}: block medians recomputed", missing == 0 and diff < 1e-9, f"{len(merged)} blocks, unmatched {missing}, max abs diff {diff:.2e}")


def tuned(results: Path) -> None:
    raw_path = results / "raw" / "local_tuned" / "local_tuned.csv"
    tab_path = results / "tables" / "stats" / "tuned_block_medians.csv"
    if not raw_path.exists() or not tab_path.exists():
        check("tuned rerun inputs present", False, f"{raw_path} or {tab_path} missing")
        return
    raw = pd.read_csv(raw_path)
    tab = pd.read_csv(tab_path)
    per_cell = raw.groupby(["language", "config", "family", "run_id"]).sentence_id.nunique()
    check("tuned: distinct sentences per block", bool((per_cell == per_cell.iloc[0]).all()), f"{int(per_cell.iloc[0])} sentences per block, {len(per_cell)} blocks")
    check("tuned: row count", len(raw) == int(per_cell.sum()), f"{len(raw)} rows")
    blocks_match(raw, ["language", "config", "family", "run_id"], tab, "tuned")
    cuda = tab[tab["family"] == "torch_cuda_fp32"]
    check("tuned: slow CUDA blocks above 8 ms", int((cuda["median_ms"] > 8).sum()) == int(cuda["slow"].sum()), f"{int(cuda['slow'].sum())} of {len(cuda)} flagged")
    med = raw.groupby(["language", "config", "family"])["total_ms"].median().unstack("config")
    gain = (1 - med["tuned"] / med["fixed"]) * 100
    for fam in ["onnx_int8_cpu", "onnx_fp32_cpu", "torch_cuda_fp32"]:
        g = gain.xs(fam, level="family")
        check(f"tuned: median improvement fixed to tuned (positive = faster), {fam}", True, ", ".join(f"{l} {v:+.1f}%" for l, v in g.items()))

    sens_path = results / "tables" / "stats" / "tuned_slow_block_sensitivity.csv"
    if sens_path.exists():
        sens = pd.read_csv(sens_path)
        sens = sens[sens["comparison"] == "INT8 over CUDA"]
        slow_tab = tab[tab["family"] == "torch_cuda_fp32"]
        for (lang, cfg), g in raw.groupby(["language", "config"]):
            med = g.groupby(["family", "run_id", "sentence_id"])["total_ms"].median().unstack("family").reset_index()
            slow_runs = set(slow_tab[(slow_tab["language"] == lang) & (slow_tab["config"] == cfg) & (slow_tab["slow"])]["run_id"].tolist())
            for scope, runs in (("all_runs", sorted(med["run_id"].unique())), ("slow_runs_excluded", sorted(set(med["run_id"].unique()) - slow_runs))):
                m = med[med["run_id"].isin(runs)]
                per_sentence = m.groupby("sentence_id")[["onnx_int8_cpu", "torch_cuda_fp32"]].median()
                gm = float(np.exp(np.log(per_sentence["torch_cuda_fp32"] / per_sentence["onnx_int8_cpu"]).mean()))
                ref = sens[(sens["language"] == lang) & (sens["config"] == cfg) & (sens["scope"] == scope)]
                if ref.empty:
                    check(f"tuned: INT8 over CUDA {lang} {cfg} {scope}", False, "row missing in sensitivity table")
                    continue
                check(f"tuned: INT8 over CUDA {lang} {cfg} {scope}", close(gm, float(ref["gm_ratio"].iloc[0])) and int(ref["n_runs"].iloc[0]) == len(runs), f"recomputed {gm:.4f} over {len(runs)} runs, reported {float(ref['gm_ratio'].iloc[0]):.4f} over {int(ref['n_runs'].iloc[0])}")


def gpu(results: Path) -> None:
    raw_path = results / "raw" / "local_gpu" / "local_gpu.csv"
    tab = results / "tables" / "stats"
    if not raw_path.exists() or not (tab / "gpu_baseline_block_medians.csv").exists():
        check("gpu comparator inputs present", False, str(raw_path))
        return
    raw = pd.read_csv(raw_path)
    check("gpu: row count", len(raw) == 150000, f"{len(raw)} rows, expected 150000")
    blocks_match(raw, ["language", "family", "run_id"], pd.read_csv(tab / "gpu_baseline_block_medians.csv"), "gpu")
    desc = pd.read_csv(tab / "gpu_baseline_descriptives.csv")
    calc = raw.groupby(["language", "family"])["total_ms"].median().reset_index()
    m = calc.merge(desc, on=["language", "family"])
    check("gpu: pooled medians recomputed", len(m) == len(desc) and float((m["total_ms"] - m["median_ms"]).abs().max()) < 1e-9, f"{len(m)} cells")
    comp = pd.read_csv(tab / "gpu_baseline_comparison.csv")
    names = {"INT8 over ORT CUDA FP32": ("onnx_int8_cpu", "ort_cuda_fp32"), "INT8 over eager CUDA FP32": ("onnx_int8_cpu", "torch_cuda_fp32")}
    for lang in sorted(raw["language"].unique()):
        med = raw[raw["language"] == lang].groupby(["family", "sentence_id"])["total_ms"].median().unstack("family")
        for name, (fast, slow) in names.items():
            gm = float(np.exp(np.log(med[slow] / med[fast]).mean()))
            ref = float(comp[(comp["language"] == lang) & (comp["comparison"] == name)]["gm_ratio"].iloc[0])
            check(f"gpu: geometric-mean ratio {lang} {name}", close(gm, ref), f"recomputed {gm:.4f}, reported {ref:.4f}")


def hybrid(results: Path) -> None:
    files = sorted(glob.glob(str(results / "raw" / "hybrid" / "run*_hybrid_requests.csv")))
    cost_path = results / "tables" / "stats" / "hybrid_cost_model.csv"
    if not files or not cost_path.exists():
        check("hybrid inputs present", False, str(cost_path))
        return
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    check("hybrid: all requests ok", bool((d["status"] == "ok").all()), f"{len(d)} requests, {int((d['status'] != 'ok').sum())} not ok")
    check("hybrid: request count", len(d) == 240000, f"{len(d)} rows, expected 240000 (225000 forced + 15000 natural)")
    cost = pd.read_csv(cost_path).set_index("language")

    tail_run_path = results / "tables" / "stats" / "hybrid_tail_per_run.csv"
    tail_pool_path = results / "tables" / "stats" / "hybrid_tail_pooled.csv"
    forced = d[d["cell"].str.startswith("forced")]
    if tail_pool_path.exists():
        pooled = pd.read_csv(tail_pool_path)
        bad = 0
        worst = 0.0
        for _, r in pooled.iterrows():
            g = forced[(forced["language"] == r["language"]) & (forced["concurrency"] == r["concurrency"]) & (np.isclose(forced["nominal_p"], r["nominal_p"]))]["latency_ms"].to_numpy()
            vals = [len(g), g.mean(), np.percentile(g, 95), np.percentile(g, 99), g.max(), float((g > 50).mean())]
            ref = [r["n"], r["mean_ms"], r["p95_ms"], r["p99_ms"], r["max_ms"], r["share_over_50ms"]]
            err = max(abs(a - b) for a, b in zip(vals, ref))
            worst = max(worst, err)
            bad += int(err > 1e-6)
        check("hybrid tails: pooled cells recomputed", bad == 0, f"{len(pooled)} cells, {bad} mismatches, max abs diff {worst:.2e}")
    if tail_run_path.exists():
        per_run = pd.read_csv(tail_run_path)
        bad = 0
        worst = 0.0
        for _, r in per_run.iterrows():
            g = forced[(forced["language"] == r["language"]) & (forced["run_id"] == r["run_id"]) & (forced["concurrency"] == 10) & (forced["nominal_p"] == 0.0)]["latency_ms"].to_numpy()
            vals = [len(g), g.mean(), np.percentile(g, 95), np.percentile(g, 99), g.max(), int((g > 100).sum()), float((g > 50).mean())]
            ref = [r["n"], r["mean_ms"], r["p95_ms"], r["p99_ms"], r["max_ms"], r["n_over_100ms"], r["share_over_50ms"]]
            err = max(abs(a - b) for a, b in zip(vals, ref))
            worst = max(worst, err)
            bad += int(err > 1e-6)
        check("hybrid tails: per-run rows recomputed (10 users, 0% escalation)", bad == 0, f"{len(per_run)} rows, {bad} mismatches, max abs diff {worst:.2e}")
    for lang in sorted(d["language"].unique()):
        g = d[d["language"] == lang]
        forced = g[g["cell"].str.startswith("forced") & (g["concurrency"] == 1)]
        coefs = []
        for _, r in forced.groupby("run_id"):
            coefs.append(np.polyfit(r["escalated"].astype(float).to_numpy(), r["latency_ms"].to_numpy(), 1))
        b1, b0 = np.mean(coefs, axis=0)
        nat = g[g["cell"] == "natural"]
        rate = float(nat["escalated"].astype(float).mean())
        obs = float(nat.groupby("run_id")["latency_ms"].mean().mean())
        pred = b0 + rate * b1
        c = cost.loc[lang]
        check(f"hybrid: intercept {lang}", close(b0, c["intercept_ms"]), f"recomputed {b0:.4f}, reported {c['intercept_ms']:.4f}")
        check(f"hybrid: escalation cost {lang}", close(b1, c["escalation_cost_ms"]), f"recomputed {b1:.4f}, reported {c['escalation_cost_ms']:.4f}")
        check(f"hybrid: natural rate {lang}", close(rate, c["natural_realized_rate"]), f"recomputed {rate:.4f}, reported {c['natural_realized_rate']:.4f}")
        check(f"hybrid: natural observed mean {lang}", close(obs, c["natural_observed_mean_ms"]), f"recomputed {obs:.4f}, reported {c['natural_observed_mean_ms']:.4f}")
        check(f"hybrid: prediction error {lang}", close((pred - obs) / obs, c["natural_prediction_rel_error"]), f"recomputed {(pred - obs) / obs:.4f}, reported {c['natural_prediction_rel_error']:.4f}")
        per_sentence = nat.groupby("sentence_id")["escalated"].mean()
        check(f"hybrid: natural decisions identical across runs {lang}", bool(((per_sentence == 0) | (per_sentence == 1)).all()), f"{len(per_sentence)} unique sentences, {int(per_sentence.sum())} escalated")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--only", nargs="+", choices=["tuned", "gpu", "hybrid"], default=["tuned", "gpu", "hybrid"])
    args = parser.parse_args()
    results = Path(args.results_dir)
    for name, fn in (("tuned", tuned), ("gpu", gpu), ("hybrid", hybrid)):
        if name in args.only:
            fn(results)
    out = pd.DataFrame(rows)
    out_dir = Path(args.out_dir) if args.out_dir else results / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "reconciliation_extra.csv", index=False)
    print(out.to_string(index=False))
    failed = int((out["status"] == "FAIL").sum())
    print(f"{len(out) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
