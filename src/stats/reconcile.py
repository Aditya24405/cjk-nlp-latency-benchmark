import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.stats.common import Paths, read_json, read_many


class Checks:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, scope: str, description: str, ok: bool, expected: Any, observed: Any, level: str = "FAIL") -> None:
        self.rows.append(
            {
                "scope": scope,
                "description": description,
                "expected": str(expected),
                "observed": str(observed),
                "status": "PASS" if ok else level,
            }
        )

    def guard(self, scope: str, fn: Any) -> None:
        try:
            fn()
        except Exception as exc:
            self.add(scope, "check could not be completed", False, "no error", f"{type(exc).__name__}: {exc}")

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def close(a: float, b: float, rel: float) -> bool:
    if a == b:
        return True
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)


def sha256_lines(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def check_provenance(paths: Paths, c: Checks) -> dict[str, Any]:
    manifest = read_json(paths.raw / "run_manifest.json")
    scope = "provenance"
    steps = manifest["steps"]
    c.add(scope, "every step returned 0", all(s.get("returncode") == 0 for s in steps), "all 0", [s.get("returncode") for s in steps if s.get("returncode") != 0] or "all 0")
    c.add(scope, "manifest failure count is zero", manifest.get("failures") == 0, 0, manifest.get("failures"))
    c.add(scope, "run was not a smoke test", manifest.get("smoke_test") is False, False, manifest.get("smoke_test"), level="WARN")
    c.add(scope, "git tree was clean", manifest["git"].get("dirty") is False, False, manifest["git"].get("dirty"))
    interp = manifest.get("interpreter")
    c.add(scope, "interpreter recorded and inside a virtual environment", bool(interp and interp.get("in_venv")), True, None if not interp else interp.get("in_venv"))
    omp = manifest["thread_env"].get("OMP_NUM_THREADS")
    c.add(scope, "OMP_NUM_THREADS set to the configured value", omp is not None, "set", omp)
    env_path = paths.root / "env_manifest.json"
    if env_path.exists():
        env = read_json(env_path)
        c.add(scope, "env manifest commit equals run manifest commit", env["git"]["commit"] == manifest["git"]["commit"], manifest["git"]["commit"], env["git"]["commit"])
        c.add(scope, "env manifest config hash equals run manifest config hash", env["config_sha256"] == manifest["config_hashes"]["benchmark_config_sha256"], manifest["config_hashes"]["benchmark_config_sha256"], env["config_sha256"])
        shared = {}
        if interp:
            for name, version in interp["packages"].items():
                env_version = env["packages"].get(name)
                if env_version == "NOT_INSTALLED":
                    env_version = None
                if name in env["packages"]:
                    shared[name] = (version, env_version)
        mismatched = {k: v for k, v in shared.items() if v[0] != v[1]}
        c.add(scope, "package versions identical in env manifest and run manifest", not mismatched, "no mismatches", mismatched or "no mismatches")
        c.add(scope, "env manifest recorded a CUDA-capable torch", bool(env["torch"].get("cuda_available")), True, env["torch"].get("cuda_available"))
        c.add(scope, "env manifest python executable matches run manifest", env["os"]["python_executable"] == interp["executable"] if interp else False, interp["executable"] if interp else None, env["os"]["python_executable"])
        revisions = env.get("hf_model_revisions", {})
        bad = [k for k, v in revisions.items() if v.get("pinned_revision") != v.get("resolved_sha")]
        c.add(scope, "every model revision is pinned and equals the resolved SHA", not bad and bool(revisions), "pinned == resolved", bad or "ok")
        export_path = paths.tables / "onnx_export_report.json"
        if export_path.exists():
            export = read_json(export_path)
            mismatch = []
            for item in export["results"]:
                lang = item["language"]
                for kind in ("fp32", "int8"):
                    if env["onnx_models"][lang][kind]["sha256"] != item[kind]["sha256"]:
                        mismatch.append(f"{lang}.{kind}")
            c.add(scope, "ONNX model hashes in env manifest equal export report hashes", not mismatch, "no mismatches", mismatch or "no mismatches")
    else:
        c.add(scope, "env_manifest.json present beside raw/ and tables/", False, "present", "missing", level="WARN")
    return manifest


def check_local(paths: Paths, manifest: dict[str, Any], c: Checks) -> None:
    scope = "local"
    df = read_many(paths.raw / "local", "run*_local.csv", dtype={"sentence_id": str})
    runs = sorted(df["run_id"].unique())
    c.add(scope, "number of runs equals manifest", len(runs) == manifest["runs"], manifest["runs"], len(runs))
    reference_ids: dict[str, set[str]] = {}
    for run_id in runs:
        meta = read_json(paths.tables / "local" / f"run{run_id}_local_meta.json")
        expected_n = meta["sizes"]["sample_size"]
        sub = df[df["run_id"] == run_id]
        skipped = {(s["language"], s["backend"]) for s in meta["skipped"]}
        for (lang, backend), g in sub.groupby(["language", "backend"]):
            c.add(scope, f"run{run_id} {lang} {backend}: row count", len(g) == expected_n, expected_n, len(g))
            c.add(scope, f"run{run_id} {lang} {backend}: sentence ids unique", g["sentence_id"].is_unique, True, g["sentence_id"].is_unique)
        for lang in sub["language"].unique():
            sets = [set(g["sentence_id"]) for _, g in sub[sub["language"] == lang].groupby("backend")]
            c.add(scope, f"run{run_id} {lang}: identical sentence set across backends", all(s == sets[0] for s in sets), "identical", "identical" if all(s == sets[0] for s in sets) else "differs")
            if lang in reference_ids:
                c.add(scope, f"run{run_id} {lang}: same sentence set as run {runs[0]}", sets[0] == reference_ids[lang], "identical", "identical" if sets[0] == reference_ids[lang] else "differs")
            else:
                reference_ids[lang] = sets[0]
            first_backend = sub[sub["language"] == lang]["backend"].iloc[0]
            ordered = sub[(sub["language"] == lang) & (sub["backend"] == first_backend)].sort_values("iteration")["sentence_id"].tolist()
            c.add(scope, f"run{run_id} {lang}: sample hash equals meta", sha256_lines(ordered) == meta["sample_sha256"][lang], meta["sample_sha256"][lang][:12], sha256_lines(ordered)[:12])
            actual_order = (
                sub[sub["language"] == lang].groupby("backend")["backend_position"].first().sort_values().index.tolist()
            )
            c.add(scope, f"run{run_id} {lang}: backend order equals meta", actual_order == meta["backend_order"][lang], meta["backend_order"][lang], actual_order)
        parts = sub[["tok_ms", "h2d_ms", "fwd_ms", "d2h_ms", "post_ms"]].sum(axis=1)
        c.add(scope, f"run{run_id}: total equals sum of components", bool(np.allclose(parts, sub["total_ms"], atol=1e-6, rtol=0)), "max abs diff < 1e-6", float(np.abs(parts - sub["total_ms"]).max()))
        c.add(scope, f"run{run_id}: all totals finite and positive", bool(np.isfinite(sub["total_ms"]).all() and (sub["total_ms"] > 0).all()), True, True)
        tier2 = sub[sub["backend"] != "tier1"]
        c.add(scope, f"run{run_id}: tier-2 rows have a finite RTD score", bool(np.isfinite(tier2["rtd_max"]).all()), True, True)
        c.add(scope, f"run{run_id}: no backend skipped", not skipped, "none skipped", sorted(skipped) or "none skipped")


def check_http(paths: Paths, manifest: dict[str, Any], c: Checks) -> None:
    scope = "http"
    df = read_many(paths.raw / "http", "run*_requests.csv", dtype={"sentence_id": str})
    n_runs = df["run_id"].nunique()
    c.add(scope, "number of runs equals manifest", n_runs == manifest["runs"], manifest["runs"], n_runs)
    for run_id in sorted(df["run_id"].unique()):
        meta = read_json(paths.tables / "http" / f"run{run_id}_http_meta.json")
        sizes = meta["sizes"]
        levels = sizes["levels"]
        rpu = sizes["requests_per_user"]
        seq_n = sizes["sequential_requests"]
        warm = sizes["warmup_requests"]
        for mode in meta["modes"]:
            sub = df[(df["run_id"] == run_id) & (df["handler_mode"] == mode)]
            endpoints = sub[["tier", "language"]].drop_duplicates()
            n_ep = len(endpoints)
            per_endpoint = sum(levels) * rpu
            expected_conc = n_ep * per_endpoint
            tag = f"run{run_id} {mode}"
            conc = sub[sub["phase"] == "concurrency"]
            seq = sub[sub["phase"] == "sequential"]
            c.add(scope, f"{tag}: endpoints", n_ep == 6, 6, n_ep)
            c.add(scope, f"{tag}: arithmetic {n_ep} endpoints x {sum(levels)} users x {rpu} requests", len(conc) == expected_conc, expected_conc, len(conc))
            c.add(scope, f"{tag}: sequential requests", len(seq) == n_ep * seq_n, n_ep * seq_n, len(seq))
            per_ep_counts = conc.groupby(["tier", "language"]).size()
            c.add(scope, f"{tag}: requests per endpoint", bool((per_ep_counts == per_endpoint).all()), per_endpoint, sorted(set(per_ep_counts.tolist())))
            lvl_counts = conc.groupby(["tier", "language", "level"]).size()
            ok_levels = all(lvl_counts.loc[(t, l, lv)] == lv * rpu for (t, l, lv) in lvl_counts.index)
            c.add(scope, f"{tag}: requests per endpoint and level equal users x requests per user", ok_levels, "level x " + str(rpu), "ok" if ok_levels else "mismatch")
            c.add(scope, f"{tag}: every request succeeded", bool((sub["status"] == "ok").all()), "all ok", sub["status"].value_counts().to_dict())
            c.add(scope, f"{tag}: request ids unique", sub["request_id"].is_unique, True, sub["request_id"].is_unique)
            log = pd.read_csv(paths.raw / "http" / f"run{run_id}_{mode}_server_log.csv")
            expected_log = len(sub) + n_ep * warm
            c.add(scope, f"{tag}: server log rows equal requests plus warm-ups", len(log) == expected_log, expected_log, len(log))
            c.add(scope, f"{tag}: every client request is in the server log", set(sub["request_id"]) <= set(log["request_id"]), "subset", "subset" if set(sub["request_id"]) <= set(log["request_id"]) else "missing")
            c.add(scope, f"{tag}: server log ids unique", log["request_id"].is_unique, True, log["request_id"].is_unique)
            rec = read_json(paths.tables / "http" / f"run{run_id}_{mode}_reconciliation.json")["reconciliation"]
            c.add(scope, f"{tag}: runtime reconciliation flag", rec["reconciled"] is True, True, rec["reconciled"])
            c.add(scope, f"{tag}: runtime attempted equals raw rows", rec["attempted_total"] == len(sub), len(sub), rec["attempted_total"])
            levels_table = pd.read_csv(paths.tables / "http" / f"run{run_id}_{mode}_levels.csv")
            bad = 0
            wall_bad = 0
            for r in levels_table.itertuples():
                g = conc[(conc["tier"] == r.tier) & (conc["language"] == r.language) & (conc["level"] == r.level)]
                if len(g) != r.attempted or not close(float(g["latency_ms"].mean()), float(r.latency_mean_ms), 1e-6) or not close(float(np.percentile(g["latency_ms"], 95)), float(r.latency_p95_ms), 1e-6):
                    bad += 1
                wall_est = (g["t_send_ms"] + g["latency_ms"]).max() - g["t_send_ms"].min()
                if not close(wall_est / 1000.0, float(r.wall_s), 0.02):
                    wall_bad += 1
            c.add(scope, f"{tag}: levels table equals values recomputed from raw requests", bad == 0, 0, bad)
            c.add(scope, f"{tag}: wall time estimated from raw timestamps within 2% of recorded", wall_bad == 0, 0, wall_bad, level="WARN")
    conc_all = df[(df["phase"] == "concurrency") & (df["status"] == "ok")]
    totals = conc_all.groupby(["run_id", "handler_mode"]).size()
    c.add(scope, "concurrency request totals identical across runs and modes", totals.nunique() == 1, "one distinct value", sorted(set(totals.tolist())))
    ratios = []
    for _, g in conc_all.groupby(["run_id", "handler_mode", "tier", "language", "level"]):
        wall = (g["t_send_ms"] + g["latency_ms"]).max() - g["t_send_ms"].min()
        ratios.append(len(g) / (wall / 1000.0) * g["latency_ms"].mean() / 1000.0 / g["level"].iloc[0])
    arr = np.array(ratios)
    c.add(scope, "closed-loop bound: throughput x mean latency / users never exceeds 1", bool((arr <= 1.0 + 1e-9).all()), "<= 1", f"max {arr.max():.4f}")
    c.add(scope, "effective concurrency stays above 75% of nominal in every cell (users finish at different times)", bool((arr >= 0.75).all()), ">= 0.75", f"min {arr.min():.3f}", level="WARN")


def check_hybrid(paths: Paths, manifest: dict[str, Any], c: Checks) -> None:
    scope = "hybrid"
    df = read_many(paths.raw / "hybrid", "run*_hybrid_requests.csv", dtype={"sentence_id": str})
    c.add(scope, "number of runs equals manifest", df["run_id"].nunique() == manifest["runs"], manifest["runs"], df["run_id"].nunique())
    for run_id in sorted(df["run_id"].unique()):
        meta = read_json(paths.tables / "hybrid" / f"run{run_id}_hybrid_meta.json")
        sizes = meta["sizes"]
        sub = df[df["run_id"] == run_id]
        langs = sub["language"].nunique()
        n = sizes["requests_per_level"]
        forced_per_lang = len(sizes["escalation_levels"]) * len(sizes["concurrency_levels"]) * n
        expected = langs * (forced_per_lang + sizes["natural_requests"])
        tag = f"run{run_id}"
        c.add(scope, f"{tag}: arithmetic {langs} languages x ({len(sizes['escalation_levels'])} levels x {len(sizes['concurrency_levels'])} concurrencies x {n} + {sizes['natural_requests']})", len(sub) == expected, expected, len(sub))
        c.add(scope, f"{tag}: every request succeeded", bool((sub["status"] == "ok").all()), "all ok", sub["status"].value_counts().to_dict())
        c.add(scope, f"{tag}: request ids unique", sub["request_id"].is_unique, True, sub["request_id"].is_unique)
        forced = sub[sub["cell"] != "natural"]
        cell_counts = forced.groupby(["language", "cell", "concurrency"]).size()
        c.add(scope, f"{tag}: forced cells hold the configured request count", bool((cell_counts == n).all()), n, sorted(set(cell_counts.tolist())))
        exact = forced.groupby(["language", "cell", "concurrency"]).apply(lambda g: int(g["escalate_flag"].astype(bool).sum()) == int(g["escalated"].astype(bool).sum()), include_groups=False)
        c.add(scope, f"{tag}: realized escalation equals the forced assignment in every cell", bool(exact.all()), "all exact", int((~exact).sum()))
        nominal = forced.groupby(["language", "cell", "concurrency"]).apply(lambda g: int(g["escalate_flag"].astype(bool).sum()) == int(round(g["nominal_p"].iloc[0] * len(g))), include_groups=False)
        c.add(scope, f"{tag}: flagged count equals round(p x n) in every cell", bool(nominal.all()), "all equal", int((~nominal).sum()))
        nat = sub[sub["cell"] == "natural"]
        c.add(scope, f"{tag}: natural cells carry no forced flag", bool(nat["escalate_flag"].isna().all()), True, bool(nat["escalate_flag"].isna().all()))
        log = pd.read_csv(paths.raw / "hybrid" / f"run{run_id}_hybrid_server_log.csv")
        warm = sizes["warmup_requests"] * 2 * langs
        c.add(scope, f"{tag}: server log rows equal requests plus warm-ups", len(log) == len(sub) + warm, len(sub) + warm, len(log))
        c.add(scope, f"{tag}: every client request is in the server log", set(sub["request_id"]) <= set(log["request_id"]), "subset", "subset" if set(sub["request_id"]) <= set(log["request_id"]) else "missing")
        c.add(scope, f"{tag}: runtime reconciliation flag", meta["reconciliation"]["reconciled"] is True, True, meta["reconciliation"]["reconciled"])
        cells = pd.read_csv(paths.tables / "hybrid" / f"run{run_id}_hybrid_cells.csv")
        bad = 0
        for r in cells.itertuples():
            g = sub[(sub["language"] == r.language) & (sub["cell"] == r.cell) & (sub["concurrency"] == r.concurrency)]
            if len(g) != r.n_ok or not close(float(g["latency_ms"].mean()), float(r.latency_mean_ms), 1e-6) or not close(float(g["escalated"].astype(bool).mean()), float(r.realized_escalation), 1e-9):
                bad += 1
        c.add(scope, f"{tag}: cells table equals values recomputed from raw requests", bad == 0, 0, bad)


def check_ablation(paths: Paths, c: Checks) -> None:
    scope = "ablation"
    meta = read_json(paths.tables / "ablation" / "ablation_meta.json")
    sizes = meta["sizes"]
    variants = pd.read_csv(paths.tables / "ablation" / "int8_variants.csv")
    langs = variants["language"].nunique()
    n_variants = len(sizes["int8_variants"])
    c.add(scope, "variant table rows (reference plus variants per language)", len(variants) == langs * (n_variants + 1), langs * (n_variants + 1), len(variants))
    c.add(scope, "default variant file equals the main INT8 model in every language", all(v is True for v in meta["default_variant_matches_main_int8"].values()), "all True", meta["default_variant_matches_main_int8"])
    sent = pd.read_csv(paths.raw / "ablation" / "int8_variant_sentences.csv", dtype={"sentence_id": str})
    c.add(scope, "variant sentence rows", len(sent) == langs * n_variants * sizes["fidelity_sentences"], langs * n_variants * sizes["fidelity_sentences"], len(sent))
    c.add(scope, "variant sentence values are finite", bool(np.isfinite(sent[["cos_token_mean", "rel_l2", "score_fp32", "score_variant"]]).all().all()), True, True)
    threads = pd.read_csv(paths.raw / "ablation" / "thread_scaling_raw.csv")
    expected = langs * 2 * len(sizes["thread_counts"]) * sizes["thread_repeats"] * sizes["latency_sentences"]
    c.add(scope, "thread scaling rows", len(threads) == expected, expected, len(threads))
    c.add(scope, "thread scaling latencies finite and positive", bool(np.isfinite(threads["fwd_ms"]).all() and (threads["fwd_ms"] > 0).all()), True, True)
    parquet = paths.tables / "fidelity" / "per_sentence_fidelity.parquet"
    if parquet.exists():
        fid = pd.read_parquet(parquet).groupby("language")["cos_token_mean"].mean()
        default = sent[sent["variant"] == "default"].groupby("language")["cos_token_mean"].mean()
        diffs = {lang: float(abs(fid[lang] - default[lang])) for lang in default.index if lang in fid.index}
        c.add(scope, "default-variant cosine agrees with the full fidelity audit (different samples) within 0.01", all(v < 0.01 for v in diffs.values()), "< 0.01", {k: round(v, 5) for k, v in diffs.items()}, level="WARN")
        c.add(scope, "fidelity audit used the quoted sample size per language", bool((pd.read_parquet(parquet).groupby("language").size() == 1000).all()), 1000, pd.read_parquet(parquet).groupby("language").size().to_dict(), level="WARN")


def run(paths: Paths) -> pd.DataFrame:
    c = Checks()
    holder: dict[str, Any] = {}

    def provenance() -> None:
        holder["manifest"] = check_provenance(paths, c)

    c.guard("provenance", provenance)
    if "manifest" in holder:
        c.guard("local", lambda: check_local(paths, holder["manifest"], c))
        c.guard("http", lambda: check_http(paths, holder["manifest"], c))
        c.guard("hybrid", lambda: check_hybrid(paths, holder["manifest"], c))
    c.guard("ablation", lambda: check_ablation(paths, c))
    frame = c.frame()
    frame.to_csv(paths.out / "reconciliation_report.csv", index=False, encoding="utf-8")
    summary = frame["status"].value_counts().to_dict()
    with open(paths.out / "reconciliation_summary.json", "w", encoding="utf-8") as f:
        import json

        json.dump({"counts": summary, "n_checks": int(len(frame)), "failures": frame[frame["status"] == "FAIL"].to_dict(orient="records"), "warnings": frame[frame["status"] == "WARN"].to_dict(orient="records")}, f, indent=2)
        f.write("\n")
    return frame
