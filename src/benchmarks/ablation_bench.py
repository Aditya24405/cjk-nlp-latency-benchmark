import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.benchmarks import runtime as rt
from src.models.hf_loader import load_tokenizer, onnx_paths
from src.utils.common import ensure_dir, save_json, set_all_seeds, sha256_file, utc_now_iso


def excluded_nodes(fp32_path: Path, rule: str | None) -> list[str]:
    if rule is None:
        return []
    import onnx

    model = onnx.load(str(fp32_path), load_external_data=False)
    names = [n.name for n in model.graph.node if n.op_type == "MatMul"]
    if rule == "ffn_out":
        return [n for n in names if "/output/dense/" in n and "/attention/" not in n]
    raise ValueError(f"unknown exclusion rule: {rule}")


def variant_dir(smoke: bool) -> Path:
    return ensure_dir(Path("results/smoke/models/ablation") if smoke else Path("models/ablation"))


def build_variant(lang: str, variant: dict[str, Any], fp32_path: Path, smoke: bool, cfg: dict[str, Any]) -> tuple[Path, float, list[str]]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path = variant_dir(smoke) / f"{lang}_int8_{variant['name']}.onnx"
    excluded = excluded_nodes(fp32_path, variant["exclude"])
    started = time.perf_counter()
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(out_path),
        weight_type=getattr(QuantType, cfg["quantization"]["weight_type"]),
        per_channel=bool(variant["per_channel"]),
        reduce_range=bool(variant["reduce_range"]),
        nodes_to_exclude=excluded,
    )
    return out_path, time.perf_counter() - started, excluded


def time_session(session, feeds: list[dict[str, np.ndarray]], warmup: int) -> list[float]:
    for i in range(warmup):
        session.run(rt.OUTPUT_NAMES, feeds[i % len(feeds)])
    out = []
    with rt.gc_paused():
        for feed in feeds:
            t0 = time.perf_counter_ns()
            session.run(rt.OUTPUT_NAMES, feed)
            out.append((time.perf_counter_ns() - t0) / 1e6)
    return out


def fidelity_pair(ref_session, cmp_session, feeds: list[dict[str, np.ndarray]], threshold: float) -> dict[str, np.ndarray]:
    cos_means, rel_l2s, ref_scores, cmp_scores = [], [], [], []
    for feed in feeds:
        ref_hidden, ref_logits = ref_session.run(rt.OUTPUT_NAMES, feed)
        cmp_hidden, cmp_logits = cmp_session.run(rt.OUTPUT_NAMES, feed)
        n = ref_hidden.shape[1]
        lo, hi = (1, n - 1) if n > 2 else (0, n)
        a = ref_hidden[0, lo:hi].astype(np.float64)
        b = cmp_hidden[0, lo:hi].astype(np.float64)
        dots = np.sum(a * b, axis=1)
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cos_means.append(float(np.mean(dots / np.maximum(norms, 1e-12))))
        rel_l2s.append(float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)))
        ref_scores.append(rt.rtd_max_probability(ref_logits))
        cmp_scores.append(rt.rtd_max_probability(cmp_logits))
    return {
        "cos": np.array(cos_means),
        "rel_l2": np.array(rel_l2s),
        "ref_score": np.array(ref_scores),
        "cmp_score": np.array(cmp_scores),
        "threshold": np.array([threshold]),
    }


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def run_language(lang: str, cfg: dict[str, Any], smoke: bool, sizes: dict[str, Any], out: dict[str, list[dict[str, Any]]]) -> None:
    fp32_path, int8_path = onnx_paths(lang, cfg, smoke)
    tokenizer = load_tokenizer(lang, cfg, smoke)
    max_length = int(cfg["max_length"])
    sample = rt.load_sample(lang, cfg, smoke, max(int(sizes["fidelity_sentences"]), int(sizes["latency_sentences"])))
    fid_sample = sample.iloc[: int(sizes["fidelity_sentences"])]
    lat_sample = sample.iloc[: int(sizes["latency_sentences"])]
    fid_feeds = [rt.encode_text(tokenizer, t, max_length) for t in fid_sample["text"]]
    lat_feeds = [rt.encode_text(tokenizer, t, max_length) for t in lat_sample["text"]]
    warmup = 3 if smoke else 20
    threshold = float(sizes["rtd_threshold"])

    for label, path in (("fp32", fp32_path), ("int8_default", int8_path)):
        times = []
        for _ in range(int(sizes["load_repeats"])):
            t0 = time.perf_counter()
            session = rt.make_ort_session(path, cfg)
            times.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        session.run(rt.OUTPUT_NAMES, lat_feeds[0])
        first_infer = (time.perf_counter() - t1) * 1000.0
        out["load"].append(
            {
                "language": lang,
                "model": label,
                "size_mb": Path(path).stat().st_size / (1024 * 1024),
                "load_ms_first": times[0],
                "load_ms_median_rest": float(np.median(times[1:])) if len(times) > 1 else float("nan"),
                "load_ms_min": float(min(times)),
                "first_inference_ms_new_session": first_infer,
            }
        )

    rng = np.random.default_rng(int(cfg["seed"]) + 17)
    for label, path in (("fp32", fp32_path), ("int8_default", int8_path)):
        for rep in range(int(sizes["thread_repeats"])):
            for threads in [sizes["thread_counts"][i] for i in rng.permutation(len(sizes["thread_counts"]))]:
                session = rt.make_ort_session(path, cfg, intra=int(threads))
                for i, latency in enumerate(time_session(session, lat_feeds, warmup)):
                    out["threads_raw"].append({"language": lang, "model": label, "threads": int(threads), "rep": rep, "iteration": i, "fwd_ms": latency})

    ref_session = rt.make_ort_session(fp32_path, cfg)
    fp32_lat = time_session(ref_session, lat_feeds, warmup)
    out["variants"].append(
        {
            "language": lang,
            "variant": "fp32_reference",
            "per_channel": None,
            "reduce_range": None,
            "excluded_matmuls": 0,
            "size_mb": Path(fp32_path).stat().st_size / (1024 * 1024),
            "quantize_seconds": float("nan"),
            "sha256": sha256_file(fp32_path),
            "matches_main_int8": None,
            "n_fidelity": 0,
            "cos_mean": 1.0,
            "cos_p05": 1.0,
            "cos_min": 1.0,
            "rel_l2_mean": 0.0,
            "flag_agreement": 1.0,
            "score_pearson": 1.0,
            "fwd_ms_mean": float(np.mean(fp32_lat)),
            "fwd_ms_median": float(np.median(fp32_lat)),
            "fwd_ms_p95": float(np.percentile(fp32_lat, 95)),
        }
    )
    main_hash = sha256_file(int8_path) if Path(int8_path).exists() else None
    for variant in cfg["ablation"]["int8_variants"]:
        path, quant_seconds, excluded = build_variant(lang, variant, fp32_path, smoke, cfg)
        session = rt.make_ort_session(path, cfg)
        pair = fidelity_pair(ref_session, session, fid_feeds, threshold)
        latency = time_session(session, lat_feeds, warmup)
        flags_ref = pair["ref_score"] >= threshold
        flags_cmp = pair["cmp_score"] >= threshold
        file_hash = sha256_file(path)
        out["variants"].append(
            {
                "language": lang,
                "variant": variant["name"],
                "per_channel": bool(variant["per_channel"]),
                "reduce_range": bool(variant["reduce_range"]),
                "excluded_matmuls": len(excluded),
                "size_mb": path.stat().st_size / (1024 * 1024),
                "quantize_seconds": quant_seconds,
                "sha256": file_hash,
                "matches_main_int8": bool(main_hash == file_hash) if variant["name"] == "default" else None,
                "n_fidelity": int(len(pair["cos"])),
                "cos_mean": float(np.mean(pair["cos"])),
                "cos_p05": float(np.percentile(pair["cos"], 5)),
                "cos_min": float(np.min(pair["cos"])),
                "rel_l2_mean": float(np.mean(pair["rel_l2"])),
                "flag_agreement": float(np.mean(flags_ref == flags_cmp)),
                "score_pearson": pearson(pair["ref_score"], pair["cmp_score"]),
                "fwd_ms_mean": float(np.mean(latency)),
                "fwd_ms_median": float(np.median(latency)),
                "fwd_ms_p95": float(np.percentile(latency, 95)),
            }
        )
        for i, sid in enumerate(fid_sample["sentence_id"]):
            out["variant_sentences"].append(
                {
                    "language": lang,
                    "variant": variant["name"],
                    "sentence_id": sid,
                    "cos_token_mean": float(pair["cos"][i]),
                    "rel_l2": float(pair["rel_l2"][i]),
                    "score_fp32": float(pair["ref_score"][i]),
                    "score_variant": float(pair["cmp_score"][i]),
                }
            )
        print(f"{lang} {variant['name']}: cos {np.mean(pair['cos']):.5f} relL2 {np.mean(pair['rel_l2']):.4f} agree {np.mean(flags_ref == flags_cmp):.3f} median {np.median(latency):.3f} ms")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()

    cfg = rt.load_full_config(args.config)
    smoke = args.smoke_test
    env_state = rt.check_thread_env(cfg, smoke)
    power = rt.enforce_power(smoke, args.allow_battery)
    set_all_seeds(int(cfg["seed"]))
    sizes = rt.ablation_sizes(cfg, smoke)
    started = utc_now_iso()

    out: dict[str, list[dict[str, Any]]] = {"load": [], "threads_raw": [], "variants": [], "variant_sentences": []}
    for lang in args.languages:
        run_language(lang, cfg, smoke, sizes, out)

    raw = rt.raw_dir(smoke, "ablation")
    tables = rt.table_dir(smoke, "ablation")
    threads_df = pd.DataFrame(out["threads_raw"])
    threads_df.to_csv(raw / "thread_scaling_raw.csv", index=False, encoding="utf-8")
    pd.DataFrame(out["variant_sentences"]).to_csv(raw / "int8_variant_sentences.csv", index=False, encoding="utf-8")
    threads_summary = rt.summarize_frame(threads_df, ["language", "model", "threads"], ["fwd_ms"])
    baseline = threads_summary[threads_summary["threads"] == threads_summary["threads"].min()].set_index(["language", "model"])["fwd_ms_median"]
    threads_summary["speedup_vs_min_threads"] = [
        float(baseline[(r.language, r.model)] / r.fwd_ms_median) for r in threads_summary.itertuples()
    ]
    threads_summary.to_csv(tables / "thread_scaling_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(out["load"]).to_csv(tables / "load_and_size.csv", index=False, encoding="utf-8")
    variants_df = pd.DataFrame(out["variants"])
    variants_df.to_csv(tables / "int8_variants.csv", index=False, encoding="utf-8")
    save_json(
        {
            "started_utc": started,
            "finished_utc": utc_now_iso(),
            "smoke_test": smoke,
            "sizes": sizes,
            "env": env_state,
            "power": power,
            "config_hashes": rt.config_hashes(args.config),
            "default_variant_matches_main_int8": {
                r["language"]: r["matches_main_int8"] for r in out["variants"] if r["variant"] == "default"
            },
        },
        tables / "ablation_meta.json",
    )
    print(f"ablation tables written to {tables}")
    bad = variants_df[(variants_df["variant"] != "fp32_reference") & (~np.isfinite(variants_df["cos_mean"]))]
    if len(bad):
        print("FAIL: non-finite fidelity values in ablation")
        sys.exit(1)


if __name__ == "__main__":
    main()
