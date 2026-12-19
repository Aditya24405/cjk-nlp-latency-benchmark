import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.models.export_onnx import INPUT_NAMES, OUTPUT_NAMES, encode, make_session
from src.models.hf_loader import load_tokenizer, onnx_paths
from src.utils.common import ensure_dir, load_corpus, load_json, save_json, set_all_seeds, sha256_file, utc_now_iso

EPS = 1e-12
THRESHOLDS = [0.1, 0.25, 0.5, 0.75, 0.9]


def token_cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dots = np.sum(a * b, axis=-1)
    norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return dots / np.maximum(norms, EPS)


def vector_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), EPS))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def distribution(values: np.ndarray, prefix: str, rng: np.random.Generator, bootstrap: int) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    out = {
        f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        f"{prefix}_p01": float(np.percentile(arr, 1)),
        f"{prefix}_p05": float(np.percentile(arr, 5)),
        f"{prefix}_p95": float(np.percentile(arr, 95)),
        f"{prefix}_min": float(arr.min()),
        f"{prefix}_max": float(arr.max()),
    }
    if bootstrap > 0 and arr.size > 1:
        idx = rng.integers(0, arr.size, size=(bootstrap, arr.size))
        means = arr[idx].mean(axis=1)
        out[f"{prefix}_mean_ci_low"] = float(np.percentile(means, 2.5))
        out[f"{prefix}_mean_ci_high"] = float(np.percentile(means, 97.5))
    return out


def run_language(lang: str, cfg: dict[str, Any], smoke: bool, sample_size: int | None, bootstrap: int) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]], dict[str, np.ndarray]]:
    meta = cfg["languages"][lang]
    fp32_path, int8_path = onnx_paths(lang, cfg, smoke)
    for p in (fp32_path, int8_path):
        if not Path(p).exists():
            raise FileNotFoundError(f"missing ONNX model {p}; run src.models.export_onnx first")
    tokenizer = load_tokenizer(lang, cfg, smoke)
    session_fp32 = make_session(Path(fp32_path), cfg)
    session_int8 = make_session(Path(int8_path), cfg)

    df = load_corpus(meta["corpus_path"], cfg["corpus"]["text_column"])
    texts_all = df[cfg["corpus"]["text_column"]].astype(str).tolist()
    ids_all = df["sentence_id"].to_numpy()
    rng = np.random.default_rng(cfg["seed"])
    if sample_size is not None and sample_size < len(texts_all):
        pick = np.sort(rng.choice(len(texts_all), size=sample_size, replace=False))
    else:
        pick = np.arange(len(texts_all))

    rows: list[dict[str, Any]] = []
    pooled_fp32: list[np.ndarray] = []
    pooled_int8: list[np.ndarray] = []
    cls_fp32: list[np.ndarray] = []
    cls_int8: list[np.ndarray] = []
    score_fp32: list[float] = []
    score_int8: list[float] = []
    hidden_std: list[float] = []
    for i in pick:
        feed = encode(tokenizer, texts_all[i], cfg["max_length"])
        h32, l32 = session_fp32.run(OUTPUT_NAMES, feed)
        h8, l8 = session_int8.run(OUTPUT_NAMES, feed)
        h32, h8, l32, l8 = h32[0], h8[0], l32[0], l8[0]
        if h32.shape[0] <= 2:
            continue
        c32, c8 = h32[1:-1], h8[1:-1]
        p32, p8 = l32[1:-1], l8[1:-1]
        tok_cos = token_cosines(c32, c8)
        pooled_a, pooled_b = c32.mean(axis=0), c8.mean(axis=0)
        diff = c32 - c8
        pred32, pred8 = p32 > 0, p8 > 0
        prob32, prob8 = sigmoid(p32), sigmoid(p8)
        rows.append(
            {
                "language": lang,
                "sentence_id": int(ids_all[i]),
                "n_tokens": int(c32.shape[0]),
                "cos_token_mean": float(tok_cos.mean()),
                "cos_token_min": float(tok_cos.min()),
                "cos_pooled": vector_cosine(pooled_a, pooled_b),
                "cos_cls": vector_cosine(h32[0], h8[0]),
                "hidden_mae": float(np.abs(diff).mean()),
                "hidden_rel_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(c32), EPS)),
                "logit_mae": float(np.abs(p32 - p8).mean()),
                "logit_max_abs": float(np.abs(p32 - p8).max()),
                "rtd_token_agreement": float((pred32 == pred8).mean()),
                "rtd_any_replaced_fp32": int(pred32.any()),
                "rtd_any_replaced_int8": int(pred8.any()),
                "score_fp32": float(prob32.max()),
                "score_int8": float(prob8.max()),
                "fp32_hidden_token_std": float(c32.std(axis=0).mean()),
            }
        )
        pooled_fp32.append(pooled_a)
        pooled_int8.append(pooled_b)
        cls_fp32.append(h32[0])
        cls_int8.append(h8[0])
        score_fp32.append(float(prob32.max()))
        score_int8.append(float(prob8.max()))
        hidden_std.append(float(c32.std(axis=0).mean()))

    frame = pd.DataFrame(rows)
    n = len(frame)
    shift = np.roll(np.arange(n), 1)
    control_pooled = np.array([vector_cosine(pooled_fp32[j], pooled_int8[shift[j]]) for j in range(n)])
    control_cls = np.array([vector_cosine(cls_fp32[j], cls_int8[shift[j]]) for j in range(n)])

    cos = frame["cos_token_mean"].to_numpy()
    rounded = np.round(cos, 12)
    values, counts = np.unique(rounded, return_counts=True)
    mode_share = float(counts.max() / n)
    spearman = stats.spearmanr(cos, frame["n_tokens"].to_numpy())
    summary: dict[str, Any] = {
        "language": lang,
        "n_sentences": int(n),
        "sampled": bool(sample_size is not None and sample_size < len(texts_all)),
        "fp32_model_sha256": sha256_file(fp32_path),
        "int8_model_sha256": sha256_file(int8_path),
        "tokens_compared_total": int(frame["n_tokens"].sum()),
        "diag_unique_cosine_values_12dp": int(values.size),
        "diag_mode_share": mode_share,
        "diag_cosine_sd_below_1e6": bool(cos.std(ddof=1) < 1e-6),
        "diag_spearman_cos_vs_length": float(spearman.statistic),
        "diag_fp32_hidden_token_std_mean": float(np.mean(hidden_std)),
        "control_pooled_cos_mean": float(control_pooled.mean()),
        "control_cls_cos_mean": float(control_cls.mean()),
        "pooled_cos_exceeds_control": bool(frame["cos_pooled"].mean() > control_pooled.mean()),
    }
    summary.update(distribution(cos, "cos_token_mean", rng, bootstrap))
    summary.update(distribution(frame["cos_token_min"].to_numpy(), "cos_token_min", rng, 0))
    summary.update(distribution(frame["cos_pooled"].to_numpy(), "cos_pooled", rng, bootstrap))
    summary.update(distribution(frame["cos_cls"].to_numpy(), "cos_cls", rng, 0))
    summary.update(distribution(frame["hidden_rel_l2"].to_numpy(), "hidden_rel_l2", rng, 0))
    summary.update(distribution(frame["hidden_mae"].to_numpy(), "hidden_mae", rng, 0))
    summary.update(distribution(frame["logit_mae"].to_numpy(), "logit_mae", rng, 0))
    summary.update(distribution(frame["rtd_token_agreement"].to_numpy(), "rtd_token_agreement", rng, bootstrap))
    summary["rtd_sentence_flag_agreement"] = float((frame["rtd_any_replaced_fp32"] == frame["rtd_any_replaced_int8"]).mean())
    summary["rtd_flag_rate_fp32"] = float(frame["rtd_any_replaced_fp32"].mean())
    summary["rtd_flag_rate_int8"] = float(frame["rtd_any_replaced_int8"].mean())
    summary["score_pearson"] = float(stats.pearsonr(score_fp32, score_int8).statistic) if n > 2 and np.std(score_fp32) > 0 and np.std(score_int8) > 0 else float("nan")
    summary["score_spearman"] = float(stats.spearmanr(score_fp32, score_int8).statistic) if n > 2 else float("nan")

    routing = []
    s32, s8 = np.array(score_fp32), np.array(score_int8)
    for tau in THRESHOLDS:
        esc32, esc8 = s32 >= tau, s8 >= tau
        missed = int(np.sum(esc32 & ~esc8))
        spurious = int(np.sum(~esc32 & esc8))
        routing.append(
            {
                "language": lang,
                "threshold": tau,
                "n": int(n),
                "escalation_rate_fp32": float(esc32.mean()),
                "escalation_rate_int8": float(esc8.mean()),
                "decision_flips": missed + spurious,
                "flip_rate": float((missed + spurious) / n),
                "missed_escalations": missed,
                "spurious_escalations": spurious,
            }
        )
    arrays = {"cos": cos, "control": control_pooled}
    return summary, frame, routing, arrays


def add_routing_cost(routing: pd.DataFrame, tier2_ms: dict[str, float]) -> pd.DataFrame:
    out = routing.copy()
    out["tier2_ms_assumed"] = out["language"].map(tier2_ms)
    out["extra_ms_per_1000_requests"] = (out["spurious_escalations"] - out["missed_escalations"]) / out["n"] * 1000.0 * out["tier2_ms_assumed"]
    out["wasted_ms_per_1000_requests"] = out["spurious_escalations"] / out["n"] * 1000.0 * out["tier2_ms_assumed"]
    out["missed_per_1000_requests"] = out["missed_escalations"] / out["n"] * 1000.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--tier2-ms", nargs="*", default=[])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = load_json(args.config)
    set_all_seeds(cfg["seed"])
    out_dir = ensure_dir(args.out_dir or ("results/smoke/fidelity" if args.smoke_test else "results/tables/fidelity"))
    sample = None if args.all else (60 if args.smoke_test else args.sample_size)
    bootstrap = 200 if args.smoke_test else args.bootstrap
    tier2 = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in args.tier2_ms}

    summaries: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []
    routing_rows: list[dict[str, Any]] = []
    for lang in args.languages:
        summary, frame, routing, _ = run_language(lang, cfg, args.smoke_test, sample, bootstrap)
        summaries.append(summary)
        frames.append(frame)
        routing_rows.extend(routing)
        print(
            f"{lang}: n={summary['n_sentences']} cos mean={summary['cos_token_mean_mean']:.8f} "
            f"p05={summary['cos_token_mean_p05']:.8f} min={summary['cos_token_mean_min']:.8f} sd={summary['cos_token_mean_sd']:.3e} "
            f"unique={summary['diag_unique_cosine_values_12dp']} rtd_agree={summary['rtd_token_agreement_mean']:.4f}"
        )

    flags = []
    for s in summaries:
        if s["diag_cosine_sd_below_1e6"] or s["diag_unique_cosine_values_12dp"] < max(5, int(0.05 * s["n_sentences"])):
            flags.append(f"{s['language']}: per-sentence cosine distribution is degenerate (sd={s['cos_token_mean_sd']:.3e}, unique={s['diag_unique_cosine_values_12dp']}); inspect pipeline before reporting")
        if not s["pooled_cos_exceeds_control"]:
            flags.append(f"{s['language']}: matched pooled cosine does not exceed the shuffled-pair control")
        if s["diag_fp32_hidden_token_std_mean"] < 1e-6:
            flags.append(f"{s['language']}: FP32 hidden states are constant across tokens")

    routing_df = pd.DataFrame(routing_rows)
    if tier2:
        routing_df = add_routing_cost(routing_df, tier2)
    pd.concat(frames, ignore_index=True).to_parquet(out_dir / "per_sentence_fidelity.parquet", index=False)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "fidelity_summary.csv", index=False)
    routing_df.to_csv(out_dir / "routing_flips.csv", index=False)
    save_json(
        {
            "generated_at_utc": utc_now_iso(),
            "smoke_test": bool(args.smoke_test),
            "config_sha256": sha256_file(args.config),
            "layer": "last_hidden_state (encoder output before the replaced-token-detection head); positions 1..n-2, special tokens excluded",
            "reference": "ONNX FP32",
            "comparison": "ONNX dynamic INT8",
            "routing_signal": "sentence max replaced-token probability from the RTD head",
            "sample_size": sample,
            "bootstrap_resamples": bootstrap,
            "tier2_ms_assumed": tier2,
            "diagnostic_flags": flags,
            "per_language": summaries,
            "routing": routing_df.to_dict(orient="records"),
        },
        out_dir / "fidelity_summary.json",
    )
    for f in flags:
        print(f"FLAG: {f}")
    print(f"fidelity audit written to {out_dir} ({len(flags)} flags)")
    if flags and not args.smoke_test:
        sys.exit(1)


if __name__ == "__main__":
    main()
