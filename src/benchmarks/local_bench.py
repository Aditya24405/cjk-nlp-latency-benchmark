import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.benchmarks import runtime as rt
from src.models.hf_loader import load_tokenizer
from src.utils.common import save_json, set_all_seeds, sha256_text, utc_now_iso

ROW_COLUMNS = [
    "run_id",
    "language",
    "backend",
    "backend_position",
    "iteration",
    "sentence_id",
    "n_chars",
    "n_subwords",
    "n_tier1_tokens",
    "tok_ms",
    "h2d_ms",
    "fwd_ms",
    "d2h_ms",
    "post_ms",
    "total_ms",
    "rtd_max",
]


def measure(runner, texts: list[str], warmup: int) -> list[dict[str, float]]:
    for i in range(warmup):
        runner.run(texts[i % len(texts)])
    rows = []
    with rt.gc_paused():
        for text in texts:
            row = runner.run(text)
            row["total_ms"] = rt.total_ms(row)
            rows.append(row)
    return rows


def build_runner(backend: str, lang: str, cfg: dict[str, Any], smoke: bool, tokenizer):
    if backend == "tier1":
        return rt.Tier1Runner(cfg["languages"][lang]["tier1"])
    return rt.build_tier2(backend, lang, cfg, smoke, tokenizer)


def run_language(lang: str, lang_index: int, run_id: int, cfg: dict[str, Any], smoke: bool, sizes: dict[str, int], backends: list[str], meta: dict[str, Any]) -> list[dict[str, Any]]:
    import torch

    sample = rt.load_sample(lang, cfg, smoke, sizes["sample_size"])
    rng = np.random.default_rng(int(cfg["seed"]) * 1000 + run_id * 10 + lang_index)
    sentence_order = rng.permutation(len(sample))
    texts = sample["text"].to_numpy()[sentence_order].tolist()
    ids = sample["sentence_id"].to_numpy()[sentence_order].tolist()
    tokenizer = load_tokenizer(lang, cfg, smoke)
    active = []
    for backend in backends:
        if backend == "torch_cuda_fp32" and not torch.cuda.is_available():
            if not smoke:
                raise RuntimeError("torch_cuda_fp32 requested but CUDA is not available")
            meta["skipped"].append({"language": lang, "backend": backend, "reason": "CUDA unavailable"})
            continue
        active.append(backend)
    order = [active[i] for i in rng.permutation(len(active))]
    meta["backend_order"][lang] = order
    meta["sample_sha256"][lang] = sha256_text("\n".join(map(str, ids)))
    rows: list[dict[str, Any]] = []
    for position, backend in enumerate(order):
        runner = build_runner(backend, lang, cfg, smoke, tokenizer)
        before = rt.gpu_snapshot()
        started = time.perf_counter()
        measured = measure(runner, texts, sizes["warmup"])
        elapsed = time.perf_counter() - started
        after = rt.gpu_snapshot()
        meta["blocks"].append({"language": lang, "backend": backend, "position": position, "seconds": elapsed, "gpu_before": before, "gpu_after": after})
        for i, row in enumerate(measured):
            row.update(
                {
                    "run_id": run_id,
                    "language": lang,
                    "backend": backend,
                    "backend_position": position,
                    "iteration": i,
                    "sentence_id": ids[i],
                    "n_chars": len(texts[i]),
                }
            )
            rows.append(row)
        del runner
        if backend.startswith("torch"):
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"run {run_id} {lang} {backend}: n={len(measured)} median total {np.median([r['total_ms'] for r in measured]):.3f} ms")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--run-id", type=int, default=0)
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--backends", nargs="+", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()

    cfg = rt.load_full_config(args.config)
    smoke = args.smoke_test
    env_state = rt.check_thread_env(cfg, smoke)
    power = rt.enforce_power(smoke, args.allow_battery)
    set_all_seeds(int(cfg["seed"]))
    torch_state = rt.configure_torch(cfg)
    sizes = rt.local_sizes(cfg, smoke)
    backends = args.backends or list(cfg["local"]["backends"])

    meta: dict[str, Any] = {
        "started_utc": utc_now_iso(),
        "run_id": args.run_id,
        "smoke_test": smoke,
        "sizes": sizes,
        "backends_requested": backends,
        "env": env_state,
        "power": power,
        "torch": torch_state,
        "config_hashes": rt.config_hashes(args.config),
        "backend_order": {},
        "sample_sha256": {},
        "blocks": [],
        "skipped": [],
    }

    all_rows: list[dict[str, Any]] = []
    for lang_index, lang in enumerate(args.languages):
        all_rows.extend(run_language(lang, lang_index, args.run_id, cfg, smoke, sizes, backends, meta))

    df = pd.DataFrame(all_rows)[ROW_COLUMNS]
    raw_path = rt.raw_dir(smoke, "local") / f"run{args.run_id}_local.csv"
    df.to_csv(raw_path, index=False, encoding="utf-8")
    summary = rt.summarize_frame(df, ["language", "backend"], ["tok_ms", "h2d_ms", "fwd_ms", "d2h_ms", "post_ms", "total_ms"])
    summary.insert(0, "run_id", args.run_id)
    summary_path = rt.table_dir(smoke, "local") / f"run{args.run_id}_local_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")
    meta["finished_utc"] = utc_now_iso()
    meta["rows"] = int(len(df))
    meta["raw_path"] = str(raw_path)
    save_json(meta, rt.table_dir(smoke, "local") / f"run{args.run_id}_local_meta.json")
    print(f"local benchmark written: {raw_path} ({len(df)} rows)")
    if df[["tok_ms", "fwd_ms", "total_ms"]].isna().any().any() or (df["total_ms"] <= 0).any():
        print("FAIL: non-positive or missing timings")
        sys.exit(1)


if __name__ == "__main__":
    main()
