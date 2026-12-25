import argparse
import gc
import time
from typing import Any

import numpy as np
import pandas as pd

from src.benchmarks import runtime as rt
from src.models.hf_loader import load_tokenizer, onnx_paths
from src.utils.common import ensure_dir, save_json, set_all_seeds, utc_now_iso

FAMILIES = ["onnx_int8_cpu", "onnx_fp32_cpu", "torch_cuda_fp32"]
FIXED_THREADS = 14
COLUMNS = [
    "run_id",
    "language",
    "family",
    "config",
    "threads",
    "position",
    "iteration",
    "sentence_id",
    "n_subwords",
    "tok_ms",
    "h2d_ms",
    "fwd_ms",
    "d2h_ms",
    "post_ms",
    "total_ms",
]


def make_runner(family: str, lang: str, threads: int, cfg: dict[str, Any], smoke: bool, tokenizer):
    max_length = int(cfg["max_length"])
    if family == "torch_cuda_fp32":
        import torch

        torch.set_num_threads(int(threads))
        return rt.build_tier2(family, lang, cfg, smoke, tokenizer)
    fp32_path, int8_path = onnx_paths(lang, cfg, smoke)
    path = int8_path if family == "onnx_int8_cpu" else fp32_path
    return rt.OrtTier2(family, tokenizer, rt.make_ort_session(path, cfg, intra=int(threads)), max_length)


def time_runner(runner, texts: list[str], warmup: int) -> list[dict[str, float]]:
    for i in range(warmup):
        runner.run(texts[i % len(texts)])
    rows = []
    with rt.gc_paused():
        for text in texts:
            row = runner.run(text)
            row["total_ms"] = rt.total_ms(row)
            rows.append(row)
    return rows


def release(family: str) -> None:
    gc.collect()
    if family == "torch_cuda_fp32":
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def tune(lang: str, texts: list[str], cfg: dict[str, Any], smoke: bool, tokenizer, grid: list[int], repeats: int, warmup: int) -> list[dict[str, Any]]:
    rows = []
    for family in FAMILIES:
        for threads in grid:
            runner = make_runner(family, lang, threads, cfg, smoke, tokenizer)
            medians = []
            for _ in range(repeats):
                measured = time_runner(runner, texts, warmup)
                medians.append(float(np.median([r["total_ms"] for r in measured])))
            del runner
            release(family)
            rows.append({"language": lang, "family": family, "threads": int(threads), "median_total_ms": float(np.median(medians)), "repeat_medians": ";".join(f"{m:.4f}" for m in medians)})
            print(f"tune {lang} {family} threads={threads}: {np.median(medians):.3f} ms")
    return rows


def best_threads(tuning: pd.DataFrame, lang: str, family: str) -> int:
    sub = tuning[(tuning["language"] == lang) & (tuning["family"] == family)]
    return int(sub.sort_values(["median_total_ms", "threads"]).iloc[0]["threads"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--tune-sentences", type=int, default=300)
    parser.add_argument("--tune-repeats", type=int, default=3)
    parser.add_argument("--grid", type=int, nargs="+", default=[1, 2, 4, 8, 14])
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
    warmup = sizes["warmup"]
    tune_n = 12 if smoke else args.tune_sentences
    repeats = 1 if smoke else args.tune_repeats
    grid = [1, 2] if smoke else args.grid
    runs = 1 if smoke else args.runs
    raw_dir = ensure_dir(rt.results_root(smoke) / "raw" / "local_tuned")
    table_dir = ensure_dir(rt.results_root(smoke) / "tables" / "local_tuned")

    meta: dict[str, Any] = {
        "started_utc": utc_now_iso(),
        "smoke_test": smoke,
        "env": env_state,
        "power": power,
        "torch": torch_state,
        "grid": grid,
        "tune_sentences": tune_n,
        "tune_repeats": repeats,
        "fixed_threads": FIXED_THREADS,
        "runs": runs,
        "selection_rule": "minimum median total latency over the tuning sentences; ties resolved to fewer threads",
        "tuning_and_evaluation_sentences_disjoint": True,
        "evaluation_sentences": {},
        "chosen_threads": {},
    }

    samples: dict[str, pd.DataFrame] = {}
    tokenizers: dict[str, Any] = {}
    tuning_rows: list[dict[str, Any]] = []
    for lang_index, lang in enumerate(args.languages):
        sample = rt.load_sample(lang, cfg, smoke, sizes["sample_size"])
        rng = np.random.default_rng(int(cfg["seed"]) * 7919 + lang_index)
        order = rng.permutation(len(sample))
        tune_idx, eval_idx = order[:tune_n], order[tune_n:]
        samples[lang] = sample.iloc[eval_idx].reset_index(drop=True)
        tokenizers[lang] = load_tokenizer(lang, cfg, smoke)
        tune_texts = sample.iloc[tune_idx]["text"].tolist()
        tuning_rows.extend(tune(lang, tune_texts, cfg, smoke, tokenizers[lang], grid, repeats, warmup))
        meta["evaluation_sentences"][lang] = int(len(eval_idx))

    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(table_dir / "tuning_selection.csv", index=False, encoding="utf-8")
    chosen = {lang: {family: best_threads(tuning, lang, family) for family in FAMILIES} for lang in args.languages}
    meta["chosen_threads"] = chosen
    print("chosen threads:", chosen)

    all_rows: list[dict[str, Any]] = []
    for run_id in range(runs):
        for lang_index, lang in enumerate(args.languages):
            sample = samples[lang]
            rng = np.random.default_rng(int(cfg["seed"]) * 1000 + run_id * 10 + lang_index + 500)
            perm = rng.permutation(len(sample))
            texts = sample["text"].to_numpy()[perm].tolist()
            ids = sample["sentence_id"].to_numpy()[perm].tolist()
            fixed_threads = FIXED_THREADS if not smoke else grid[-1]
            configs = []
            for family in FAMILIES:
                configs.append((family, "fixed", fixed_threads))
                configs.append((family, "tuned", chosen[lang][family]))
            order = [configs[i] for i in rng.permutation(len(configs))]
            for position, (family, label, threads) in enumerate(order):
                runner = make_runner(family, lang, threads, cfg, smoke, tokenizers[lang])
                started = time.perf_counter()
                measured = time_runner(runner, texts, warmup)
                elapsed = time.perf_counter() - started
                del runner
                release(family)
                for i, row in enumerate(measured):
                    row.update({"run_id": run_id, "language": lang, "family": family, "config": label, "threads": int(threads), "position": position, "iteration": i, "sentence_id": ids[i]})
                    all_rows.append(row)
                print(f"run {run_id} {lang} {family} {label} threads={threads}: median {np.median([r['total_ms'] for r in measured]):.3f} ms ({elapsed:.1f} s)")

    df = pd.DataFrame(all_rows)[COLUMNS]
    df.to_csv(raw_dir / "local_tuned.csv", index=False, encoding="utf-8")
    meta["finished_utc"] = utc_now_iso()
    meta["rows"] = int(len(df))
    save_json(meta, table_dir / "local_tuned_meta.json")
    print(f"tuned local benchmark written: {raw_dir / 'local_tuned.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()
