import argparse
import gc
import time
from typing import Any

import numpy as np
import pandas as pd

from src.benchmarks import runtime as rt
from src.models.hf_loader import load_tokenizer, onnx_paths
from src.utils.common import ensure_dir, save_json, set_all_seeds, utc_now_iso

BACKENDS = ["onnx_int8_cpu", "onnx_fp32_cpu", "torch_cuda_fp32", "torch_cuda_fp16", "ort_cuda_fp32"]
COLUMNS = [
    "run_id",
    "language",
    "family",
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


class OrtCudaTier2:
    def __init__(self, name: str, tokenizer, session, max_length: int) -> None:
        self.name = name
        self.tokenizer = tokenizer
        self.session = session
        self.max_length = max_length

    def run(self, text: str) -> dict[str, float]:
        t0 = time.perf_counter_ns()
        feed = rt.encode_text(self.tokenizer, text, self.max_length)
        t1 = time.perf_counter_ns()
        outputs = self.session.run(rt.OUTPUT_NAMES, feed)
        t2 = time.perf_counter_ns()
        score = rt.rtd_max_probability(outputs[1])
        t3 = time.perf_counter_ns()
        return {
            "tok_ms": (t1 - t0) / 1e6,
            "h2d_ms": 0.0,
            "fwd_ms": (t2 - t1) / 1e6,
            "d2h_ms": 0.0,
            "post_ms": (t3 - t2) / 1e6,
            "n_subwords": int(feed["input_ids"].shape[1]),
            "n_tier1_tokens": 0,
            "rtd_max": score,
        }


def make_ort_cuda_session(path, cfg: dict[str, Any], intra: int):
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        raise RuntimeError(f"CUDAExecutionProvider is not available: {available}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(intra)
    options.inter_op_num_threads = int(cfg["threads"]["ort_inter_op"])
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, cfg["quantization"]["ort_graph_optimization"])
    session = ort.InferenceSession(str(path), sess_options=options, providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA provider was not placed first: {session.get_providers()}")
    return session


def build_half_runner(lang: str, cfg: dict[str, Any], smoke: bool, tokenizer):
    import torch

    base = rt.build_torch_wrapper(lang, cfg, smoke, "cuda")

    class HalfWrapper(torch.nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner.half()

        def forward(self, input_ids, attention_mask, token_type_ids):
            hidden, logits = self.inner(input_ids, attention_mask, token_type_ids)
            return hidden.float(), logits.float()

    wrapper = HalfWrapper(base).eval().to("cuda")
    return rt.TorchTier2("torch_cuda_fp16", tokenizer, wrapper, "cuda", int(cfg["max_length"]))


def make_runner(family: str, lang: str, threads: int, cfg: dict[str, Any], smoke: bool, tokenizer):
    max_length = int(cfg["max_length"])
    fp32_path, int8_path = onnx_paths(lang, cfg, smoke)
    if family == "torch_cuda_fp32":
        import torch

        torch.set_num_threads(int(threads))
        return rt.build_tier2(family, lang, cfg, smoke, tokenizer)
    if family == "torch_cuda_fp16":
        import torch

        torch.set_num_threads(int(threads))
        return build_half_runner(lang, cfg, smoke, tokenizer)
    if family == "ort_cuda_fp32":
        return OrtCudaTier2(family, tokenizer, make_ort_cuda_session(fp32_path, cfg, threads), max_length)
    path = int8_path if family == "onnx_int8_cpu" else fp32_path
    return rt.OrtTier2(family, tokenizer, rt.make_ort_session(path, cfg, intra=int(threads)), max_length)


def release(family: str) -> None:
    gc.collect()
    if family.startswith(("torch_cuda", "ort_cuda")):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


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


def parity(lang: str, texts: list[str], cfg: dict[str, Any], smoke: bool, tokenizer, threads: int) -> dict[str, float]:
    reference = make_runner("torch_cuda_fp32", lang, threads, cfg, smoke, tokenizer)
    ref_scores = np.array([reference.run(t)["rtd_max"] for t in texts], dtype=float)
    del reference
    release("torch_cuda_fp32")
    out = {}
    for family in ("torch_cuda_fp16", "ort_cuda_fp32", "onnx_fp32_cpu", "onnx_int8_cpu"):
        runner = make_runner(family, lang, threads, cfg, smoke, tokenizer)
        scores = np.array([runner.run(t)["rtd_max"] for t in texts], dtype=float)
        out[family] = {
            "max_abs_score_diff": float(np.max(np.abs(scores - ref_scores))),
            "mean_abs_score_diff": float(np.mean(np.abs(scores - ref_scores))),
            "flag_agreement": float(np.mean((scores >= 0.5) == (ref_scores >= 0.5))),
        }
        del runner
        release(family)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--parity-sentences", type=int, default=100)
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
    runs = 1 if smoke else args.runs
    raw_dir = ensure_dir(rt.results_root(smoke) / "raw" / "local_gpu")
    table_dir = ensure_dir(rt.results_root(smoke) / "tables" / "local_gpu")

    import onnxruntime as ort

    meta: dict[str, Any] = {
        "started_utc": utc_now_iso(),
        "smoke_test": smoke,
        "env": env_state,
        "power": power,
        "torch": torch_state,
        "onnxruntime": ort.__version__,
        "onnxruntime_providers_available": ort.get_available_providers(),
        "threads": args.threads,
        "runs": runs,
        "backends": BACKENDS,
        "timing_note": "ort_cuda_fp32 performs host-to-device and device-to-host copies inside session.run, so its h2d_ms and d2h_ms are zero and the copies are part of fwd_ms; torch_cuda_fp16 casts outputs to float32 on the device inside the forward pass",
        "parity": {},
    }

    all_rows: list[dict[str, Any]] = []
    tokenizers = {lang: load_tokenizer(lang, cfg, smoke) for lang in args.languages}
    for lang in args.languages:
        sample = rt.load_sample(lang, cfg, smoke, sizes["sample_size"])
        n_parity = 8 if smoke else args.parity_sentences
        meta["parity"][lang] = parity(lang, sample["text"].tolist()[:n_parity], cfg, smoke, tokenizers[lang], args.threads)
        print("parity", lang, meta["parity"][lang])

    for run_id in range(runs):
        for lang_index, lang in enumerate(args.languages):
            sample = rt.load_sample(lang, cfg, smoke, sizes["sample_size"])
            rng = np.random.default_rng(int(cfg["seed"]) * 1000 + run_id * 10 + lang_index + 900)
            perm = rng.permutation(len(sample))
            texts = sample["text"].to_numpy()[perm].tolist()
            ids = sample["sentence_id"].to_numpy()[perm].tolist()
            order = [BACKENDS[i] for i in rng.permutation(len(BACKENDS))]
            for position, family in enumerate(order):
                runner = make_runner(family, lang, args.threads, cfg, smoke, tokenizers[lang])
                started = time.perf_counter()
                measured = time_runner(runner, texts, warmup)
                elapsed = time.perf_counter() - started
                del runner
                release(family)
                for i, row in enumerate(measured):
                    row.update({"run_id": run_id, "language": lang, "family": family, "position": position, "iteration": i, "sentence_id": ids[i]})
                    all_rows.append(row)
                print(f"run {run_id} {lang} {family}: median {np.median([r['total_ms'] for r in measured]):.3f} ms ({elapsed:.1f} s)")

    df = pd.DataFrame(all_rows)[COLUMNS]
    df.to_csv(raw_dir / "local_gpu.csv", index=False, encoding="utf-8")
    meta["finished_utc"] = utc_now_iso()
    meta["rows"] = int(len(df))
    save_json(meta, table_dir / "local_gpu_meta.json")
    print(f"optimized GPU baseline benchmark written: {raw_dir / 'local_gpu.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()
