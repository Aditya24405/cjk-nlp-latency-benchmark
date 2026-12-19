import contextlib
import copy
import gc
import math
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.corpus_audit import build_tier1
from src.models.hf_loader import load_discriminator, onnx_paths
from src.utils.common import describe, ensure_dir, load_corpus, load_json, sha256_file, utc_now_iso

INPUT_NAMES = ["input_ids", "attention_mask", "token_type_ids"]
OUTPUT_NAMES = ["last_hidden_state", "rtd_logits"]
COMPONENTS = ["tok_ms", "h2d_ms", "fwd_ms", "d2h_ms", "post_ms", "total_ms"]
TIER2_BACKENDS = ["torch_cuda_fp32", "torch_cpu_fp32", "onnx_fp32_cpu", "onnx_int8_cpu"]


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def phases_path(config_path: str | Path) -> Path:
    return Path(config_path).with_name("phases_config.json")


def load_full_config(config_path: str | Path = "config/benchmark_config.json") -> dict[str, Any]:
    cfg = load_json(config_path)
    extra = phases_path(config_path)
    if extra.exists():
        cfg = deep_merge(cfg, load_json(extra))
    return cfg


def config_hashes(config_path: str | Path = "config/benchmark_config.json") -> dict[str, str | None]:
    extra = phases_path(config_path)
    return {
        "benchmark_config_sha256": sha256_file(config_path),
        "phases_config_sha256": sha256_file(extra) if extra.exists() else None,
    }


def results_root(smoke: bool) -> Path:
    return Path("results/smoke") if smoke else Path("results")


def raw_dir(smoke: bool, phase: str) -> Path:
    return ensure_dir(results_root(smoke) / "raw" / phase)


def table_dir(smoke: bool, phase: str) -> Path:
    return ensure_dir(results_root(smoke) / "tables" / phase)


def log_dir(smoke: bool) -> Path:
    return ensure_dir(results_root(smoke) / "logs")


def child_env(cfg: dict[str, Any], base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    n = str(int(cfg["threads"]["omp_num_threads"]))
    env.update(
        {
            "OMP_NUM_THREADS": n,
            "MKL_NUM_THREADS": n,
            "OPENBLAS_NUM_THREADS": n,
            "NUMEXPR_NUM_THREADS": n,
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONHASHSEED": str(cfg["seed"]),
            "PYTHONUTF8": "1",
        }
    )
    return env


def check_thread_env(cfg: dict[str, Any], smoke: bool) -> dict[str, str | None]:
    want = str(int(cfg["threads"]["omp_num_threads"]))
    state = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TOKENIZERS_PARALLELISM", "PYTHONHASHSEED")}
    if state["OMP_NUM_THREADS"] != want and not smoke:
        raise RuntimeError(
            f"OMP_NUM_THREADS is {state['OMP_NUM_THREADS']!r}, config requires {want!r}. "
            "Start through src.benchmarks.run_all or set the variable before launching Python."
        )
    return state


def power_state() -> dict[str, Any]:
    info: dict[str, Any] = {"plugged": None, "scheme": None}
    try:
        import psutil

        battery = psutil.sensors_battery()
        info["plugged"] = None if battery is None else bool(battery.power_plugged)
    except Exception:
        pass
    if platform.system() == "Windows":
        try:
            out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10)
            info["scheme"] = out.stdout.strip()
        except Exception:
            pass
    return info


def enforce_power(smoke: bool, allow_battery: bool) -> dict[str, Any]:
    state = power_state()
    problems = []
    if state["plugged"] is False and not allow_battery:
        problems.append("machine is running on battery")
    if "power saver" in (state["scheme"] or "").lower():
        problems.append("Windows power scheme is Power saver")
    if problems and not smoke:
        raise RuntimeError("; ".join(problems))
    state["problems"] = problems
    return state


def idle_check(max_percent: float, seconds: float, smoke: bool) -> dict[str, Any]:
    import psutil

    usage = float(psutil.cpu_percent(interval=seconds))
    if usage > max_percent and not smoke:
        raise RuntimeError(f"background CPU load is {usage:.1f}% (limit {max_percent}%). Close other applications and retry.")
    return {"cpu_percent": usage, "limit": max_percent}


def gpu_snapshot() -> dict[str, Any]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,pstate,power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return {"t_utc": utc_now_iso(), "raw": out.stdout.strip()}
    except Exception as exc:
        return {"t_utc": utc_now_iso(), "error": type(exc).__name__}


@contextlib.contextmanager
def gc_paused():
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def load_sample(lang: str, cfg: dict[str, Any], smoke: bool, size: int | None = None) -> pd.DataFrame:
    meta = cfg["languages"][lang]
    column = cfg["corpus"]["text_column"]
    df = load_corpus(meta["corpus_path"], column, 400 if smoke else None)
    rng = np.random.default_rng(int(cfg["corpus"]["sampling_seed"]))
    k = size if size is not None else int(cfg["local"]["sample_size"])
    order = rng.permutation(len(df))[: min(k, len(df))]
    out = df.iloc[order].reset_index(drop=True)
    return pd.DataFrame({"sentence_id": out["sentence_id"].astype(str), "text": out[column].astype(str)})


def local_sizes(cfg: dict[str, Any], smoke: bool) -> dict[str, int]:
    if smoke:
        return {"sample_size": int(cfg["local"]["smoke_sample_size"]), "warmup": int(cfg["local"]["smoke_warmup"]), "runs": 1}
    return {"sample_size": int(cfg["local"]["sample_size"]), "warmup": int(cfg["warmup"]["local_iterations"]), "runs": int(cfg["repeats"]["independent_runs"])}


def http_sizes(cfg: dict[str, Any], smoke: bool) -> dict[str, Any]:
    serving = cfg["serving"]
    conc = cfg["concurrency"]
    out = {
        "levels": list(conc["levels"]),
        "requests_per_user": int(conc["requests_per_user"]),
        "sequential_requests": int(serving["sequential_requests"]),
        "pool_size": int(serving["pool_size"]),
        "startup_timeout_s": float(serving["startup_timeout_s"]),
        "runs": int(cfg["repeats"]["independent_runs"]),
        "warmup_requests": int(cfg["warmup"]["http_requests_per_run"]),
    }
    if smoke:
        out.update(serving["smoke"])
        out["runs"] = 1
    return out


def hybrid_sizes(cfg: dict[str, Any], smoke: bool) -> dict[str, Any]:
    policy = cfg["hybrid_policy"]
    out = {
        "escalation_levels": list(cfg["hybrid"]["escalation_levels"]),
        "requests_per_level": int(cfg["hybrid"]["requests_per_level"]),
        "concurrency_levels": list(policy["concurrency_levels"]),
        "natural_requests": int(policy["natural_requests"]),
        "length_trigger_percentile": float(policy["length_trigger_percentile"]),
        "handler_mode": policy["handler_mode"],
        "pool_size": int(cfg["serving"]["pool_size"]),
        "startup_timeout_s": float(cfg["serving"]["startup_timeout_s"]),
        "runs": int(cfg["repeats"]["independent_runs"]),
        "warmup_requests": int(cfg["warmup"]["http_requests_per_run"]),
    }
    if smoke:
        out.update(policy["smoke"])
        out["pool_size"] = int(cfg["serving"]["smoke"]["pool_size"])
        out["startup_timeout_s"] = float(cfg["serving"]["smoke"]["startup_timeout_s"])
        out["runs"] = 1
    return out


def ablation_sizes(cfg: dict[str, Any], smoke: bool) -> dict[str, Any]:
    out = {k: v for k, v in cfg["ablation"].items() if k != "smoke"}
    if smoke:
        out.update(cfg["ablation"]["smoke"])
    return out


def configure_torch(cfg: dict[str, Any]) -> dict[str, Any]:
    import torch

    torch.set_num_threads(int(cfg["threads"]["torch_intra_op"]))
    inter_error = None
    try:
        torch.set_num_interop_threads(int(cfg["threads"]["torch_inter_op"]))
    except RuntimeError as exc:
        inter_error = str(exc)
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg["precision"]["tf32_matmul"])
    if cfg["precision"]["tf32_cudnn"] is not None:
        torch.backends.cudnn.allow_tf32 = bool(cfg["precision"]["tf32_cudnn"])
    torch.backends.cudnn.benchmark = False
    return {
        "intra_threads": torch.get_num_threads(),
        "inter_threads": torch.get_num_interop_threads(),
        "inter_error": inter_error,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def make_ort_session(path: str | Path, cfg: dict[str, Any], intra: int | None = None, inter: int | None = None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = int(cfg["threads"]["ort_intra_op"] if intra is None else intra)
    options.inter_op_num_threads = int(cfg["threads"]["ort_inter_op"] if inter is None else inter)
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, cfg["quantization"]["ort_graph_optimization"])
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def encode_text(tokenizer, text: str, max_length: int) -> dict[str, np.ndarray]:
    enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="np")
    ids = enc["input_ids"].astype(np.int64)
    mask = enc["attention_mask"].astype(np.int64) if "attention_mask" in enc else np.ones_like(ids)
    types = enc["token_type_ids"].astype(np.int64) if "token_type_ids" in enc else np.zeros_like(ids)
    return {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}


def rtd_max_probability(logits: np.ndarray) -> float:
    inner = logits[0, 1:-1] if logits.shape[1] > 2 else logits[0]
    x = np.clip(inner.astype(np.float64), -50.0, 50.0)
    return float(np.max(1.0 / (1.0 + np.exp(-x))))


def count_nonblank(tokens: list[str]) -> int:
    return sum(1 for t in tokens if t.strip())


class Tier1Runner:
    def __init__(self, name: str) -> None:
        self.name = name
        self.parse = build_tier1(name)

    def run(self, text: str) -> dict[str, float]:
        t0 = time.perf_counter_ns()
        tokens = self.parse(text)
        t1 = time.perf_counter_ns()
        return {
            "tok_ms": (t1 - t0) / 1e6,
            "h2d_ms": 0.0,
            "fwd_ms": 0.0,
            "d2h_ms": 0.0,
            "post_ms": 0.0,
            "n_subwords": 0,
            "n_tier1_tokens": count_nonblank(tokens),
            "rtd_max": float("nan"),
        }


class OrtTier2:
    def __init__(self, name: str, tokenizer, session, max_length: int) -> None:
        self.name = name
        self.tokenizer = tokenizer
        self.session = session
        self.max_length = max_length

    def run(self, text: str) -> dict[str, float]:
        t0 = time.perf_counter_ns()
        feed = encode_text(self.tokenizer, text, self.max_length)
        t1 = time.perf_counter_ns()
        outputs = self.session.run(OUTPUT_NAMES, feed)
        t2 = time.perf_counter_ns()
        score = rtd_max_probability(outputs[1])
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


class TorchTier2:
    def __init__(self, name: str, tokenizer, wrapper, device: str, max_length: int) -> None:
        import torch

        self.torch = torch
        self.name = name
        self.tokenizer = tokenizer
        self.wrapper = wrapper
        self.device = device
        self.cuda = device.startswith("cuda")
        self.max_length = max_length

    def run(self, text: str) -> dict[str, float]:
        torch = self.torch
        with torch.inference_mode():
            if self.cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            feed = encode_text(self.tokenizer, text, self.max_length)
            t1 = time.perf_counter_ns()
            tensors = [torch.from_numpy(feed[n]).to(self.device) for n in INPUT_NAMES]
            if self.cuda:
                torch.cuda.synchronize()
            t2 = time.perf_counter_ns()
            hidden, logits = self.wrapper(*tensors)
            if self.cuda:
                torch.cuda.synchronize()
            t3 = time.perf_counter_ns()
            hidden_np = hidden.cpu().numpy()
            logits_np = logits.cpu().numpy()
            t4 = time.perf_counter_ns()
            score = rtd_max_probability(logits_np)
            t5 = time.perf_counter_ns()
        del hidden_np
        return {
            "tok_ms": (t1 - t0) / 1e6,
            "h2d_ms": (t2 - t1) / 1e6,
            "fwd_ms": (t3 - t2) / 1e6,
            "d2h_ms": (t4 - t3) / 1e6,
            "post_ms": (t5 - t4) / 1e6,
            "n_subwords": int(feed["input_ids"].shape[1]),
            "n_tier1_tokens": 0,
            "rtd_max": score,
        }


def build_torch_wrapper(lang: str, cfg: dict[str, Any], smoke: bool, device: str):
    import torch

    model = load_discriminator(lang, cfg, smoke)

    class Wrapper(torch.nn.Module):
        def __init__(self, base) -> None:
            super().__init__()
            self.electra = base.electra
            self.head = base.discriminator_predictions

        def forward(self, input_ids, attention_mask, token_type_ids):
            hidden = self.electra(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)[0]
            return hidden, self.head(hidden)

    wrapper = Wrapper(model).eval().to(device)
    return wrapper


def build_tier2(backend: str, lang: str, cfg: dict[str, Any], smoke: bool, tokenizer):
    max_length = int(cfg["max_length"])
    if backend == "torch_cuda_fp32":
        return TorchTier2(backend, tokenizer, build_torch_wrapper(lang, cfg, smoke, "cuda"), "cuda", max_length)
    if backend == "torch_cpu_fp32":
        return TorchTier2(backend, tokenizer, build_torch_wrapper(lang, cfg, smoke, "cpu"), "cpu", max_length)
    fp32_path, int8_path = onnx_paths(lang, cfg, smoke)
    if backend == "onnx_fp32_cpu":
        return OrtTier2(backend, tokenizer, make_ort_session(fp32_path, cfg), max_length)
    if backend == "onnx_int8_cpu":
        return OrtTier2(backend, tokenizer, make_ort_session(int8_path, cfg), max_length)
    raise ValueError(f"unknown tier-2 backend: {backend}")


def total_ms(row: dict[str, float]) -> float:
    return row["tok_ms"] + row["h2d_ms"] + row["fwd_ms"] + row["d2h_ms"] + row["post_ms"]


def summarize_frame(df: pd.DataFrame, keys: list[str], columns: list[str]) -> pd.DataFrame:
    rows = []
    for key_values, group in df.groupby(keys, sort=False):
        if not isinstance(key_values, tuple):
            key_values = (key_values,)
        row = dict(zip(keys, key_values))
        row["n"] = int(len(group))
        for col in columns:
            stats = describe(group[col].to_numpy(dtype=float), col)
            row.update({k: v for k, v in stats.items() if not k.endswith("_n")})
        rows.append(row)
    return pd.DataFrame(rows)


def finite_or_none(value: float) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else value
