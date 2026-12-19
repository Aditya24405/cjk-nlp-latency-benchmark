import argparse
import importlib.metadata
import os
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from src.utils.common import load_json, save_json, sha256_file, utc_now_iso

TRACKED_PACKAGES = [
    "torch",
    "transformers",
    "tokenizers",
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "fastapi",
    "uvicorn",
    "httpx",
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "pyarrow",
    "psutil",
    "nvidia-ml-py",
    "py-cpuinfo",
    "matplotlib",
    "datasets",
    "huggingface-hub",
    "fugashi",
    "unidic-lite",
    "jieba",
    "kiwipiepy",
]

THREAD_ENV_VARS = [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_WAIT_POLICY",
    "KMP_AFFINITY",
    "KMP_BLOCKTIME",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_LAUNCH_BLOCKING",
    "PYTHONHASHSEED",
    "TOKENIZERS_PARALLELISM",
]


def run_cmd(args: list[str], timeout: int = 20) -> str:
    try:
        out = subprocess.check_output(args, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return out.strip()
    except Exception as exc:
        return f"UNAVAILABLE: {type(exc).__name__}: {exc}"


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "NOT_INSTALLED"
    return versions


def os_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "python_implementation": platform.python_implementation(),
    }
    if platform.system() == "Windows":
        info["windows_ver"] = run_cmd(["cmd", "/c", "ver"])
        info["windows_power_scheme"] = run_cmd(["powercfg", "/getactivescheme"])
    else:
        info["uname"] = run_cmd(["uname", "-a"])
    return info


def cpu_info() -> dict[str, Any]:
    data: dict[str, Any] = {"processor": platform.processor()}
    try:
        import psutil

        data["physical_cores"] = psutil.cpu_count(logical=False)
        data["logical_cores"] = psutil.cpu_count(logical=True)
        data["ram_total_gb"] = round(psutil.virtual_memory().total / (1 << 30), 2)
        freq = psutil.cpu_freq()
        if freq:
            data["freq_current_mhz"] = freq.current
            data["freq_min_mhz"] = freq.min
            data["freq_max_mhz"] = freq.max
        data["battery"] = None
        battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
        if battery is not None:
            data["battery"] = {"percent": battery.percent, "power_plugged": battery.power_plugged}
    except Exception as exc:
        data["psutil_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import cpuinfo

        ci = cpuinfo.get_cpu_info()
        flags = sorted(ci.get("flags", []))
        data["brand_raw"] = ci.get("brand_raw")
        data["hz_advertised"] = ci.get("hz_advertised_friendly")
        data["isa_flags_relevant"] = [f for f in flags if any(k in f.lower() for k in ("avx", "vnni", "fma", "sse4", "amx", "f16c"))]
        data["avx_vnni_flag_present"] = any("vnni" in f.lower() for f in flags)
        data["avx512_flag_present"] = any(f.lower().startswith("avx512") for f in flags)
    except Exception as exc:
        data["cpuinfo_error"] = f"{type(exc).__name__}: {exc}"
    return data


def gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"torch_cuda_available": False}
    try:
        import torch

        info["torch_cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        info["torch_import_error"] = f"{type(exc).__name__}: {exc}"
    info["nvidia_smi"] = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,pstate,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,power.draw,power.limit,memory.total",
            "--format=csv,noheader",
        ]
    )
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        info["nvml_device_name"] = name.decode() if isinstance(name, bytes) else name
        driver = pynvml.nvmlSystemGetDriverVersion()
        info["nvml_driver_version"] = driver.decode() if isinstance(driver, bytes) else driver
        pynvml.nvmlShutdown()
    except Exception as exc:
        info["nvml_error"] = f"{type(exc).__name__}: {exc}"
    return info


def torch_info() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"installed": False}
    info: dict[str, Any] = {
        "installed": True,
        "version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cudnn_version": torch.backends.cudnn.version(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "default_dtype": str(torch.get_default_dtype()),
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "autocast_cuda_enabled": bool(torch.is_autocast_enabled()),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = props.name
        info["compute_capability"] = f"{props.major}.{props.minor}"
        info["total_memory_gb"] = round(props.total_memory / (1 << 30), 2)
        info["multi_processor_count"] = props.multi_processor_count
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    return info


def ort_info() -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except ImportError:
        return {"installed": False}
    info: dict[str, Any] = {
        "installed": True,
        "version": ort.__version__,
        "device": ort.get_device(),
        "available_providers": ort.get_available_providers(),
    }
    if hasattr(ort, "get_build_info"):
        info["build_info"] = ort.get_build_info()
    return info


def process_info() -> dict[str, Any]:
    info: dict[str, Any] = {"pid": os.getpid(), "cpu_count_os": os.cpu_count()}
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        if hasattr(proc, "cpu_affinity"):
            info["cpu_affinity"] = proc.cpu_affinity()
        info["nice"] = proc.nice()
    except Exception as exc:
        info["psutil_error"] = f"{type(exc).__name__}: {exc}"
    info["env_vars"] = {k: os.environ.get(k) for k in THREAD_ENV_VARS}
    return info


def onnx_graph_summary(path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
    }
    if not path.exists():
        return summary
    summary["size_bytes"] = path.stat().st_size
    summary["size_mb"] = round(path.stat().st_size / (1 << 20), 3)
    summary["sha256"] = sha256_file(path)
    try:
        import onnx

        model = onnx.load(str(path), load_external_data=False)
        counts = Counter(node.op_type for node in model.graph.node)
        summary["opset_imports"] = {imp.domain or "ai.onnx": imp.version for imp in model.opset_import}
        summary["node_count"] = len(model.graph.node)
        summary["op_type_counts"] = dict(sorted(counts.items()))
        quant_ops = ["MatMulInteger", "DynamicQuantizeLinear", "QLinearMatMul", "QuantizeLinear", "DequantizeLinear", "ConvInteger", "QLinearConv", "DynamicQuantizeLSTM"]
        summary["quantized_op_counts"] = {k: counts[k] for k in quant_ops if counts.get(k)}
        summary["int8_initializer_count"] = sum(1 for t in model.graph.initializer if t.data_type == onnx.TensorProto.INT8)
        summary["uint8_initializer_count"] = sum(1 for t in model.graph.initializer if t.data_type == onnx.TensorProto.UINT8)
        summary["input_names"] = [i.name for i in model.graph.input]
        summary["output_names"] = [o.name for o in model.graph.output]
    except Exception as exc:
        summary["onnx_parse_error"] = f"{type(exc).__name__}: {exc}"
    return summary


def hf_revisions(cfg: dict[str, Any], offline: bool) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for lang, meta in cfg["languages"].items():
        entry: dict[str, Any] = {"hf_id": meta["hf_id"], "pinned_revision": meta.get("revision")}
        if offline:
            entry["resolved_sha"] = None
            entry["status"] = "SKIPPED_OFFLINE"
        else:
            try:
                from huggingface_hub import HfApi

                info = HfApi().model_info(meta["hf_id"], revision=meta.get("revision"))
                entry["resolved_sha"] = info.sha
                entry["last_modified"] = str(info.last_modified)
                entry["status"] = "RESOLVED"
            except Exception as exc:
                entry["resolved_sha"] = None
                entry["status"] = f"FAILED: {type(exc).__name__}: {exc}"
        result[lang] = entry
    return result


def experiment_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": cfg["seed"],
        "max_length": cfg["max_length"],
        "batch_size": cfg["batch_size"],
        "warmup": cfg["warmup"],
        "repeats": cfg["repeats"],
        "threads": cfg["threads"],
        "precision_declared": cfg["precision"],
        "quantization_declared": cfg["quantization"],
        "concurrency": cfg["concurrency"],
        "hybrid": cfg["hybrid"],
        "corpus": cfg["corpus"],
    }


def git_info() -> dict[str, Any]:
    return {
        "commit": run_cmd(["git", "rev-parse", "HEAD"]),
        "branch": run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty_files": run_cmd(["git", "status", "--short"]),
    }


def check_consistency(manifest: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    declared = cfg["threads"]
    torch_section = manifest["torch"]
    if torch_section.get("installed"):
        if torch_section["num_threads"] != declared["torch_intra_op"]:
            warnings.append(
                f"torch.get_num_threads()={torch_section['num_threads']} differs from configured torch_intra_op={declared['torch_intra_op']}; "
                "benchmark scripts must call torch.set_num_threads explicitly"
            )
        if torch_section["tf32_matmul_allowed"] != cfg["precision"]["tf32_matmul"]:
            warnings.append(
                f"TF32 matmul is {torch_section['tf32_matmul_allowed']} but config declares {cfg['precision']['tf32_matmul']}"
            )
        if cfg["precision"]["tf32_cudnn"] is not None and torch_section["tf32_cudnn_allowed"] != cfg["precision"]["tf32_cudnn"]:
            warnings.append(
                f"TF32 cuDNN is {torch_section['tf32_cudnn_allowed']} but config declares {cfg['precision']['tf32_cudnn']}"
            )
        if not torch_section["cuda_available"]:
            warnings.append("torch.cuda.is_available() is False; CUDA baselines cannot run")
    else:
        warnings.append("PyTorch is not installed in this environment")
    if manifest["onnxruntime"].get("installed"):
        providers = manifest["onnxruntime"]["available_providers"]
        if "CPUExecutionProvider" not in providers:
            warnings.append("CPUExecutionProvider is not available")
    else:
        warnings.append("ONNX Runtime is not installed in this environment")
    battery = manifest["cpu"].get("battery")
    if battery and battery.get("power_plugged") is False:
        warnings.append("machine is running on battery; plug in the original charger before benchmarking")
    if manifest["cpu"].get("logical_cores") and declared["ort_intra_op"] > manifest["cpu"]["logical_cores"]:
        warnings.append("configured ORT intra-op threads exceed logical core count")
    for lang, meta in manifest["hf_model_revisions"].items():
        if meta["status"].startswith("FAILED"):
            warnings.append(f"Hugging Face revision lookup failed for {lang}")
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--out", default="results/env_manifest.json")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--require-revisions", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = load_json(args.config)
    offline = args.offline or args.smoke_test
    out_path = Path("results/smoke/env_manifest.json") if args.smoke_test and args.out == "results/env_manifest.json" else Path(args.out)

    manifest: dict[str, Any] = {
        "captured_at_utc": utc_now_iso(),
        "smoke_test": bool(args.smoke_test),
        "config_path": args.config,
        "config_sha256": sha256_file(args.config),
        "os": os_info(),
        "cpu": cpu_info(),
        "gpu": gpu_info(),
        "torch": torch_info(),
        "onnxruntime": ort_info(),
        "packages": package_versions(),
        "process": process_info(),
        "git": git_info(),
        "experiment_settings": experiment_settings(cfg),
        "hf_model_revisions": hf_revisions(cfg, offline),
        "onnx_models": {
            lang: {
                "fp32": onnx_graph_summary(Path(meta["onnx_fp32_path"])),
                "int8": onnx_graph_summary(Path(meta["onnx_int8_path"])),
            }
            for lang, meta in cfg["languages"].items()
        },
    }
    manifest["warnings"] = check_consistency(manifest, cfg)
    save_json(manifest, out_path)
    print(f"environment manifest written to {out_path}")
    for w in manifest["warnings"]:
        print(f"WARNING: {w}")
    if args.require_revisions:
        unresolved = [l for l, m in manifest["hf_model_revisions"].items() if m["resolved_sha"] is None]
        if unresolved:
            print(f"ERROR: unresolved Hugging Face revisions for {unresolved}")
            sys.exit(2)


if __name__ == "__main__":
    main()
