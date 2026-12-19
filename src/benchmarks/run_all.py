import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.benchmarks import runtime as rt
from src.models.hf_loader import onnx_paths
from src.utils.common import ensure_dir, save_json, utc_now_iso

PHASES = ["capture", "ablation", "local", "http", "hybrid"]
PER_RUN_PHASES = ["local", "http", "hybrid"]


TRACKED_PACKAGES = [
    "torch",
    "transformers",
    "tokenizers",
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "numpy",
    "pandas",
    "scipy",
    "fastapi",
    "uvicorn",
    "httpx",
    "huggingface-hub",
    "fugashi",
    "unidic-lite",
    "ipadic",
    "jieba",
    "kiwipiepy",
]


def interpreter_state() -> dict[str, Any]:
    import importlib.metadata as md

    packages: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = md.version(name)
        except md.PackageNotFoundError:
            packages[name] = None
    return {
        "executable": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "in_venv": sys.prefix != sys.base_prefix,
        "python": sys.version,
        "packages": packages,
    }


def git_state() -> dict[str, Any]:
    state: dict[str, Any] = {"commit": None, "branch": None, "dirty": None, "dirty_files": []}
    try:
        state["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip() or None
        state["branch"] = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip() or None
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=20).stdout
        files = [line for line in status.splitlines() if line.strip() and not line[3:].startswith("results/")]
        state["dirty_files"] = files
        state["dirty"] = bool(files)
    except Exception as exc:
        state["error"] = type(exc).__name__
    return state


def stream(cmd: list[str], env: dict[str, str], log_path: Path) -> tuple[int, float]:
    started = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            text = line.rstrip()
            if text and not text.startswith(("Loading weights", "WARNING:root:Please consider")):
                print(text)
        proc.wait()
    return proc.returncode, time.perf_counter() - started


def missing_models(cfg: dict[str, Any], smoke: bool, languages: list[str]) -> list[str]:
    missing = []
    for lang in languages:
        for path in onnx_paths(lang, cfg, smoke):
            if not Path(path).exists():
                missing.append(str(path))
    return missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--only", nargs="+", choices=PHASES, default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--require-clean-git", action="store_true")
    parser.add_argument("--allow-battery", action="store_true")
    parser.add_argument("--allow-busy", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--allow-system-python", action="store_true")
    parser.add_argument("--cooldown", type=float, default=None)
    args = parser.parse_args()

    cfg = rt.load_full_config(args.config)
    smoke = args.smoke_test
    env = rt.child_env(cfg)
    phases = args.only or PHASES
    runs = args.runs if args.runs is not None else (1 if smoke else int(cfg["repeats"]["independent_runs"]))
    cooldown = args.cooldown if args.cooldown is not None else (0.0 if smoke else float(cfg["run"]["cooldown_seconds"]))
    logs = rt.log_dir(smoke)
    manifest_dir = ensure_dir(rt.results_root(smoke) / "raw")
    interp = interpreter_state()
    if not interp["in_venv"] and not smoke and not args.allow_system_python:
        print("FAIL: this Python is not a virtual environment")
        print(f"  executable: {interp['executable']}")
        print("Activate the project environment first: .\\.venv\\Scripts\\Activate.ps1")
        sys.exit(2)
    git = git_state()
    power = rt.enforce_power(smoke, args.allow_battery)
    if args.require_clean_git and git["dirty"] and not smoke:
        print("FAIL: working tree has uncommitted changes; commit them before the final measurement run")
        for f in git["dirty_files"]:
            print(f"  {f}")
        sys.exit(2)

    manifest: dict[str, Any] = {
        "started_utc": utc_now_iso(),
        "smoke_test": smoke,
        "phases": phases,
        "runs": runs,
        "languages": args.languages,
        "git": git,
        "interpreter": interp,
        "power": power,
        "config_hashes": rt.config_hashes(args.config),
        "thread_env": {k: env[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TOKENIZERS_PARALLELISM", "PYTHONHASHSEED")},
        "steps": [],
    }

    py = sys.executable
    flag = ["--smoke-test"] if smoke else []
    battery = ["--allow-battery"] if args.allow_battery else []
    lang_args = ["--languages", *args.languages]

    missing = missing_models(cfg, smoke, args.languages)
    if missing and smoke:
        print("building smoke ONNX models")
        rc, secs = stream([py, "-m", "src.models.export_onnx", "--smoke-test", "--languages", *args.languages], env, logs / "export_onnx_smoke.log")
        manifest["steps"].append({"name": "export_onnx_smoke", "returncode": rc, "seconds": secs})
        if rc != 0:
            save_json(manifest, manifest_dir / "run_manifest.json")
            sys.exit(rc)
        missing = missing_models(cfg, smoke, args.languages)
    if missing:
        print("FAIL: ONNX models missing:")
        for m in missing:
            print(f"  {m}")
        print("Run: python -m src.models.export_onnx")
        sys.exit(2)

    plan: list[tuple[str, list[str], int | None]] = []
    if "capture" in phases:
        capture = [py, "-m", "src.utils.capture_env", *flag]
        if not smoke:
            capture.append("--require-revisions")
        plan.append(("capture", capture, None))
    if "ablation" in phases:
        plan.append(("ablation", [py, "-m", "src.benchmarks.ablation_bench", *flag, *battery, *lang_args], None))
    for r in range(runs):
        for phase in PER_RUN_PHASES:
            if phase not in phases:
                continue
            module = {"local": "local_bench", "http": "http_bench", "hybrid": "hybrid_bench"}[phase]
            plan.append((phase, [py, "-m", f"src.benchmarks.{module}", "--run-id", str(r), *flag, *battery, *lang_args], r))

    failures = 0
    for index, (phase, cmd, run_id) in enumerate(plan):
        label = phase if run_id is None else f"{phase}_run{run_id}"
        print(f"[{index + 1}/{len(plan)}] {label}")
        idle = None
        if not smoke and not args.allow_busy:
            try:
                idle = rt.idle_check(float(cfg["run"]["idle_cpu_percent_max"]), float(cfg["run"]["idle_check_seconds"]), smoke)
            except RuntimeError as exc:
                print(f"FAIL: {exc}")
                manifest["steps"].append({"name": label, "returncode": None, "error": str(exc)})
                failures += 1
                break
        gpu_before = rt.gpu_snapshot()
        rc, secs = stream(cmd, env, logs / f"{label}.log")
        manifest["steps"].append(
            {
                "name": label,
                "cmd": cmd,
                "returncode": rc,
                "seconds": secs,
                "idle_check": idle,
                "gpu_before": gpu_before,
                "gpu_after": rt.gpu_snapshot(),
                "finished_utc": utc_now_iso(),
            }
        )
        save_json(manifest, manifest_dir / "run_manifest.json")
        if rc != 0:
            failures += 1
            print(f"FAIL: {label} exited with code {rc}; see {logs / (label + '.log')}")
            if not args.keep_going:
                break
        if cooldown > 0 and index < len(plan) - 1 and phase in PER_RUN_PHASES:
            time.sleep(cooldown)

    manifest["finished_utc"] = utc_now_iso()
    manifest["failures"] = failures
    save_json(manifest, manifest_dir / "run_manifest.json")
    print(f"run manifest written to {manifest_dir / 'run_manifest.json'}")
    if failures:
        sys.exit(1)
    print("all steps completed")


if __name__ == "__main__":
    main()
