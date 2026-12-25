import argparse
import asyncio
import gc
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from src.benchmarks import runtime as rt
from src.utils.common import save_json, set_all_seeds, utc_now_iso

REQUEST_COLUMNS = [
    "run_id",
    "handler_mode",
    "phase",
    "tier",
    "language",
    "level",
    "user",
    "seq",
    "request_id",
    "sentence_id",
    "t_send_ms",
    "latency_ms",
    "status",
    "http_status",
    "server_ms",
    "error",
]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_server(cfg: dict[str, Any], smoke: bool, mode: str, tier2_backend: str, port: int, log_path: Path, config_path: str, extra_args: list[str] | None = None):
    cmd = [
        sys.executable,
        "-m",
        "src.benchmarks.serving_app",
        "--config",
        config_path,
        "--port",
        str(port),
        "--handler-mode",
        mode,
        "--tier2-backend",
        tier2_backend,
    ]
    if smoke:
        cmd.append("--smoke-test")
    if extra_args:
        cmd.extend(extra_args)
    handle = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=rt.child_env(cfg), stdout=handle, stderr=subprocess.STDOUT)
    proc._log_handle = handle
    return proc


def wait_ready(proc, base_url: str, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            r = httpx.get(f"{base_url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not become ready in time")


def stop_server(proc) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)
    handle = getattr(proc, "_log_handle", None)
    if handle is not None:
        handle.close()


async def send_request(client: httpx.AsyncClient, url: str, payload: dict[str, Any], base_ns: int) -> dict[str, Any]:
    status = "ok"
    code = None
    server_ms = None
    error = ""
    body = None
    t0 = time.perf_counter_ns()
    try:
        resp = await client.post(url, json=payload)
        t1 = time.perf_counter_ns()
        code = resp.status_code
        if code != 200:
            status = "http_error"
        else:
            body = resp.json()
            server_ms = body.get("server_ms")
    except httpx.TimeoutException:
        t1 = time.perf_counter_ns()
        status = "timeout"
    except Exception as exc:
        t1 = time.perf_counter_ns()
        status = "exception"
        error = type(exc).__name__
    return {
        "t_send_ms": (t0 - base_ns) / 1e6,
        "latency_ms": (t1 - t0) / 1e6,
        "status": status,
        "http_status": code,
        "server_ms": server_ms,
        "error": error,
        "body": body,
    }


async def user_loop(client, url, plan, user, rpu, meta, base_ns, rows):
    for seq in range(rpu):
        sid, text = plan[user * rpu + seq]
        rid = f"{meta['prefix']}-U{user}-S{seq}"
        result = await send_request(client, url, {"text": text, "request_id": rid}, base_ns)
        result.pop("body")
        result.update(
            {
                "run_id": meta["run_id"],
                "handler_mode": meta["mode"],
                "phase": "concurrency",
                "tier": meta["tier"],
                "language": meta["lang"],
                "level": meta["level"],
                "user": user,
                "seq": seq,
                "request_id": rid,
                "sentence_id": sid,
            }
        )
        rows.append(result)


async def run_level(client, tier, lang, level, rpu, pool, offset, run_id, mode, base_ns):
    plan = [pool[(offset + k) % len(pool)] for k in range(level * rpu)]
    rows: list[dict[str, Any]] = []
    meta = {"run_id": run_id, "mode": mode, "tier": tier, "lang": lang, "level": level, "prefix": f"r{run_id}-{mode}-{tier}-{lang}-L{level}"}
    url = f"/{tier}/{lang}"
    gc.collect()
    gc.disable()
    started = time.perf_counter()
    await asyncio.gather(*[user_loop(client, url, plan, u, rpu, meta, base_ns, rows) for u in range(level)])
    wall = time.perf_counter() - started
    gc.enable()
    return rows, wall


async def run_sequential(client, tier, lang, n, pool, run_id, mode, base_ns):
    rows = []
    url = f"/{tier}/{lang}"
    for k in range(n):
        sid, text = pool[k % len(pool)]
        rid = f"r{run_id}-{mode}-{tier}-{lang}-SEQ-{k}"
        result = await send_request(client, url, {"text": text, "request_id": rid}, base_ns)
        result.pop("body")
        result.update(
            {
                "run_id": run_id,
                "handler_mode": mode,
                "phase": "sequential",
                "tier": tier,
                "language": lang,
                "level": 1,
                "user": 0,
                "seq": k,
                "request_id": rid,
                "sentence_id": sid,
            }
        )
        rows.append(result)
    return rows


async def run_mode(cfg, smoke, mode, run_id, sizes, base_url, endpoints, pools):
    base_ns = time.perf_counter_ns()
    rows: list[dict[str, Any]] = []
    walls: list[dict[str, Any]] = []
    limits = httpx.Limits(max_connections=int(cfg["serving"]["max_connections"]), max_keepalive_connections=int(cfg["serving"]["max_connections"]))
    timeout = httpx.Timeout(float(cfg["serving"]["client_timeout_s"]))
    async with httpx.AsyncClient(base_url=base_url, timeout=timeout, limits=limits) as client:
        for tier, lang in endpoints:
            pool = pools[lang]
            for w in range(sizes["warmup_requests"]):
                await send_request(client, f"/{tier}/{lang}", {"text": pool[w % len(pool)][1], "request_id": f"warmup-r{run_id}-{mode}-{tier}-{lang}-{w}"}, base_ns)
            rows.extend(await run_sequential(client, tier, lang, sizes["sequential_requests"], pool, run_id, mode, base_ns))
            offset = 0
            for level in sizes["levels"]:
                level_rows, wall = await run_level(client, tier, lang, level, sizes["requests_per_user"], pool, offset, run_id, mode, base_ns)
                offset += level * sizes["requests_per_user"]
                rows.extend(level_rows)
                walls.append({"run_id": run_id, "handler_mode": mode, "tier": tier, "language": lang, "level": level, "wall_s": wall})
        log = (await client.get("/admin/log")).json()
        info = (await client.get("/admin/info")).json()
    return rows, walls, log, info


def reconcile(df: pd.DataFrame, log: dict[str, Any], sizes: dict[str, Any], n_endpoints: int) -> dict[str, Any]:
    conc = df[df["phase"] == "concurrency"]
    seq = df[df["phase"] == "sequential"]
    expected_conc = n_endpoints * sum(sizes["levels"]) * sizes["requests_per_user"]
    expected_seq = n_endpoints * sizes["sequential_requests"]
    server_ids = [r[0] for r in log["rows"]]
    server_set = set(server_ids)
    client_ok = set(df.loc[df["status"] == "ok", "request_id"])
    client_all = set(df["request_id"])
    non_warmup_server = {i for i in server_set if not i.startswith("warmup-")}
    counts = df["status"].value_counts().to_dict()
    report = {
        "expected_concurrency_requests": expected_conc,
        "expected_sequential_requests": expected_seq,
        "attempted_concurrency": int(len(conc)),
        "attempted_sequential": int(len(seq)),
        "attempted_total": int(len(df)),
        "status_counts": {k: int(v) for k, v in counts.items()},
        "succeeded": int(counts.get("ok", 0)),
        "failed_http": int(counts.get("http_error", 0)),
        "timed_out": int(counts.get("timeout", 0)),
        "exceptions": int(counts.get("exception", 0)),
        "duplicate_client_ids": int(len(df) - len(client_all)),
        "duplicate_server_ids": int(len(server_ids) - len(server_set)),
        "server_logged_total": int(len(server_ids)),
        "server_logged_non_warmup": int(len(non_warmup_server)),
        "client_ok_missing_on_server": int(len(client_ok - server_set)),
        "server_processed_not_ok_on_client": int(len(non_warmup_server - client_ok)),
        "server_unknown_ids": int(len(non_warmup_server - client_all)),
    }
    violations = []
    if report["attempted_concurrency"] != expected_conc:
        violations.append(f"attempted concurrency requests {report['attempted_concurrency']} != expected {expected_conc}")
    if report["attempted_sequential"] != expected_seq:
        violations.append(f"attempted sequential requests {report['attempted_sequential']} != expected {expected_seq}")
    if report["succeeded"] + report["failed_http"] + report["timed_out"] + report["exceptions"] != report["attempted_total"]:
        violations.append("status counts do not add up to attempted requests")
    if report["duplicate_client_ids"] or report["duplicate_server_ids"]:
        violations.append("duplicate request ids found")
    if report["client_ok_missing_on_server"]:
        violations.append("requests acknowledged by the client are missing from the server log")
    if report["server_unknown_ids"]:
        violations.append("server logged ids the client never sent")
    if report["failed_http"] or report["timed_out"] or report["exceptions"]:
        violations.append("failed, timed-out or errored requests present; inspect status_counts")
    report["violations"] = violations
    report["reconciled"] = not violations
    return report


def level_summary(df: pd.DataFrame, walls: pd.DataFrame) -> pd.DataFrame:
    conc = df[df["phase"] == "concurrency"]
    out = []
    for (mode, tier, lang, level), group in conc.groupby(["handler_mode", "tier", "language", "level"], sort=False):
        ok = group[group["status"] == "ok"]["latency_ms"].to_numpy(dtype=float)
        wall = walls[(walls["handler_mode"] == mode) & (walls["tier"] == tier) & (walls["language"] == lang) & (walls["level"] == level)]["wall_s"].iloc[0]
        row = {
            "run_id": int(group["run_id"].iloc[0]),
            "handler_mode": mode,
            "tier": tier,
            "language": lang,
            "level": int(level),
            "attempted": int(len(group)),
            "succeeded": int(len(ok)),
            "wall_s": float(wall),
            "throughput_rps": float(len(ok) / wall) if wall > 0 else float("nan"),
        }
        if len(ok):
            row.update(
                {
                    "latency_mean_ms": float(np.mean(ok)),
                    "latency_median_ms": float(np.median(ok)),
                    "latency_p95_ms": float(np.percentile(ok, 95)),
                    "latency_p99_ms": float(np.percentile(ok, 99)),
                    "latency_max_ms": float(np.max(ok)),
                }
            )
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--run-id", type=int, default=0)
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--modes", nargs="+", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()

    cfg = rt.load_full_config(args.config)
    smoke = args.smoke_test
    env_state = rt.check_thread_env(cfg, smoke)
    power = rt.enforce_power(smoke, args.allow_battery)
    set_all_seeds(int(cfg["seed"]))
    sizes = rt.http_sizes(cfg, smoke)
    modes = args.modes or list(cfg["serving"]["handler_modes"])
    tier2_backend = cfg["serving"]["tier2_backend"]
    rng = np.random.default_rng(int(cfg["seed"]) * 100 + args.run_id)
    endpoints_all = [(tier, lang) for tier in ("tier1", "tier2") for lang in args.languages]
    pools = {}
    for lang in args.languages:
        sample = rt.load_sample(lang, cfg, smoke, sizes["pool_size"])
        pools[lang] = list(zip(sample["sentence_id"], sample["text"]))

    raw = rt.raw_dir(smoke, "http")
    tables = rt.table_dir(smoke, "http")
    logs = rt.log_dir(smoke)
    meta: dict[str, Any] = {
        "started_utc": utc_now_iso(),
        "run_id": args.run_id,
        "smoke_test": smoke,
        "sizes": sizes,
        "env": env_state,
        "power": power,
        "tier2_backend": tier2_backend,
        "client": {"httpx": httpx.__version__, "timeout_s": cfg["serving"]["client_timeout_s"], "max_connections": cfg["serving"]["max_connections"], "client_on_same_machine": True},
        "config_hashes": rt.config_hashes(args.config),
        "modes": {},
    }
    failed = False
    for mode in modes:
        order = [endpoints_all[i] for i in rng.permutation(len(endpoints_all))]
        port = free_port()
        base_url = f"http://{cfg['serving']['host']}:{port}"
        proc = start_server(cfg, smoke, mode, tier2_backend, port, logs / f"http_server_run{args.run_id}_{mode}.log", args.config)
        try:
            wait_ready(proc, base_url, sizes["startup_timeout_s"])
            rows, walls, log, info = asyncio.run(run_mode(cfg, smoke, mode, args.run_id, sizes, base_url, order, pools))
        finally:
            stop_server(proc)
        df = pd.DataFrame(rows)[REQUEST_COLUMNS]
        report = reconcile(df, log, sizes, len(endpoints_all))
        walls_df = pd.DataFrame(walls)
        summary = level_summary(df, walls_df)
        df.to_csv(raw / f"run{args.run_id}_{mode}_requests.csv", index=False, encoding="utf-8")
        pd.DataFrame(log["rows"], columns=log["columns"]).to_csv(raw / f"run{args.run_id}_{mode}_server_log.csv", index=False, encoding="utf-8")
        summary.to_csv(tables / f"run{args.run_id}_{mode}_levels.csv", index=False, encoding="utf-8")
        save_json({"endpoint_order": order, "server_info": info, "reconciliation": report}, tables / f"run{args.run_id}_{mode}_reconciliation.json")
        meta["modes"][mode] = {"endpoint_order": order, "server_info": info, "reconciliation": report}
        print(
            f"run {args.run_id} {mode}: attempted {report['attempted_concurrency']} concurrency + {report['attempted_sequential']} sequential, "
            f"ok {report['succeeded']}, failed {report['failed_http']}, timeout {report['timed_out']}, exceptions {report['exceptions']}, "
            f"reconciled {report['reconciled']}"
        )
        for v in report["violations"]:
            print(f"FAIL: {v}")
        failed = failed or not report["reconciled"]
    meta["finished_utc"] = utc_now_iso()
    save_json(meta, tables / f"run{args.run_id}_http_meta.json")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
