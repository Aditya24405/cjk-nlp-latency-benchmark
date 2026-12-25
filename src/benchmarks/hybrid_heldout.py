import argparse
import asyncio
import sys
import zlib

import httpx
import numpy as np
import pandas as pd

from src.benchmarks import runtime as rt
from src.benchmarks.http_bench import free_port, start_server, stop_server, wait_ready
from src.benchmarks.hybrid_bench import ROW_COLUMNS, run_cell, trigger_summary
from src.utils.common import save_json, set_all_seeds, utc_now_iso


def split_pool(pool, n_eval):
    return pool[:n_eval], pool[n_eval:]


def request_order(lang, run_id, seed, n):
    rng = np.random.default_rng(seed * 6007 + run_id * 130363 + zlib.crc32(f"heldout-{lang}".encode()))
    return [int(i) for i in rng.permutation(n)]


async def run_languages(cfg, sizes, run_id, base_url, languages, eval_pools, rng):
    base_ns = __import__("time").perf_counter_ns()
    seed = int(cfg["seed"])
    rows = []
    walls = []
    limits = httpx.Limits(max_connections=int(cfg["serving"]["max_connections"]), max_keepalive_connections=int(cfg["serving"]["max_connections"]))
    timeout = httpx.Timeout(float(cfg["serving"]["client_timeout_s"]))
    from src.benchmarks.http_bench import send_request

    async with httpx.AsyncClient(base_url=base_url, timeout=timeout, limits=limits) as client:
        for lang in [languages[i] for i in rng.permutation(len(languages))]:
            pool = eval_pools[lang]
            for w in range(sizes["warmup_requests"]):
                text = pool[w % len(pool)][1]
                await send_request(client, f"/hybrid/{lang}", {"text": text, "request_id": f"warmup-h{run_id}-{lang}-{w}", "escalate": True}, base_ns)
                await send_request(client, f"/hybrid/{lang}", {"text": text, "request_id": f"warmup-h{run_id}-{lang}-n{w}", "escalate": False}, base_ns)
            order = request_order(lang, run_id, seed, len(pool))
            shuffled = [pool[i] for i in order]
            cell_rows, wall = await run_cell(client, lang, "natural", None, 1, [None] * len(shuffled), shuffled, run_id, base_ns)
            rows.extend(cell_rows)
            walls.append({"language": lang, "cell": "natural", "wall_s": wall})
        info = (await client.get("/admin/info")).json()
        log = (await client.get("/admin/log")).json()
    return rows, walls, info, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--run-id", type=int, default=0)
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()

    cfg = rt.load_full_config(args.config)
    smoke = args.smoke_test
    env_state = rt.check_thread_env(cfg, smoke)
    power = rt.enforce_power(smoke, args.allow_battery)
    set_all_seeds(int(cfg["seed"]))
    sizes = rt.hybrid_sizes(cfg, smoke)
    tier2_backend = cfg["serving"]["tier2_backend"]
    rng = np.random.default_rng(int(cfg["seed"]) * 100 + 50 + args.run_id)
    n_eval = sizes["natural_requests"]
    eval_pools = {}
    calib_ids = {}
    for lang in args.languages:
        sample = rt.load_sample(lang, cfg, smoke, sizes["pool_size"])
        pool = list(zip(sample["sentence_id"], sample["text"]))
        ev, cal = split_pool(pool, n_eval)
        if not ev or not cal:
            print(f"FAIL: pool of {len(pool)} cannot be split at {n_eval}")
            sys.exit(1)
        if {i for i, _ in ev} & {i for i, _ in cal}:
            print("FAIL: evaluation and calibration sentences overlap")
            sys.exit(1)
        eval_pools[lang] = ev
        calib_ids[lang] = len(cal)

    raw = rt.raw_dir(smoke, "hybrid_heldout")
    tables = rt.table_dir(smoke, "hybrid_heldout")
    logs = rt.log_dir(smoke)
    port = free_port()
    base_url = f"http://{cfg['serving']['host']}:{port}"
    extra = ["--calibration-slice", f"{n_eval}:{sizes['pool_size']}", "--languages", *args.languages]
    proc = start_server(cfg, smoke, sizes["handler_mode"], tier2_backend, port, logs / f"hybrid_heldout_server_run{args.run_id}.log", args.config, extra)
    try:
        wait_ready(proc, base_url, sizes["startup_timeout_s"])
        rows, walls, info, log = asyncio.run(run_languages(cfg, sizes, args.run_id, base_url, args.languages, eval_pools, rng))
    finally:
        stop_server(proc)

    df = pd.DataFrame(rows)[ROW_COLUMNS]
    expected = len(args.languages) * n_eval
    ok = df[df["status"] == "ok"]
    violations = []
    if len(df) != expected:
        violations.append(f"attempted {len(df)} != expected {expected}")
    if len(ok) != len(df):
        violations.append("failed, timed-out or errored requests present")
    if df["request_id"].duplicated().any():
        violations.append("duplicate request ids")
    server_ids = {r[0] for r in log["rows"] if not r[0].startswith("warmup-")}
    if server_ids != set(df["request_id"]):
        violations.append("client and server request ids differ")
    for lang in args.languages:
        if df[df["language"] == lang]["sentence_id"].nunique() != n_eval:
            violations.append(f"{lang}: evaluation sentences not all distinct")
    df.to_csv(raw / f"run{args.run_id}_heldout_requests.csv", index=False, encoding="utf-8")
    pd.DataFrame(log["rows"], columns=log["columns"]).to_csv(raw / f"run{args.run_id}_heldout_server_log.csv", index=False, encoding="utf-8")
    trigger_summary(df).to_csv(tables / f"run{args.run_id}_heldout_triggers.csv", index=False, encoding="utf-8")
    save_json(
        {
            "started_utc": utc_now_iso(),
            "run_id": args.run_id,
            "smoke_test": smoke,
            "n_evaluation_per_language": n_eval,
            "n_calibration_per_language": calib_ids,
            "calibration_slice": f"{n_eval}:{sizes['pool_size']}",
            "request_order": "per-run, per-language seeded permutation of the evaluation sentences",
            "env": env_state,
            "power": power,
            "tier2_backend": tier2_backend,
            "server_info": info,
            "walls": walls,
            "config_hashes": rt.config_hashes(args.config),
            "violations": violations,
        },
        tables / f"run{args.run_id}_heldout_meta.json",
    )
    print(f"run {args.run_id} heldout: attempted {len(df)} of {expected}, ok {len(ok)}")
    for v in violations:
        print(f"FAIL: {v}")
    if violations:
        sys.exit(1)


if __name__ == "__main__":
    main()
