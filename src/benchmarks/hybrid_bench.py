import argparse
import asyncio
import gc
import sys
import time
import zlib
from typing import Any

import httpx
import numpy as np
import pandas as pd

from src.benchmarks import runtime as rt
from src.benchmarks.http_bench import free_port, send_request, start_server, stop_server, wait_ready
from src.utils.common import save_json, set_all_seeds, utc_now_iso

ROW_COLUMNS = [
    "run_id",
    "language",
    "cell",
    "nominal_p",
    "concurrency",
    "k",
    "request_id",
    "sentence_id",
    "escalate_flag",
    "escalated",
    "reason",
    "status",
    "http_status",
    "latency_ms",
    "server_ms",
    "tier1_ms",
    "tier2_ms",
    "n_tier1_tokens",
    "t_send_ms",
]


def forced_flags(lang: str, p: float, conc: int, n: int, run_id: int, seed: int) -> list[bool]:
    n_true = int(round(p * n))
    flags = np.array([True] * n_true + [False] * (n - n_true))
    rng = np.random.default_rng(seed * 7919 + run_id * 104729 + zlib.crc32(f"{lang}-{p}-{conc}".encode()))
    rng.shuffle(flags)
    return [bool(f) for f in flags]


async def run_cell(client, lang, cell, p, conc, flags, pool, run_id, base_ns):
    n = len(flags)
    queue: asyncio.Queue = asyncio.Queue()
    for k in range(n):
        queue.put_nowait(k)
    rows: list[dict[str, Any]] = []

    async def worker():
        while True:
            try:
                k = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            sid, text = pool[k % len(pool)]
            rid = f"h{run_id}-{lang}-{cell}-c{conc}-k{k}"
            payload = {"text": text, "request_id": rid}
            if flags[k] is not None:
                payload["escalate"] = flags[k]
            res = await send_request(client, f"/hybrid/{lang}", payload, base_ns)
            body = res.pop("body") or {}
            rows.append(
                {
                    "run_id": run_id,
                    "language": lang,
                    "cell": cell,
                    "nominal_p": p,
                    "concurrency": conc,
                    "k": k,
                    "request_id": rid,
                    "sentence_id": sid,
                    "escalate_flag": flags[k],
                    "escalated": body.get("escalated"),
                    "reason": body.get("reason"),
                    "status": res["status"],
                    "http_status": res["http_status"],
                    "latency_ms": res["latency_ms"],
                    "server_ms": res["server_ms"],
                    "tier1_ms": body.get("tier1_ms"),
                    "tier2_ms": body.get("tier2_ms"),
                    "n_tier1_tokens": body.get("n_tier1_tokens"),
                    "t_send_ms": res["t_send_ms"],
                }
            )

    gc.collect()
    gc.disable()
    started = time.perf_counter()
    await asyncio.gather(*[worker() for _ in range(conc)])
    wall = time.perf_counter() - started
    gc.enable()
    return rows, wall


async def run_all_cells(cfg, smoke, sizes, run_id, base_url, languages, pools, rng):
    base_ns = time.perf_counter_ns()
    rows: list[dict[str, Any]] = []
    walls: list[dict[str, Any]] = []
    seed = int(cfg["seed"])
    limits = httpx.Limits(max_connections=int(cfg["serving"]["max_connections"]), max_keepalive_connections=int(cfg["serving"]["max_connections"]))
    timeout = httpx.Timeout(float(cfg["serving"]["client_timeout_s"]))
    async with httpx.AsyncClient(base_url=base_url, timeout=timeout, limits=limits) as client:
        for lang in [languages[i] for i in rng.permutation(len(languages))]:
            pool = pools[lang]
            for w in range(sizes["warmup_requests"]):
                await send_request(client, f"/hybrid/{lang}", {"text": pool[w % len(pool)][1], "request_id": f"warmup-h{run_id}-{lang}-{w}", "escalate": True}, base_ns)
                await send_request(client, f"/hybrid/{lang}", {"text": pool[w % len(pool)][1], "request_id": f"warmup-h{run_id}-{lang}-n{w}", "escalate": False}, base_ns)
            levels = [sizes["escalation_levels"][i] for i in rng.permutation(len(sizes["escalation_levels"]))]
            for p in levels:
                for conc in sizes["concurrency_levels"]:
                    n = sizes["requests_per_level"]
                    flags = forced_flags(lang, p, conc, n, run_id, seed)
                    cell = f"forced{int(round(p * 100))}"
                    cell_rows, wall = await run_cell(client, lang, cell, p, conc, flags, pool, run_id, base_ns)
                    rows.extend(cell_rows)
                    walls.append({"language": lang, "cell": cell, "nominal_p": p, "concurrency": conc, "wall_s": wall, "n_forced_true": int(sum(flags))})
            n_nat = sizes["natural_requests"]
            cell_rows, wall = await run_cell(client, lang, "natural", None, 1, [None] * n_nat, pool, run_id, base_ns)
            rows.extend(cell_rows)
            walls.append({"language": lang, "cell": "natural", "nominal_p": None, "concurrency": 1, "wall_s": wall, "n_forced_true": None})
        log = (await client.get("/admin/log")).json()
        info = (await client.get("/admin/info")).json()
    return rows, walls, log, info


def reconcile(df: pd.DataFrame, walls: pd.DataFrame, log: dict[str, Any], sizes: dict[str, Any], n_langs: int) -> dict[str, Any]:
    expected = n_langs * (len(sizes["escalation_levels"]) * len(sizes["concurrency_levels"]) * sizes["requests_per_level"] + sizes["natural_requests"])
    server_ids = [r[0] for r in log["rows"]]
    server_set = set(server_ids)
    non_warmup = {i for i in server_set if not i.startswith("warmup-")}
    ok = df[df["status"] == "ok"]
    counts = df["status"].value_counts().to_dict()
    violations = []
    if len(df) != expected:
        violations.append(f"attempted {len(df)} != expected {expected}")
    if len(ok) != len(df):
        violations.append("failed, timed-out or errored requests present")
    if df["request_id"].duplicated().any() or len(server_ids) != len(server_set):
        violations.append("duplicate request ids")
    if set(ok["request_id"]) - server_set:
        violations.append("client-acknowledged requests missing from server log")
    if non_warmup - set(df["request_id"]):
        violations.append("server logged ids the client never sent")
    forced_bad = []
    for r in walls[walls["cell"] != "natural"].itertuples():
        cell_df = ok[(ok["language"] == r.language) & (ok["cell"] == r.cell) & (ok["concurrency"] == r.concurrency)]
        realized = int(cell_df["escalated"].astype(bool).sum())
        if realized != int(r.n_forced_true) or len(cell_df) != sizes["requests_per_level"]:
            forced_bad.append({"language": r.language, "cell": r.cell, "concurrency": int(r.concurrency), "nominal_true": int(r.n_forced_true), "realized_true": realized, "n_ok": int(len(cell_df))})
    if forced_bad:
        violations.append("realized escalation differs from forced assignment in some cells")
    return {
        "expected_requests": expected,
        "attempted": int(len(df)),
        "status_counts": {k: int(v) for k, v in counts.items()},
        "server_logged_total": int(len(server_ids)),
        "server_logged_non_warmup": int(len(non_warmup)),
        "forced_cell_mismatches": forced_bad,
        "violations": violations,
        "reconciled": not violations,
    }


def cell_summary(df: pd.DataFrame, walls: pd.DataFrame) -> pd.DataFrame:
    out = []
    ok = df[df["status"] == "ok"].copy()
    ok["nominal_p_key"] = ok["nominal_p"].astype(object).where(ok["nominal_p"].notna(), "natural")
    for r in walls.itertuples():
        key = "natural" if r.cell == "natural" else r.nominal_p
        sel = ok[(ok["language"] == r.language) & (ok["cell"] == r.cell) & (ok["concurrency"] == r.concurrency)]
        if sel.empty:
            continue
        lat = sel["latency_ms"].to_numpy(dtype=float)
        esc = sel["escalated"].astype(bool)
        row = {
            "run_id": int(sel["run_id"].iloc[0]),
            "language": r.language,
            "cell": r.cell,
            "nominal_p": key,
            "concurrency": int(r.concurrency),
            "n_ok": int(len(sel)),
            "realized_escalation": float(esc.mean()),
            "wall_s": float(r.wall_s),
            "throughput_rps": float(len(sel) / r.wall_s) if r.wall_s > 0 else float("nan"),
            "latency_mean_ms": float(np.mean(lat)),
            "latency_median_ms": float(np.median(lat)),
            "latency_p95_ms": float(np.percentile(lat, 95)),
            "latency_p99_ms": float(np.percentile(lat, 99)),
            "latency_max_ms": float(np.max(lat)),
            "server_ms_mean": float(sel["server_ms"].astype(float).mean()),
            "tier1_ms_mean": float(sel["tier1_ms"].astype(float).mean()),
            "tier2_ms_mean_escalated": float(sel.loc[esc, "tier2_ms"].astype(float).mean()) if esc.any() else float("nan"),
        }
        out.append(row)
    return pd.DataFrame(out)


def trigger_summary(df: pd.DataFrame) -> pd.DataFrame:
    nat = df[(df["cell"] == "natural") & (df["status"] == "ok")]
    rows = []
    for lang, group in nat.groupby("language", sort=False):
        counts = group["reason"].value_counts().to_dict()
        n = len(group)
        rows.append(
            {
                "run_id": int(group["run_id"].iloc[0]),
                "language": lang,
                "n": int(n),
                "none": int(counts.get("none", 0)),
                "length": int(counts.get("length", 0)),
                "unk": int(counts.get("unk", 0)),
                "length_and_unk": int(counts.get("length+unk", 0)),
                "realized_escalation": float(1.0 - counts.get("none", 0) / n),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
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
    pools = {}
    for lang in args.languages:
        sample = rt.load_sample(lang, cfg, smoke, sizes["pool_size"])
        pools[lang] = list(zip(sample["sentence_id"], sample["text"]))

    raw = rt.raw_dir(smoke, "hybrid")
    tables = rt.table_dir(smoke, "hybrid")
    logs = rt.log_dir(smoke)
    port = free_port()
    base_url = f"http://{cfg['serving']['host']}:{port}"
    proc = start_server(cfg, smoke, sizes["handler_mode"], tier2_backend, port, logs / f"hybrid_server_run{args.run_id}.log", args.config)
    try:
        wait_ready(proc, base_url, sizes["startup_timeout_s"])
        rows, walls, log, info = asyncio.run(run_all_cells(cfg, smoke, sizes, args.run_id, base_url, args.languages, pools, rng))
    finally:
        stop_server(proc)

    df = pd.DataFrame(rows)[ROW_COLUMNS]
    walls_df = pd.DataFrame(walls)
    report = reconcile(df, walls_df, log, sizes, len(args.languages))
    df.to_csv(raw / f"run{args.run_id}_hybrid_requests.csv", index=False, encoding="utf-8")
    pd.DataFrame(log["rows"], columns=log["columns"]).to_csv(raw / f"run{args.run_id}_hybrid_server_log.csv", index=False, encoding="utf-8")
    cell_summary(df, walls_df).to_csv(tables / f"run{args.run_id}_hybrid_cells.csv", index=False, encoding="utf-8")
    trigger_summary(df).to_csv(tables / f"run{args.run_id}_hybrid_triggers.csv", index=False, encoding="utf-8")
    save_json(
        {
            "started_utc": utc_now_iso(),
            "run_id": args.run_id,
            "smoke_test": smoke,
            "sizes": sizes,
            "env": env_state,
            "power": power,
            "tier2_backend": tier2_backend,
            "server_info": info,
            "config_hashes": rt.config_hashes(args.config),
            "reconciliation": report,
        },
        tables / f"run{args.run_id}_hybrid_meta.json",
    )
    print(f"run {args.run_id} hybrid: attempted {report['attempted']} of {report['expected_requests']}, reconciled {report['reconciled']}")
    for v in report["violations"]:
        print(f"FAIL: {v}")
    if not report["reconciled"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
