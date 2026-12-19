import argparse
import sys
from pathlib import Path

from src.stats import ablation_stats, hybrid_stats, http_stats, local_stats, reconcile
from src.stats.common import KeyNumbers, Paths, read_json
from src.utils.common import load_json, utc_now_iso, save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results")
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = Path("results/smoke") if args.smoke_test else Path(args.root)
    paths = Paths(root)
    cfg = load_json(args.config)
    phases_path = Path(args.config).with_name("phases_config.json")
    threshold = 0.5
    if phases_path.exists():
        threshold = float(read_json(phases_path)["ablation"]["rtd_threshold"])
    seed = int(cfg["seed"])
    n_boot = 200 if args.smoke_test else int(args.bootstrap)

    frame = reconcile.run(paths)
    counts = frame["status"].value_counts().to_dict()
    print(f"reconciliation: {len(frame)} checks, {counts.get('PASS', 0)} pass, {counts.get('WARN', 0)} warn, {counts.get('FAIL', 0)} fail")
    for r in frame[frame["status"] != "PASS"].itertuples():
        print(f"{r.status}: [{r.scope}] {r.description} (expected {r.expected}, observed {r.observed})")
    if counts.get("FAIL", 0) and not args.force:
        print("FAIL: reconciliation failed; statistics were not computed (use --force to compute anyway)")
        sys.exit(1)

    keys = KeyNumbers()
    summary = {}
    summary["local"] = local_stats.run(paths, n_boot, seed, keys)
    summary["http"] = http_stats.run(paths, n_boot, seed + 1000, keys)
    summary["hybrid"] = hybrid_stats.run(paths, n_boot, seed + 2000, keys)
    summary["ablation"] = ablation_stats.run(paths, threshold, n_boot, seed + 3000, keys)
    keys.set("meta.bootstrap_resamples", n_boot)
    keys.set("meta.bootstrap_seed", seed)
    keys.set("meta.reconciliation_checks", int(len(frame)))
    keys.set("meta.reconciliation_failures", int(counts.get("FAIL", 0)))
    keys.set("meta.reconciliation_warnings", int(counts.get("WARN", 0)))
    keys.dump(paths.out)
    save_json({"generated_at_utc": utc_now_iso(), "root": str(root), "bootstrap": n_boot, "seed": seed, "rtd_threshold": threshold, "inputs": summary, "reconciliation_counts": counts}, paths.out / "stats_meta.json")
    print(f"statistics written to {paths.out} ({len(keys.items)} key numbers)")


if __name__ == "__main__":
    main()
