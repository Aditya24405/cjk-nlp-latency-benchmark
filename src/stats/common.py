import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats


class Paths:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.raw = self.root / "raw"
        self.tables = self.root / "tables"
        self.out = self.tables / "stats"
        self.out.mkdir(parents=True, exist_ok=True)


def read_many(directory: Path, pattern: str, **kwargs: Any) -> pd.DataFrame:
    files = sorted(directory.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files match {directory / pattern}")
    return pd.concat([pd.read_csv(f, **kwargs).assign(source_file=f.name) for f in files], ignore_index=True)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def bootstrap_stat(values: Any, stat: Callable[..., Any], n_boot: int, seed: int, conf: float = 95.0) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    est = np.empty(n_boot)
    chunk = max(1, int(2_000_000 // n))
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(k, n))
        est[done : done + k] = stat(arr[idx], axis=1)
        done += k
    tail = (100.0 - conf) / 2.0
    lo, hi = np.percentile(est, [tail, 100.0 - tail])
    return float(lo), float(hi)


def t_interval(values: Any, conf: float = 0.95) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "lo": float("nan"), "hi": float("nan"), "min": float("nan"), "max": float("nan")}
    mean = float(arr.mean())
    if n < 2:
        return {"n": n, "mean": mean, "sd": float("nan"), "lo": float("nan"), "hi": float("nan"), "min": mean, "max": mean}
    sd = float(arr.std(ddof=1))
    half = float(stats.t.ppf(0.5 + conf / 2.0, n - 1)) * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "lo": mean - half, "hi": mean + half, "min": float(arr.min()), "max": float(arr.max())}


def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    z = float(stats.norm.ppf(0.5 + conf / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def holm_adjust(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    valid = np.where(np.isfinite(p))[0]
    if valid.size == 0:
        return out.tolist()
    order = valid[np.argsort(p[valid])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 1e-300:
        return "<1e-300"
    return f"{p:.3g}"


def wilcoxon_paired(diff: Any) -> dict[str, float]:
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    nz = d[d != 0]
    if nz.size < 1:
        return {"n_nonzero": 0, "p": float("nan"), "rank_biserial": float("nan")}
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    rb = (w_pos - w_neg) / (w_pos + w_neg)
    try:
        p = float(stats.wilcoxon(nz, zero_method="wilcox", method="auto").pvalue)
    except Exception:
        p = float("nan")
    return {"n_nonzero": int(nz.size), "p": p, "rank_biserial": float(rb)}


def cliffs_delta(x: Any, y: Any) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return {"delta": float("nan"), "p": float("nan")}
    res = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    delta = 2.0 * float(res.statistic) / (a.size * b.size) - 1.0
    return {"delta": delta, "p": float(res.pvalue)}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return float("nan")
    return float(stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def spearman_with_ci(x: Any, y: Any, conf: float = 0.95) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = int(a.size)
    if n < 4 or np.std(a) == 0 or np.std(b) == 0:
        return {"n": n, "rho": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan")}
    res = stats.spearmanr(a, b)
    rho = float(res.statistic)
    z = math.atanh(max(min(rho, 0.999999), -0.999999))
    se = 1.0 / math.sqrt(n - 3)
    crit = float(stats.norm.ppf(0.5 + conf / 2.0))
    return {"n": n, "rho": rho, "lo": math.tanh(z - crit * se), "hi": math.tanh(z + crit * se), "p": float(res.pvalue)}


def paired_ratio_summary(x: Any, y: Any, n_boot: int, seed: int) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    a, b = a[ok], b[ok]
    log_ratio = np.log(b / a)
    diff = b - a
    lo, hi = bootstrap_stat(log_ratio, np.mean, n_boot, seed)
    dlo, dhi = bootstrap_stat(diff, np.median, n_boot, seed + 1)
    wil = wilcoxon_paired(diff)
    return {
        "n_pairs": int(a.size),
        "gm_ratio": float(np.exp(log_ratio.mean())) if a.size else float("nan"),
        "gm_ratio_lo": float(np.exp(lo)),
        "gm_ratio_hi": float(np.exp(hi)),
        "median_ratio": float(np.median(b / a)) if a.size else float("nan"),
        "median_diff": float(np.median(diff)) if a.size else float("nan"),
        "median_diff_lo": dlo,
        "median_diff_hi": dhi,
        "share_x_smaller": float(np.mean(a < b)) if a.size else float("nan"),
        "wilcoxon_p": wil["p"],
        "rank_biserial": wil["rank_biserial"],
    }


class KeyNumbers:
    def __init__(self) -> None:
        self.items: dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        self.items[key] = clean(value)

    def update_from(self, prefix: str, mapping: dict[str, Any]) -> None:
        for k, v in mapping.items():
            self.set(f"{prefix}.{k}", v)

    def dump(self, out_dir: Path) -> None:
        with open(out_dir / "key_numbers.json", "w", encoding="utf-8") as f:
            json.dump(self.items, f, indent=2, ensure_ascii=False, sort_keys=True)
            f.write("\n")
        pd.DataFrame(sorted(self.items.items()), columns=["key", "value"]).to_csv(out_dir / "key_numbers.csv", index=False, encoding="utf-8")


def save_table(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    df.to_csv(out_dir / name, index=False, encoding="utf-8")
