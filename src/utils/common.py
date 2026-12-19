import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: str | Path) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
        f.write("\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_corpus(path: str | Path, text_column: str = "text", limit: int | None = None) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"corpus file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8")
    elif suffix == ".jsonl":
        df = pd.read_json(p, lines=True, dtype=False, encoding="utf-8")
    else:
        raise ValueError(f"unsupported corpus format: {suffix}")
    if text_column not in df.columns:
        raise KeyError(f"column '{text_column}' missing in {p}; found {list(df.columns)}")
    df = df.reset_index(drop=True)
    if "sentence_id" not in df.columns:
        df.insert(0, "sentence_id", np.arange(len(df)))
    if limit is not None:
        df = df.iloc[:limit].copy()
    return df


def describe(values: Any, prefix: str) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {f"{prefix}_{k}": float("nan") for k in ("n", "mean", "median", "sd", "min", "p95", "p99", "max")}
    return {
        f"{prefix}_n": int(arr.size),
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        f"{prefix}_min": float(np.min(arr)),
        f"{prefix}_p95": float(np.percentile(arr, 95, method="linear")),
        f"{prefix}_p99": float(np.percentile(arr, 99, method="linear")),
        f"{prefix}_max": float(np.max(arr)),
    }
