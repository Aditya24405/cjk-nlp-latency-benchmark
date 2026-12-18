import argparse
import json
import random
import sys
import unicodedata
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.data.corpus_audit import has_expected_script, normalize_for_dedup, script_shares
from src.utils.common import ensure_dir, load_corpus, load_json, save_json, sha256_file, utc_now_iso

OPUS_CONFIG = {"zh": "en-zh", "ko": "en-ko"}


def has_control(text: str) -> bool:
    return any(unicodedata.category(c) in ("Cc", "Cf") and c not in "\u200d\u200c" for c in text)


def acceptable(lang: str, text: str, min_chars: int, max_chars: int) -> bool:
    if text != text.strip() or has_control(text):
        return False
    if not (min_chars <= len(text) <= max_chars):
        return False
    return has_expected_script(lang, script_shares(text))


def iter_candidates_file(path: Path) -> Iterator[tuple[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                yield row["target"], row.get("en", "")


def iter_opus(lang: str, max_scan: int) -> Iterator[tuple[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("Helsinki-NLP/opus-100", OPUS_CONFIG[lang], split="train", streaming=True)
    for i, row in enumerate(ds):
        if i >= max_scan:
            break
        pair = row["translation"]
        yield pair[lang], pair["en"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True, choices=["zh", "ko"])
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--pool", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--report", default=None)
    parser.add_argument("--candidates-file", default=None)
    parser.add_argument("--max-scan", type=int, default=1000000)
    parser.add_argument("--target", type=int, default=None)
    args = parser.parse_args()

    lang = args.lang
    cfg = load_json(args.config)
    corpus_cfg = cfg["corpus"]
    target = args.target or corpus_cfg["expected_per_language"]
    min_chars, max_chars = corpus_cfg["min_chars"], corpus_cfg["max_chars"]
    seed = corpus_cfg["sampling_seed"]
    pool_path = args.pool or f"data/raw/{lang}_opus_pool.csv"
    out_path = Path(args.out or f"data/processed/{lang}_25666.csv")
    report_path = args.report or f"results/tables/corpus/{lang}_build_report.json"

    excluded: set[str] = set()
    for path in args.exclude:
        excluded.update(load_corpus(path, corpus_cfg["text_column"])[corpus_cfg["text_column"]].astype(str).tolist())
    excluded_norm = {normalize_for_dedup(t) for t in excluded}

    pool_df = load_corpus(pool_path, corpus_cfg["text_column"])
    kept: list[str] = []
    seen_norm: set[str] = set()
    drop = {"rejected_filters": 0, "near_duplicate": 0, "shared_with_excluded": 0}
    for text in pool_df[corpus_cfg["text_column"]].astype(str).tolist():
        if not acceptable(lang, text, min_chars, max_chars):
            drop["rejected_filters"] += 1
            continue
        norm = normalize_for_dedup(text)
        if text in excluded or norm in excluded_norm:
            drop["shared_with_excluded"] += 1
            continue
        if norm in seen_norm:
            drop["near_duplicate"] += 1
            continue
        seen_norm.add(norm)
        kept.append(text)
    pool_kept = len(kept)
    if pool_kept > target:
        random.Random(seed).shuffle(kept)
        kept = kept[:target]
    needed = target - len(kept)

    rows = [{"text": t, "source": "pool", "translation": ""} for t in kept]
    scanned = 0
    taken = 0
    if needed > 0:
        source_iter = iter_candidates_file(Path(args.candidates_file)) if args.candidates_file else iter_opus(lang, args.max_scan)
        candidates: list[tuple[str, str]] = []
        for text, en in source_iter:
            scanned += 1
            if not acceptable(lang, text, min_chars, max_chars):
                continue
            norm = normalize_for_dedup(text)
            if text in excluded or norm in excluded_norm or norm in seen_norm:
                continue
            seen_norm.add(norm)
            candidates.append((text, en))
        if len(candidates) < needed:
            print(f"ERROR: only {len(candidates)} candidates for {needed} needed sentences")
            sys.exit(1)
        random.Random(seed).shuffle(candidates)
        for text, en in candidates[:needed]:
            rows.append({"text": text, "source": f"Helsinki-NLP/opus-100 {OPUS_CONFIG[lang]} (train, top-up)", "translation": en})
            taken += 1

    out_df = pd.DataFrame(rows)
    out_df.insert(0, "sentence_id", range(len(out_df)))
    ensure_dir(out_path.parent)
    out_df[["sentence_id", "text"]].to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
    manifest_path = out_path.with_name(f"{lang}_25666_provenance.csv")
    out_df[["sentence_id", "source", "translation"]].to_csv(manifest_path, index=False, encoding="utf-8", lineterminator="\n")

    save_json(
        {
            "generated_at_utc": utc_now_iso(),
            "language": lang,
            "seed": seed,
            "target": target,
            "bounds_chars": [min_chars, max_chars],
            "pool_input_rows": int(len(pool_df)),
            "pool_dropped": drop,
            "pool_kept": pool_kept,
            "topup_scanned": scanned,
            "topup_taken": taken,
            "output_rows": int(len(out_df)),
            "output_unique": int(out_df["text"].nunique()),
            "excluded_files": args.exclude,
            "pool_sha256": sha256_file(pool_path),
            "output_sha256": sha256_file(out_path),
        },
        report_path,
    )
    print(f"{lang}: pool kept {pool_kept}, top-up taken {taken}, wrote {len(out_df)} rows to {out_path}")


if __name__ == "__main__":
    main()
