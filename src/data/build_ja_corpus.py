import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.data.corpus_audit import normalize_for_dedup
from src.utils.common import ensure_dir, load_corpus, load_json, save_json, sha256_file, utc_now_iso

JP_CHARS = "\u3000-\u30ff\u3400-\u9fff\uff00-\uffef"
SPACE_BETWEEN_JP = re.compile(f"(?<=[{JP_CHARS}])\\s+(?=[{JP_CHARS}])")
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\ufeff]")
JP_SCRIPT = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")


def clean_text(text: str, remove_inner_spaces: bool) -> str:
    text = unicodedata.normalize("NFC", text)
    text = CONTROL.sub("", text).strip()
    if remove_inner_spaces:
        text = SPACE_BETWEEN_JP.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def acceptable(text: str, min_chars: int, max_chars: int) -> bool:
    if not (min_chars <= len(text) <= max_chars):
        return False
    jp = len(JP_SCRIPT.findall(text))
    return jp / max(len(text), 1) > 0.25


def iter_candidates_file(path: Path) -> Iterator[tuple[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            yield row["ja"], row.get("en", "")


def iter_opus(max_scan: int) -> Iterator[tuple[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("Helsinki-NLP/opus-100", "en-ja", split="train", streaming=True)
    for i, row in enumerate(ds):
        if i >= max_scan:
            break
        pair = row["translation"]
        yield pair["ja"], pair["en"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--pool", default="data/raw/ja_anki_pool.csv")
    parser.add_argument("--out", default="data/processed/ja_25666.csv")
    parser.add_argument("--report", default="results/tables/corpus/ja_build_report.json")
    parser.add_argument("--candidates-file", default=None)
    parser.add_argument("--max-scan", type=int, default=2000000)
    parser.add_argument("--keep-inner-spaces", action="store_true")
    parser.add_argument("--target", type=int, default=None)
    args = parser.parse_args()

    cfg = load_json(args.config)
    corpus_cfg = cfg["corpus"]
    target = args.target or corpus_cfg["expected_per_language"]
    min_chars = corpus_cfg["min_chars"]
    max_chars = corpus_cfg["max_chars"]
    seed = corpus_cfg["sampling_seed"]
    remove_spaces = not args.keep_inner_spaces

    pool_df = load_corpus(args.pool, "text")
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    dropped_bounds = 0
    dropped_dup = 0
    for _, r in pool_df.iterrows():
        text = clean_text(str(r["text"]), remove_spaces)
        if not acceptable(text, min_chars, max_chars):
            dropped_bounds += 1
            continue
        key = normalize_for_dedup(text)
        if key in seen:
            dropped_dup += 1
            continue
        seen.add(key)
        rows.append({"text": text, "source_file": str(r.get("source_file", "anki")), "translation": str(r.get("translation", ""))})
    pool_kept = len(rows)
    if pool_kept > target:
        rng = random.Random(seed)
        rng.shuffle(rows)
        rows = rows[:target]
    needed = target - len(rows)

    topup_scanned = 0
    topup_taken = 0
    if needed > 0:
        source_iter = iter_candidates_file(Path(args.candidates_file)) if args.candidates_file else iter_opus(args.max_scan)
        candidates: list[tuple[str, str]] = []
        cand_seen: set[str] = set()
        for ja, en in source_iter:
            topup_scanned += 1
            text = clean_text(ja, remove_spaces)
            key = normalize_for_dedup(text)
            if not acceptable(text, min_chars, max_chars) or key in seen or key in cand_seen:
                continue
            cand_seen.add(key)
            candidates.append((text, en))
        if len(candidates) < needed:
            print(f"ERROR: only {len(candidates)} top-up candidates for {needed} needed sentences")
            sys.exit(1)
        rng = random.Random(seed)
        rng.shuffle(candidates)
        for text, en in candidates[:needed]:
            rows.append({"text": text, "source_file": "Helsinki-NLP/opus-100 en-ja (train)", "translation": en})
            topup_taken += 1

    out_df = pd.DataFrame(rows)
    out_df.insert(0, "sentence_id", range(len(out_df)))
    out_path = Path(args.out)
    ensure_dir(out_path.parent)
    out_df[["sentence_id", "text", "source_file", "translation"]].to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")

    save_json(
        {
            "generated_at_utc": utc_now_iso(),
            "seed": seed,
            "target": target,
            "bounds_chars": [min_chars, max_chars],
            "inner_spaces_removed": remove_spaces,
            "pool_input_rows": int(len(pool_df)),
            "pool_dropped_out_of_bounds_or_non_japanese": dropped_bounds,
            "pool_dropped_duplicates_after_cleaning": dropped_dup,
            "pool_kept": pool_kept,
            "topup_scanned": topup_scanned,
            "topup_taken": topup_taken,
            "output_rows": int(len(out_df)),
            "output_unique": int(out_df["text"].nunique()),
            "rows_by_source": out_df["source_file"].value_counts().to_dict(),
            "pool_sha256": sha256_file(args.pool),
            "output_sha256": sha256_file(out_path),
        },
        args.report,
    )
    print(f"pool kept {pool_kept}, top-up taken {topup_taken}, wrote {len(out_df)} rows to {out_path}")


if __name__ == "__main__":
    main()
