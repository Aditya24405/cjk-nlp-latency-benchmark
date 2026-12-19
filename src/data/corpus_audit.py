import argparse
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.common import describe, ensure_dir, load_corpus, load_json, save_json, sha256_file, sha256_text, utc_now_iso

SCRIPT_RANGES = {
    "han": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
    "hiragana": [(0x3040, 0x309F)],
    "katakana": [(0x30A0, 0x30FF), (0x31F0, 0x31FF)],
    "hangul": [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)],
}


def in_ranges(cp: int, ranges: list[tuple[int, int]]) -> bool:
    return any(lo <= cp <= hi for lo, hi in ranges)


def script_shares(text: str) -> dict[str, float]:
    n = max(len(text), 1)
    counts = {"han": 0, "hiragana": 0, "katakana": 0, "hangul": 0, "latin": 0, "digit": 0, "punct": 0, "space": 0}
    for ch in text:
        cp = ord(ch)
        if ch.isspace():
            counts["space"] += 1
        elif in_ranges(cp, SCRIPT_RANGES["han"]):
            counts["han"] += 1
        elif in_ranges(cp, SCRIPT_RANGES["hiragana"]):
            counts["hiragana"] += 1
        elif in_ranges(cp, SCRIPT_RANGES["katakana"]):
            counts["katakana"] += 1
        elif in_ranges(cp, SCRIPT_RANGES["hangul"]):
            counts["hangul"] += 1
        elif ch.isascii() and ch.isalpha():
            counts["latin"] += 1
        elif ch.isdigit():
            counts["digit"] += 1
        elif unicodedata.category(ch).startswith("P"):
            counts["punct"] += 1
    return {k: v / n for k, v in counts.items()}


def has_expected_script(lang: str, shares: dict[str, float]) -> bool:
    if lang == "ja":
        return shares["han"] + shares["hiragana"] + shares["katakana"] > 0.25
    if lang == "zh":
        return shares["han"] > 0.25
    if lang == "ko":
        return shares["hangul"] > 0.25
    return True


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()


def build_tier1(name: str):
    if name == "mecab":
        import fugashi

        tagger = fugashi.Tagger()
        return lambda t: [w.surface for w in tagger(t)]
    if name == "jieba":
        import jieba

        jieba.initialize()
        return lambda t: list(jieba.cut(t))
    if name == "kiwi":
        from kiwipiepy import Kiwi

        kiwi = Kiwi()
        return lambda t: [tok.form for tok in kiwi.tokenize(t)]
    raise ValueError(f"unknown tier1 analyzer: {name}")


def count_nonblank(tokens: list[str]) -> int:
    return sum(1 for t in tokens if t.strip())


def check(name: str, passed: bool, detail: str, kind: str = "hard") -> dict[str, Any]:
    status = "PASS" if passed else ("FAIL" if kind == "hard" else "WARN")
    return {"check": name, "status": status, "detail": detail}


def audit_language(lang: str, meta: dict[str, Any], cfg: dict[str, Any], limit: int | None, tokenizer_override: str | None):
    from transformers import AutoTokenizer

    corpus_cfg = cfg["corpus"]
    max_len = int(cfg["max_length"])
    df = load_corpus(meta["corpus_path"], corpus_cfg["text_column"], limit)
    raw = df[corpus_cfg["text_column"]]
    missing = int(raw.isna().sum())
    texts = raw.fillna("").astype(str).tolist()
    blank = int(sum(1 for t in texts if not t.strip()))
    padded = int(sum(1 for t in texts if t != t.strip()))
    control = int(sum(1 for t in texts if any(unicodedata.category(c) in ("Cc", "Cf") and c not in "\u200d\u200c" for c in t)))
    exact_dups = int(len(texts) - len(set(texts)))
    norm_dups = int(len(texts) - len({normalize_for_dedup(t) for t in texts}))
    char_len = np.array([len(t) for t in texts])
    out_of_bounds = int(np.sum((char_len < corpus_cfg["min_chars"]) | (char_len > corpus_cfg["max_chars"])))
    shares = [script_shares(t) for t in texts]
    script_mismatch = int(sum(1 for s in shares if not has_expected_script(lang, s)))

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_override or meta["hf_id"], revision=None if tokenizer_override else meta.get("revision"))
    probe = "a"
    n_special = len(tokenizer(probe, add_special_tokens=True, verbose=False)["input_ids"]) - len(tokenizer(probe, add_special_tokens=False, verbose=False)["input_ids"])
    sub_full = np.array(
        [len(tokenizer(t, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]) for t in texts],
        dtype=np.int64,
    )
    sub_content = sub_full - n_special

    tier1 = build_tier1(meta["tier1"])
    tier1_counts = np.array([count_nonblank(tier1(t)) for t in texts], dtype=np.int64)

    truncated = sub_full > max_len
    at_limit = sub_full == max_len
    per_sentence = pd.DataFrame(
        {
            "language": lang,
            "source": meta["source"],
            "sentence_id": df["sentence_id"].to_numpy(),
            "sha256": [sha256_text(t) for t in texts],
            "char_len": char_len,
            "tier1_tokens": tier1_counts,
            "subword_len_with_special": sub_full,
            "subword_len_content": sub_content,
            "truncated_at_max_length": truncated.astype(int),
            "han_share": [s["han"] for s in shares],
            "hangul_share": [s["hangul"] for s in shares],
            "kana_share": [s["hiragana"] + s["katakana"] for s in shares],
            "latin_share": [s["latin"] for s in shares],
            "punct_share": [s["punct"] for s in shares],
        }
    )

    summary: dict[str, Any] = {
        "language": lang,
        "source": meta["source"],
        "tier1_analyzer": meta["tier1"],
        "tokenizer": tokenizer_override or meta["hf_id"],
        "tokenizer_class": type(tokenizer).__name__,
        "special_tokens_per_sequence": int(n_special),
        "max_length": max_len,
        "n_sentences": int(len(texts)),
        "missing_values": missing,
        "blank_values": blank,
        "values_with_outer_whitespace": padded,
        "values_with_control_chars": control,
        "exact_duplicates": exact_dups,
        "normalized_duplicates": norm_dups,
        "chars_out_of_bounds": out_of_bounds,
        "script_mismatch": script_mismatch,
        "truncated_count": int(truncated.sum()),
        "truncated_pct": float(truncated.mean() * 100.0),
        "exactly_at_max_length_count": int(at_limit.sum()),
        "mean_punct_share_pct": float(per_sentence["punct_share"].mean() * 100.0),
        "mean_latin_share_pct": float(per_sentence["latin_share"].mean() * 100.0),
        "file_sha256": sha256_file(meta["corpus_path"]),
    }
    summary.update(describe(char_len, "char"))
    summary.update(describe(tier1_counts, "tier1_tokens"))
    summary.update(describe(sub_full, "subword_with_special"))
    summary.update(describe(sub_content, "subword_content"))
    return summary, per_sentence, texts


def run_checks(summaries: list[dict[str, Any]], all_texts: dict[str, list[str]], cfg: dict[str, Any], smoke: bool) -> list[dict[str, Any]]:
    corpus_cfg = cfg["corpus"]
    checks: list[dict[str, Any]] = []
    expected_each = corpus_cfg["expected_per_language"]
    expected_total = corpus_cfg["expected_total"]
    total = sum(s["n_sentences"] for s in summaries)
    kind = "info" if smoke else "hard"
    for s in summaries:
        lang = s["language"]
        checks.append(check(f"{lang}: sentence count == {expected_each}", s["n_sentences"] == expected_each, f"found {s['n_sentences']}", kind))
        checks.append(check(f"{lang}: no missing values", s["missing_values"] == 0, f"{s['missing_values']} missing"))
        checks.append(check(f"{lang}: no blank values", s["blank_values"] == 0, f"{s['blank_values']} blank"))
        checks.append(check(f"{lang}: no exact duplicates", s["exact_duplicates"] == 0, f"{s['exact_duplicates']} exact duplicates"))
        checks.append(
            check(
                f"{lang}: characters within [{corpus_cfg['min_chars']}, {corpus_cfg['max_chars']}]",
                s["chars_out_of_bounds"] == 0,
                f"{s['chars_out_of_bounds']} outside bounds",
            )
        )
        checks.append(check(f"{lang}: no leading/trailing whitespace", s["values_with_outer_whitespace"] == 0, f"{s['values_with_outer_whitespace']} padded", "soft"))
        checks.append(check(f"{lang}: no control/format characters", s["values_with_control_chars"] == 0, f"{s['values_with_control_chars']} affected", "soft"))
        checks.append(check(f"{lang}: expected script dominates", s["script_mismatch"] == 0, f"{s['script_mismatch']} mismatching", "soft"))
        checks.append(check(f"{lang}: no NFKC-normalized duplicates", s["normalized_duplicates"] == 0, f"{s['normalized_duplicates']} near-duplicates", "soft"))
    checks.append(check(f"total sentence count == {expected_total}", total == expected_total, f"found {total}", kind))
    seen: dict[str, str] = {}
    cross = 0
    for lang, texts in all_texts.items():
        for t in set(texts):
            if t in seen and seen[t] != lang:
                cross += 1
            seen[t] = lang
    checks.append(check("no identical sentence shared across languages", cross == 0, f"{cross} shared"))
    unique_total = len(seen)
    checks.append(check(f"unique sentences across all languages == {expected_total}", unique_total == expected_total, f"found {unique_total}", kind))
    sources = {s["source"] for s in summaries}
    checks.append(check("both source families present (anki and opus-100)", sources == {"anki", "opus-100"}, f"sources: {sorted(sources)}"))
    return checks


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def length_table(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    labels = {
        "char": "Characters",
        "tier1_tokens": "Tier-1 tokens (non-blank)",
        "subword_with_special": "Subwords incl. [CLS]/[SEP]",
        "subword_content": "Subwords excl. special",
    }
    for s in summaries:
        for key, label in labels.items():
            rows.append(
                {
                    "Language": s["language"].upper(),
                    "Unit": label,
                    "N": s[f"{key}_n"],
                    "Mean": s[f"{key}_mean"],
                    "Median": s[f"{key}_median"],
                    "SD": s[f"{key}_sd"],
                    "Min": s[f"{key}_min"],
                    "P95": s[f"{key}_p95"],
                    "P99": s[f"{key}_p99"],
                    "Max": s[f"{key}_max"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--out-dir", default="results/tables/corpus")
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-rows", type=int, default=200)
    parser.add_argument("--tokenizer-override", nargs="*", default=None)
    parser.add_argument("--no-fail", action="store_true")
    args = parser.parse_args()

    cfg = load_json(args.config)
    limit = args.smoke_rows if args.smoke_test else None
    out_dir = ensure_dir(Path("results/smoke/corpus") if args.smoke_test and args.out_dir == "results/tables/corpus" else args.out_dir)
    overrides = dict(kv.split("=", 1) for kv in args.tokenizer_override) if args.tokenizer_override else {}

    summaries: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []
    all_texts: dict[str, list[str]] = {}
    for lang in args.languages:
        summary, per_sentence, texts = audit_language(lang, cfg["languages"][lang], cfg, limit, overrides.get(lang))
        summaries.append(summary)
        frames.append(per_sentence)
        all_texts[lang] = texts
        print(f"{lang}: n={summary['n_sentences']} truncated={summary['truncated_pct']:.4f}% subword_mean={summary['subword_with_special_mean']:.2f}")

    checks = run_checks(summaries, all_texts, cfg, bool(args.smoke_test))
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")

    per_sentence_all = pd.concat(frames, ignore_index=True)
    per_sentence_all.to_parquet(out_dir / "per_sentence_audit.parquet", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / "corpus_summary.csv", index=False)
    table = length_table(summaries)
    table.to_csv(out_dir / "table_corpus_length_stats.csv", index=False)
    (out_dir / "table_corpus_length_stats.md").write_text(markdown_table(table), encoding="utf-8")
    pd.DataFrame(checks).to_csv(out_dir / "integrity_checks.csv", index=False)
    save_json(
        {
            "generated_at_utc": utc_now_iso(),
            "smoke_test": bool(args.smoke_test),
            "config_sha256": sha256_file(args.config),
            "max_length": cfg["max_length"],
            "total_sentences": int(sum(s["n_sentences"] for s in summaries)),
            "hard_failures": n_fail,
            "warnings": n_warn,
            "checks": checks,
            "per_language": summaries,
        },
        out_dir / "corpus_audit.json",
    )

    for c in checks:
        print(f"[{c['status']}] {c['check']} - {c['detail']}")
    print(f"corpus audit written to {out_dir} ({n_fail} failures, {n_warn} warnings)")
    if n_fail and not args.no_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
