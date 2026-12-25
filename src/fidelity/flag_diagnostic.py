import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.models.export_onnx import OUTPUT_NAMES, encode, make_session
from src.models.hf_loader import load_tokenizer, onnx_paths
from src.utils.common import ensure_dir, load_corpus, load_json, save_json, set_all_seeds, utc_now_iso

LENGTH_EDGES = [0, 8, 12, 16, 24, 10**6]
CLASS_NAMES = ["han", "hiragana", "katakana", "hangul", "latin", "digit", "other"]
THRESHOLDS = [0.5, 0.7, 0.9]
TERMINALS = set("。.!?！？．…」』）)”\"'")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def char_class(ch: str) -> str:
    code = ord(ch)
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
        return "han"
    if 0x3040 <= code <= 0x309F:
        return "hiragana"
    if 0x30A0 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF:
        return "katakana"
    if 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
        return "hangul"
    if ch.isascii() and ch.isalpha() or 0xFF21 <= code <= 0xFF3A or 0xFF41 <= code <= 0xFF5A:
        return "latin"
    if ch.isdigit():
        return "digit"
    return "other"


def class_fractions(text: str) -> dict[str, float]:
    chars = [c for c in text if not c.isspace()]
    total = max(len(chars), 1)
    counts = {name: 0 for name in CLASS_NAMES}
    for c in chars:
        counts[char_class(c)] += 1
    return {f"frac_{name}": counts[name] / total for name in CLASS_NAMES}


def is_punct_token(token: str) -> bool:
    core = token.replace("##", "")
    return len(core) > 0 and all(not ch.isalnum() for ch in core)


def squash(text: str) -> str:
    return "".join(text.split())


TERMINAL_MARK = {"ja": "。", "zh": "。", "ko": "."}


def diagnose_language(lang: str, cfg: dict[str, Any], smoke: bool, fidelity_dir: Path, threshold: float, rng: np.random.Generator) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta = cfg["languages"][lang]
    fp32_path, _ = onnx_paths(lang, cfg, smoke)
    if not Path(fp32_path).exists():
        raise FileNotFoundError(f"missing ONNX model {fp32_path}; run src.models.export_onnx first")
    tokenizer = load_tokenizer(lang, cfg, smoke)
    session = make_session(Path(fp32_path), cfg)

    frame = pd.read_parquet(fidelity_dir / "per_sentence_fidelity.parquet")
    ids = frame.loc[frame["language"] == lang, "sentence_id"].astype(int).tolist()
    corpus = load_corpus(meta["corpus_path"], cfg["corpus"]["text_column"])
    corpus = corpus.set_index(corpus["sentence_id"].astype(int))
    text_col = cfg["corpus"]["text_column"]
    unk_id = tokenizer.unk_token_id
    special = set(tokenizer.all_special_ids)

    sentence_rows: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for sid in ids:
        text = str(corpus.loc[sid, text_col])
        feed = encode(tokenizer, text, cfg["max_length"])
        _, logits = session.run(OUTPUT_NAMES, feed)
        input_ids = feed["input_ids"][0]
        inner = slice(1, len(input_ids) - 1)
        tokens = tokenizer.convert_ids_to_tokens(input_ids[inner].tolist())
        prob = sigmoid(logits[0][inner])
        n = len(tokens)
        if n == 0:
            continue
        n_unk = int((input_ids[inner] == unk_id).sum()) if unk_id is not None else 0
        n_cont = sum(1 for t in tokens if t.startswith("##"))
        n_punct = sum(1 for t in tokens if is_punct_token(t))
        decoded = tokenizer.decode(input_ids[inner].tolist(), skip_special_tokens=True)
        roundtrip_ok = squash(decoded) == squash(text) if n_unk == 0 else False
        flagged_tokens = prob > threshold
        row: dict[str, Any] = {
            "language": lang,
            "sentence_id": sid,
            "n_chars": len(text),
            "n_tokens": n,
            "n_unk": n_unk,
            "unk_fraction": n_unk / n,
            "continuation_fraction": n_cont / n,
            "punct_token_fraction": n_punct / n,
            "chars_per_token": len(text) / n,
            "roundtrip_lossless": bool(roundtrip_ok),
            "max_prob": float(prob.max()),
            "mean_prob": float(prob.mean()),
            "n_flagged_tokens": int(flagged_tokens.sum()),
            "flagged_fraction": float(flagged_tokens.mean()),
            "flagged": bool(flagged_tokens.any()),
            "argmax_position_relative": float(int(prob.argmax()) / max(n - 1, 1)),
            "argmax_is_first": bool(int(prob.argmax()) == 0),
            "argmax_is_last": bool(int(prob.argmax()) == n - 1),
            "argmax_is_unk": bool(tokens[int(prob.argmax())] == tokenizer.unk_token),
            "argmax_is_punct": bool(is_punct_token(tokens[int(prob.argmax())])),
            "argmax_is_continuation": bool(tokens[int(prob.argmax())].startswith("##")),
            "ends_terminal_punct": bool(text.strip()[-1:] in TERMINALS),
            "last_token": tokens[-1],
            "last_token_prob": float(prob[-1]),
            "last_token_flagged": bool(prob[-1] > threshold),
        }
        for thr in THRESHOLDS:
            row[f"flag_at_{thr}"] = bool((prob > thr).any())
        if text.strip()[-1:] not in TERMINALS:
            feed_cf = encode(tokenizer, text.rstrip() + TERMINAL_MARK[lang], cfg["max_length"])
            _, logits_cf = session.run(OUTPUT_NAMES, feed_cf)
            prob_cf = sigmoid(logits_cf[0][1:-1])
            row["cf_appended_max_prob"] = float(prob_cf.max())
            row["cf_appended_flagged"] = bool((prob_cf > threshold).any())
            row["cf_original_last_token_prob_after"] = float(prob_cf[-2]) if prob_cf.size > 1 else float("nan")
        else:
            row["cf_appended_max_prob"] = float("nan")
            row["cf_appended_flagged"] = float("nan")
            row["cf_original_last_token_prob_after"] = float("nan")
        row.update(class_fractions(text))
        sentence_rows.append(row)
        for pos, (tok, p) in enumerate(zip(tokens, prob)):
            token_rows.append({"language": lang, "token": tok, "prob": float(p), "flagged": bool(p > threshold), "is_first": pos == 0, "is_last": pos == n - 1})
        sample_rows.append(
            {
                "language": lang,
                "sentence_id": sid,
                "flagged": bool(flagged_tokens.any()),
                "text": text,
                "tokens": " ".join(tokens),
                "flagged_tokens": " ".join(f"{t}:{p:.2f}" for t, p in zip(tokens, prob) if p > threshold),
                "max_prob": float(prob.max()),
            }
        )

    sentences = pd.DataFrame(sentence_rows)
    tokens_df = pd.DataFrame(token_rows)
    samples = pd.DataFrame(sample_rows)

    token_table = (
        tokens_df.groupby("token")
        .agg(count=("prob", "size"), flagged=("flagged", "sum"), mean_prob=("prob", "mean"))
        .reset_index()
    )
    token_table["flag_rate"] = token_table["flagged"] / token_table["count"]
    token_table["language"] = lang
    token_table = token_table.sort_values(["flagged", "count"], ascending=False).head(40)

    flagged_idx = samples.index[samples["flagged"]].to_numpy()
    clear_idx = samples.index[~samples["flagged"]].to_numpy()
    pick = np.concatenate(
        [
            rng.choice(flagged_idx, size=min(15, flagged_idx.size), replace=False) if flagged_idx.size else np.array([], dtype=int),
            rng.choice(clear_idx, size=min(15, clear_idx.size), replace=False) if clear_idx.size else np.array([], dtype=int),
        ]
    )
    sample_out = samples.loc[np.sort(pick)].reset_index(drop=True)

    bins = pd.cut(sentences["n_tokens"], bins=LENGTH_EDGES, right=False)
    by_len = sentences.groupby(bins, observed=True)["flagged"].agg(["size", "mean"])
    summary: dict[str, Any] = {
        "language": lang,
        "n_sentences": int(len(sentences)),
        "threshold": threshold,
        "tokenizer_class": type(tokenizer).__name__,
        "vocab_size": int(len(tokenizer)),
        "n_chars_mean": float(sentences["n_chars"].mean()),
        "n_tokens_mean": float(sentences["n_tokens"].mean()),
        "n_tokens_median": float(sentences["n_tokens"].median()),
        "chars_per_token_mean": float(sentences["chars_per_token"].mean()),
        "unk_token_rate": float(sentences["n_unk"].sum() / sentences["n_tokens"].sum()),
        "sentences_with_unk_share": float((sentences["n_unk"] > 0).mean()),
        "continuation_token_share": float(sentences["continuation_fraction"].mean()),
        "roundtrip_lossless_share": float(sentences["roundtrip_lossless"].mean()),
        "flag_rate": float(sentences["flagged"].mean()),
        "flag_rate_given_unk": float(sentences.loc[sentences["n_unk"] > 0, "flagged"].mean()) if (sentences["n_unk"] > 0).any() else float("nan"),
        "flag_rate_given_no_unk": float(sentences.loc[sentences["n_unk"] == 0, "flagged"].mean()) if (sentences["n_unk"] == 0).any() else float("nan"),
        "max_prob_median": float(sentences["max_prob"].median()),
        "max_prob_p25": float(sentences["max_prob"].quantile(0.25)),
        "max_prob_p75": float(sentences["max_prob"].quantile(0.75)),
        "token_prob_mean": float(tokens_df["prob"].mean()),
        "token_flag_rate": float(tokens_df["flagged"].mean()),
        "flagged_sentences_argmax_unk_share": float(sentences.loc[sentences["flagged"], "argmax_is_unk"].mean()) if sentences["flagged"].any() else float("nan"),
        "flagged_sentences_argmax_punct_share": float(sentences.loc[sentences["flagged"], "argmax_is_punct"].mean()) if sentences["flagged"].any() else float("nan"),
        "flagged_sentences_argmax_last_share": float(sentences.loc[sentences["flagged"], "argmax_is_last"].mean()) if sentences["flagged"].any() else float("nan"),
        "flagged_sentences_argmax_first_share": float(sentences.loc[sentences["flagged"], "argmax_is_first"].mean()) if sentences["flagged"].any() else float("nan"),
        "flagged_sentences_argmax_continuation_share": float(sentences.loc[sentences["flagged"], "argmax_is_continuation"].mean()) if sentences["flagged"].any() else float("nan"),
        "spearman_flag_vs_tokens": float(stats.spearmanr(sentences["flagged"].astype(float), sentences["n_tokens"])[0]),
        "spearman_maxprob_vs_tokens": float(stats.spearmanr(sentences["max_prob"], sentences["n_tokens"])[0]),
        "spearman_maxprob_vs_unk_fraction": float(stats.spearmanr(sentences["max_prob"], sentences["unk_fraction"])[0]) if sentences["unk_fraction"].nunique() > 1 else float("nan"),
        "flag_rate_by_length": {str(k): {"n": int(v["size"]), "flag_rate": float(v["mean"])} for k, v in by_len.iterrows()},
    }
    ends = sentences["ends_terminal_punct"]
    summary["share_ends_terminal_punct"] = float(ends.mean())
    summary["flag_rate_ends_terminal_punct"] = float(sentences.loc[ends, "flagged"].mean()) if ends.any() else float("nan")
    summary["flag_rate_no_terminal_punct"] = float(sentences.loc[~ends, "flagged"].mean()) if (~ends).any() else float("nan")
    summary["n_ends_terminal_punct"] = int(ends.sum())
    summary["n_no_terminal_punct"] = int((~ends).sum())
    summary["last_token_flag_rate_no_terminal_punct"] = float(sentences.loc[~ends, "last_token_flagged"].mean()) if (~ends).any() else float("nan")
    summary["last_token_flag_rate_ends_terminal_punct"] = float(sentences.loc[ends, "last_token_flagged"].mean()) if ends.any() else float("nan")
    cf = sentences.loc[~ends]
    if len(cf):
        cf_flag = cf["cf_appended_flagged"].astype(bool)
        summary["counterfactual_n"] = int(len(cf))
        summary["counterfactual_flag_rate_before"] = float(cf["flagged"].mean())
        summary["counterfactual_flag_rate_after_append"] = float(cf_flag.mean())
        summary["counterfactual_cleared_share"] = float((cf["flagged"] & ~cf_flag).sum() / max(int(cf["flagged"].sum()), 1))
        summary["counterfactual_newly_flagged_share"] = float((~cf["flagged"] & cf_flag).sum() / max(int((~cf["flagged"]).sum()), 1))
        before = cf["flagged"].astype(bool)
        n_cleared = int((before & ~cf_flag).sum())
        n_new = int((~before & cf_flag).sum())
        summary["counterfactual_flagged_to_cleared"] = n_cleared
        summary["counterfactual_flagged_to_flagged"] = int((before & cf_flag).sum())
        summary["counterfactual_unflagged_to_flagged"] = n_new
        summary["counterfactual_unflagged_to_unflagged"] = int((~before & ~cf_flag).sum())
        summary["counterfactual_mcnemar_exact_p"] = float(stats.binomtest(n_cleared, n_cleared + n_new, 0.5).pvalue) if n_cleared + n_new > 0 else float("nan")
        both = cf[["max_prob", "cf_appended_max_prob"]].dropna()
        summary["counterfactual_maxprob_median_before"] = float(both["max_prob"].median())
        summary["counterfactual_maxprob_median_after"] = float(both["cf_appended_max_prob"].median())
        summary["counterfactual_wilcoxon_p"] = float(stats.wilcoxon(both["max_prob"], both["cf_appended_max_prob"]).pvalue) if (both["max_prob"] != both["cf_appended_max_prob"]).any() else float("nan")
    flagged_set = sentences["flagged"]
    summary["flagged_share_without_terminal_punct"] = float((~ends[flagged_set]).mean()) if flagged_set.any() else float("nan")
    if ends.nunique() > 1:
        a = sentences.loc[ends, "flagged"].astype(int)
        b = sentences.loc[~ends, "flagged"].astype(int)
        table = [[int(a.sum()), int(len(a) - a.sum())], [int(b.sum()), int(len(b) - b.sum())]]
        summary["fisher_p_terminal_punct"] = float(stats.fisher_exact(table)[1])
        summary["flag_rate_diff_no_minus_ends"] = float(b.mean() - a.mean())
    for thr in THRESHOLDS:
        summary[f"flag_rate_at_{thr}"] = float(sentences[f"flag_at_{thr}"].mean())
    for name in CLASS_NAMES:
        summary[f"mean_frac_{name}"] = float(sentences[f"frac_{name}"].mean())
    return summary, sentences, token_table, sample_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--phases-config", default="config/phases_config.json")
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--fidelity-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = load_json(args.config)
    phases = load_json(args.phases_config)
    set_all_seeds(cfg["seed"])
    threshold = float(phases["ablation"]["rtd_threshold"])
    fidelity_dir = Path(args.fidelity_dir or ("results/smoke/fidelity" if args.smoke_test else "results/tables/fidelity"))
    out_dir = ensure_dir(args.out_dir or ("results/smoke/diagnostics" if args.smoke_test else "results/tables/diagnostics"))
    rng = np.random.default_rng(cfg["seed"])

    summaries: list[dict[str, Any]] = []
    sentence_frames: list[pd.DataFrame] = []
    token_frames: list[pd.DataFrame] = []
    sample_frames: list[pd.DataFrame] = []
    for lang in args.languages:
        summary, sentences, token_table, samples = diagnose_language(lang, cfg, args.smoke_test, fidelity_dir, threshold, rng)
        summaries.append(summary)
        sentence_frames.append(sentences)
        token_frames.append(token_table)
        sample_frames.append(samples)
        print(
            f"{lang}: n={summary['n_sentences']} flag_rate={summary['flag_rate']:.3f} unk_rate={summary['unk_token_rate']:.4f} "
            f"sentences_with_unk={summary['sentences_with_unk_share']:.3f} roundtrip_lossless={summary['roundtrip_lossless_share']:.3f} "
            f"tokens_mean={summary['n_tokens_mean']:.2f} maxprob_median={summary['max_prob_median']:.3f}"
        )

    flat = pd.DataFrame([{k: v for k, v in s.items() if k != "flag_rate_by_length"} for s in summaries])
    flat.to_csv(out_dir / "flag_diagnostic_summary.csv", index=False)
    pd.concat(sentence_frames, ignore_index=True).to_csv(out_dir / "flag_diagnostic_sentences.csv", index=False)
    pd.concat(token_frames, ignore_index=True).to_csv(out_dir / "flag_diagnostic_top_tokens.csv", index=False)
    pd.concat(sample_frames, ignore_index=True).to_csv(out_dir / "flag_diagnostic_samples.csv", index=False, encoding="utf-8-sig")
    length_rows = []
    for s in summaries:
        for label, v in s["flag_rate_by_length"].items():
            length_rows.append({"language": s["language"], "token_bin": label, "n": v["n"], "flag_rate": v["flag_rate"]})
    pd.DataFrame(length_rows).to_csv(out_dir / "flag_diagnostic_by_length.csv", index=False)
    save_json(
        {
            "generated_at_utc": utc_now_iso(),
            "smoke_test": bool(args.smoke_test),
            "threshold": threshold,
            "model": "ONNX FP32",
            "source_sentences": str(fidelity_dir / "per_sentence_fidelity.parquet"),
            "per_language": summaries,
        },
        out_dir / "flag_diagnostic.json",
    )
    print(f"diagnostic written to {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
