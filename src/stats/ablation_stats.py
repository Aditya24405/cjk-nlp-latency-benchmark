from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.stats.common import (
    KeyNumbers,
    Paths,
    bootstrap_stat,
    cliffs_delta,
    fmt_p,
    holm_adjust,
    mcnemar_exact,
    paired_ratio_summary,
    save_table,
    spearman_with_ci,
    wilcoxon_paired,
    wilson_interval,
)


def variant_fidelity(paths: Paths, threshold: float, n_boot: int, seed: int, keys: KeyNumbers) -> pd.DataFrame:
    df = pd.read_csv(paths.raw / "ablation" / "int8_variant_sentences.csv", dtype={"sentence_id": str})
    rows = []
    for lang, lg in df.groupby("language", sort=False):
        default = lg[lg["variant"] == "default"].set_index("sentence_id")
        for variant, g in lg.groupby("variant", sort=False):
            g = g.set_index("sentence_id")
            cos = g["cos_token_mean"].to_numpy()
            flag_ref = (g["score_fp32"] >= threshold).to_numpy()
            flag_var = (g["score_variant"] >= threshold).to_numpy()
            agree = int((flag_ref == flag_var).sum())
            lo_a, hi_a = wilson_interval(agree, len(g))
            mean_lo, mean_hi = bootstrap_stat(cos, np.mean, n_boot, seed)
            l2_lo, l2_hi = bootstrap_stat(g["rel_l2"].to_numpy(), np.mean, n_boot, seed + 1)
            row = {
                "language": lang,
                "variant": variant,
                "n": int(len(g)),
                "cos_mean": float(cos.mean()),
                "cos_lo": mean_lo,
                "cos_hi": mean_hi,
                "cos_median": float(np.median(cos)),
                "cos_p05": float(np.percentile(cos, 5)),
                "cos_min": float(cos.min()),
                "rel_l2_mean": float(g["rel_l2"].mean()),
                "rel_l2_lo": l2_lo,
                "rel_l2_hi": l2_hi,
                "flag_agreement": agree / len(g),
                "flag_agreement_lo": lo_a,
                "flag_agreement_hi": hi_a,
                "score_spearman": float(stats.spearmanr(g["score_fp32"], g["score_variant"]).statistic),
            }
            if variant != "default":
                both = g.join(default, rsuffix="_default", how="inner")
                diff = both["cos_token_mean"] - both["cos_token_mean_default"]
                dlo, dhi = bootstrap_stat(diff.to_numpy(), np.mean, n_boot, seed + 2)
                wil = wilcoxon_paired(diff.to_numpy())
                ref = (both["score_fp32"] >= threshold).to_numpy()
                right_var = ((both["score_variant"] >= threshold).to_numpy() == ref)
                right_def = ((both["score_variant_default"] >= threshold).to_numpy() == ref)
                b = int((right_var & ~right_def).sum())
                c = int((~right_var & right_def).sum())
                row.update(
                    {
                        "delta_cos_vs_default": float(diff.mean()),
                        "delta_cos_lo": dlo,
                        "delta_cos_hi": dhi,
                        "wilcoxon_p": wil["p"],
                        "rank_biserial": wil["rank_biserial"],
                        "mcnemar_variant_only_correct": b,
                        "mcnemar_default_only_correct": c,
                        "mcnemar_p": mcnemar_exact(b, c),
                    }
                )
            rows.append(row)
            base = f"ablation.{lang}.{variant}"
            keys.set(f"{base}.cos_mean", row["cos_mean"])
            keys.set(f"{base}.cos_lo", mean_lo)
            keys.set(f"{base}.cos_hi", mean_hi)
            keys.set(f"{base}.rel_l2_mean", row["rel_l2_mean"])
            keys.set(f"{base}.flag_agreement", row["flag_agreement"])
    out = pd.DataFrame(rows)
    for col in ("wilcoxon_p", "mcnemar_p"):
        mask = out[col].notna()
        adj = holm_adjust(out.loc[mask, col].tolist())
        out[f"{col}_holm"] = np.nan
        out.loc[mask, f"{col}_holm"] = adj
        out[f"{col}_text"] = [fmt_p(p) for p in out[col]]
        out[f"{col}_holm_text"] = [fmt_p(p) for p in out[f"{col}_holm"]]
    return out


def variant_latency_note(paths: Paths) -> pd.DataFrame:
    v = pd.read_csv(paths.tables / "ablation" / "int8_variants.csv")
    keep = v[["language", "variant", "size_mb", "fwd_ms_median", "fwd_ms_p95"]].copy()
    keep["latency_replicated"] = False
    return keep


def thread_scaling(paths: Paths, n_boot: int, seed: int, keys: KeyNumbers) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(paths.raw / "ablation" / "thread_scaling_raw.csv")
    rep_medians = df.groupby(["language", "model", "threads", "rep"])["fwd_ms"].median().reset_index()
    summary_rows = []
    for (lang, model, threads), g in rep_medians.groupby(["language", "model", "threads"]):
        vals = g["fwd_ms"].to_numpy()
        summary_rows.append(
            {
                "language": lang,
                "model": model,
                "threads": int(threads),
                "n_reps": int(len(vals)),
                "rep_median_mean_ms": float(vals.mean()),
                "rep_median_min_ms": float(vals.min()),
                "rep_median_max_ms": float(vals.max()),
                "rep_cv": float(vals.std(ddof=1) / vals.mean()) if len(vals) > 1 else float("nan"),
            }
        )
    summary = pd.DataFrame(summary_rows)
    sentence_level = df.groupby(["language", "model", "threads", "iteration"])["fwd_ms"].median().reset_index()
    test_rows = []
    for (lang, model), g in summary.groupby(["language", "model"]):
        best = g.loc[g["rep_median_mean_ms"].idxmin()]
        keys.set(f"ablation.threads.{lang}.{model}.best_threads", int(best["threads"]))
        keys.set(f"ablation.threads.{lang}.{model}.best_ms", float(best["rep_median_mean_ms"]))
        thread_values = sorted(g["threads"].unique())
        low, high = thread_values[0], thread_values[-1]
        comparisons = [(model, low, high), (model, int(best["threads"]), high)]
        for m, t_a, t_b in comparisons:
            if t_a == t_b:
                continue
            a = sentence_level[(sentence_level["language"] == lang) & (sentence_level["model"] == m) & (sentence_level["threads"] == t_a)].set_index("iteration")["fwd_ms"]
            b = sentence_level[(sentence_level["language"] == lang) & (sentence_level["model"] == m) & (sentence_level["threads"] == t_b)].set_index("iteration")["fwd_ms"]
            pair = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
            s = paired_ratio_summary(pair["a"], pair["b"], n_boot, seed)
            test_rows.append({"language": lang, "model": m, "threads_a": int(t_a), "threads_b": int(t_b), **s})
            keys.set(f"ablation.threads.{lang}.{m}.t{t_a}_vs_t{t_b}.gm_ratio_b_over_a", s["gm_ratio"])
    tests = pd.DataFrame(test_rows)
    if len(tests):
        tests["wilcoxon_p_holm"] = holm_adjust(tests["wilcoxon_p"].tolist())
        tests["wilcoxon_p_text"] = [fmt_p(p) for p in tests["wilcoxon_p"]]
        tests["wilcoxon_p_holm_text"] = [fmt_p(p) for p in tests["wilcoxon_p_holm"]]
    return summary, tests


def cross_language_fidelity(paths: Paths, n_boot: int, seed: int, keys: KeyNumbers) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(paths.tables / "fidelity" / "per_sentence_fidelity.parquet")
    rows = []
    for lang, g in df.groupby("language", sort=False):
        cos = g["cos_token_mean"].to_numpy()
        lo, hi = bootstrap_stat(cos, np.mean, n_boot, seed)
        flag_agree = int((g["rtd_any_replaced_fp32"] == g["rtd_any_replaced_int8"]).sum())
        a_lo, a_hi = wilson_interval(flag_agree, len(g))
        sp = spearman_with_ci(g["cos_token_mean"], g["n_tokens"])
        rows.append(
            {
                "language": lang,
                "n": int(len(g)),
                "cos_mean": float(cos.mean()),
                "cos_lo": lo,
                "cos_hi": hi,
                "cos_median": float(np.median(cos)),
                "cos_p05": float(np.percentile(cos, 5)),
                "cos_min": float(cos.min()),
                "rel_l2_mean": float(g["hidden_rel_l2"].mean()),
                "flag_agreement": flag_agree / len(g),
                "flag_agreement_lo": a_lo,
                "flag_agreement_hi": a_hi,
                "flag_rate_fp32": float(g["rtd_any_replaced_fp32"].mean()),
                "flag_rate_int8": float(g["rtd_any_replaced_int8"].mean()),
                "score_pearson": float(np.corrcoef(g["score_fp32"], g["score_int8"])[0, 1]),
                "cos_vs_length_rho": sp["rho"],
                "cos_vs_length_lo": sp["lo"],
                "cos_vs_length_hi": sp["hi"],
            }
        )
        keys.set(f"fidelity.{lang}.cos_mean", float(cos.mean()))
        keys.set(f"fidelity.{lang}.cos_lo", lo)
        keys.set(f"fidelity.{lang}.cos_hi", hi)
        keys.set(f"fidelity.{lang}.flag_agreement", flag_agree / len(g))
        keys.set(f"fidelity.{lang}.rel_l2_mean", float(g["hidden_rel_l2"].mean()))
    groups = [g["cos_token_mean"].to_numpy() for _, g in df.groupby("language", sort=False)]
    kw = stats.kruskal(*groups) if len(groups) > 1 else None
    if kw is not None:
        keys.set("fidelity.kruskal_h", float(kw.statistic))
        keys.set("fidelity.kruskal_p", float(kw.pvalue))
    pair_rows = []
    langs = list(df["language"].unique())
    for i in range(len(langs)):
        for j in range(i + 1, len(langs)):
            a = df.loc[df["language"] == langs[i], "cos_token_mean"]
            b = df.loc[df["language"] == langs[j], "cos_token_mean"]
            res = cliffs_delta(a, b)
            pair_rows.append({"language_a": langs[i], "language_b": langs[j], "cliffs_delta_a_vs_b": res["delta"], "p": res["p"]})
    pairs = pd.DataFrame(pair_rows)
    if len(pairs):
        pairs["p_holm"] = holm_adjust(pairs["p"].tolist())
        pairs["p_text"] = [fmt_p(p) for p in pairs["p"]]
        pairs["p_holm_text"] = [fmt_p(p) for p in pairs["p_holm"]]
        for r in pairs.itertuples():
            keys.set(f"fidelity.cliffs_delta.{r.language_a}_vs_{r.language_b}", r.cliffs_delta_a_vs_b)
    return pd.DataFrame(rows), pairs


def run(paths: Paths, threshold: float, n_boot: int, seed: int, keys: KeyNumbers) -> dict[str, Any]:
    save_table(variant_fidelity(paths, threshold, n_boot, seed, keys), paths.out, "ablation_variant_fidelity.csv")
    save_table(variant_latency_note(paths), paths.out, "ablation_variant_latency_unreplicated.csv")
    summary, tests = thread_scaling(paths, n_boot, seed + 10, keys)
    save_table(summary, paths.out, "ablation_thread_scaling.csv")
    save_table(tests, paths.out, "ablation_thread_tests.csv")
    fid, pairs = cross_language_fidelity(paths, n_boot, seed + 20, keys)
    save_table(fid, paths.out, "fidelity_by_language.csv")
    save_table(pairs, paths.out, "fidelity_language_pairs.csv")
    return {"variants": True}
