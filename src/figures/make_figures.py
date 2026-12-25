import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.figures.style import (
    BACKEND_COLORS,
    BACKEND_LABELS,
    BACKEND_ORDER,
    DOUBLE,
    LANG_COLORS,
    LANG_LABELS,
    LANGS,
    SINGLE,
    VARIANT_LABELS,
    VARIANT_ORDER,
    apply_style,
    panel_label,
    save_figure,
)
from src.utils.common import ensure_dir, save_json, utc_now_iso

STAGES = ["tok_ms", "h2d_ms", "fwd_ms", "d2h_ms", "post_ms"]
STAGE_LABELS = {"tok_ms": "tokenization", "h2d_ms": "host to device", "fwd_ms": "forward pass", "d2h_ms": "device to host", "post_ms": "post-processing"}
STAGE_COLORS = {"tok_ms": "#E69F00", "h2d_ms": "#F0E442", "fwd_ms": "#0072B2", "d2h_ms": "#56B4E9", "post_ms": "#999999"}


class Sources:
    def __init__(self) -> None:
        self.rows: list[dict[str, str]] = []

    def add(self, figure: str, source: str) -> None:
        self.rows.append({"figure": figure, "source": source})


def read_local(raw_dir: Path) -> pd.DataFrame:
    files = sorted((raw_dir / "local").glob("run*_local.csv"))
    if not files:
        raise FileNotFoundError(f"no local raw logs in {raw_dir / 'local'}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def sentence_medians(local: pd.DataFrame) -> pd.DataFrame:
    return local.groupby(["language", "backend", "sentence_id"], as_index=False)["total_ms"].median()


def figure_latency(local: pd.DataFrame, stats_dir: Path, out_dir: Path, src: Sources) -> list[str]:
    med = sentence_medians(local)
    paired = pd.read_csv(stats_dir / "local_paired_comparisons.csv")
    src.add("fig2_local_latency", "raw/local/run*_local.csv")
    src.add("fig2_local_latency", "tables/stats/local_paired_comparisons.csv")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.9), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    width = 0.15
    centers = np.arange(len(LANGS))
    for i, backend in enumerate(BACKEND_ORDER):
        xs, q50, lo, hi = [], [], [], []
        for j, lang in enumerate(LANGS):
            v = med[(med["language"] == lang) & (med["backend"] == backend)]["total_ms"].to_numpy()
            if v.size == 0:
                continue
            xs.append(centers[j] + (i - 2) * width)
            q50.append(np.median(v))
            lo.append(np.percentile(v, 5))
            hi.append(np.percentile(v, 95))
        xs, q50, lo, hi = map(np.asarray, (xs, q50, lo, hi))
        ax.bar(xs, q50, width=width * 0.92, color=BACKEND_COLORS[backend], label=BACKEND_LABELS[backend], zorder=3)
        ax.errorbar(xs, q50, yerr=[q50 - lo, hi - q50], fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.5, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(centers)
    ax.set_xticklabels([LANG_LABELS[l] for l in LANGS])
    ax.set_ylabel("End-to-end latency per sentence (ms)")
    ax.set_ylim(top=ax.get_ylim()[1] * 25)
    ax.legend(loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)
    panel_label(ax, "(a)")
    ax = axes[1]
    pairs = [("onnx_int8_cpu", "torch_cuda_fp32"), ("onnx_int8_cpu", "onnx_fp32_cpu"), ("onnx_int8_cpu", "torch_cpu_fp32")]
    labels = ["vs CUDA FP32", "vs ONNX FP32", "vs PyTorch CPU"]
    width = 0.25
    for j, lang in enumerate(LANGS):
        vals, lo, hi = [], [], []
        for cand, base in pairs:
            r = paired[(paired["language"] == lang) & (paired["faster_candidate"] == cand) & (paired["baseline"] == base)].iloc[0]
            vals.append(r["gm_ratio"])
            lo.append(r["gm_ratio"] - r["gm_ratio_lo"])
            hi.append(r["gm_ratio_hi"] - r["gm_ratio"])
        xs = np.arange(len(pairs)) + (j - 1) * width
        ax.bar(xs, vals, width=width * 0.92, color=LANG_COLORS[lang], label=LANG_LABELS[lang], zorder=3)
        ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.5, zorder=4)
    ax.axhline(1.0, color="#444444", linewidth=0.7)
    ax.set_xticks(np.arange(len(pairs)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Geometric-mean speedup of ONNX INT8 (x)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.22)
    ax.legend(loc="upper left", ncol=3, columnspacing=0.8, handlelength=1.2)
    ax.grid(axis="x", visible=False)
    panel_label(ax, "(b)")
    fig.tight_layout(w_pad=1.6)
    return save_figure(fig, out_dir, "fig2_local_latency")


def figure_stages(local: pd.DataFrame, stats_dir: Path, out_dir: Path, src: Sources) -> list[str]:
    src.add("fig3_stage_breakdown", "raw/local/run*_local.csv")
    src.add("fig3_stage_breakdown", "tables/stats/local_timing_boundary_sensitivity.csv")
    sens = pd.read_csv(stats_dir / "local_timing_boundary_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.9), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    backends = [b for b in BACKEND_ORDER if b != "tier1"]
    labels, bottoms = [], None
    positions = []
    pos = 0
    group_centers = []
    for lang in LANGS:
        start = pos
        for backend in backends:
            sub = local[(local["language"] == lang) & (local["backend"] == backend)]
            if sub.empty:
                continue
            means = [sub[s].median() for s in STAGES]
            bottom = 0.0
            for s, m in zip(STAGES, means):
                ax.bar(pos, m, bottom=bottom, color=STAGE_COLORS[s], width=0.85, zorder=3, label=STAGE_LABELS[s] if (lang == LANGS[0] and backend == backends[0]) else None)
                bottom += m
            positions.append(pos)
            labels.append(BACKEND_LABELS[backend].replace(" (", "\n("))
            pos += 1
        group_centers.append((start + pos - 1) / 2)
        pos += 0.8
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("Median per-stage time (ms)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)
    ax.legend(loc="upper left", ncol=3, columnspacing=0.8, handlelength=1.2, fontsize=6.3)
    ax.grid(axis="x", visible=False)
    for c, lang in zip(group_centers, LANGS):
        ax.text(c, ax.get_ylim()[1] * 1.02, LANG_LABELS[lang], ha="center", va="bottom", fontsize=8, color=LANG_COLORS[lang], fontweight="bold")
    panel_label(ax, "(a)")
    ax = axes[1]
    boundaries = [
        ("unified_total", "unified total\n(all stages)"),
        ("inference_only", "inference only"),
        ("asymmetric_gpu_total_vs_ort_forward_only", "asymmetric\n(GPU total vs\nORT forward)"),
    ]
    width = 0.25
    for j, lang in enumerate(LANGS):
        vals, lo, hi = [], [], []
        for key, _ in boundaries:
            r = sens[(sens["language"] == lang) & (sens["boundary"] == key)].iloc[0]
            vals.append(r["speedup_gm"])
            lo.append(r["speedup_gm"] - r["speedup_lo"])
            hi.append(r["speedup_hi"] - r["speedup_gm"])
        xs = np.arange(len(boundaries)) + (j - 1) * width
        ax.bar(xs, vals, width=width * 0.92, color=LANG_COLORS[lang], label=LANG_LABELS[lang], zorder=3)
        ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.5, zorder=4)
    ax.set_xticks(np.arange(len(boundaries)))
    ax.set_xticklabels([b[1] for b in boundaries], fontsize=6.5)
    ax.set_ylabel("INT8 speedup over CUDA FP32 (x)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.25)
    ax.legend(loc="upper left", ncol=3, columnspacing=0.8, handlelength=1.2)
    ax.grid(axis="x", visible=False)
    panel_label(ax, "(b)")
    fig.tight_layout(w_pad=1.6)
    return save_figure(fig, out_dir, "fig3_stage_breakdown")


def figure_http(stats_dir: Path, out_dir: Path, src: Sources) -> list[str]:
    conc = pd.read_csv(stats_dir / "http_concurrency.csv")
    src.add("fig5_http_concurrency", "tables/stats/http_concurrency.csv")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.7))
    styles = {"tier1": "-", "tier2": "--"}
    markers = {"tier1": "o", "tier2": "s"}
    for k, (col, ylabel, lo_col, hi_col) in enumerate(
        [
            ("throughput_rps", "Throughput (requests/s)", "throughput_lo", "throughput_hi"),
            ("latency_median_ms", "Median latency (ms)", None, None),
            ("latency_p95_ms", "p95 latency (ms)", None, None),
        ]
    ):
        ax = axes[k]
        for tier in ("tier1", "tier2"):
            for lang in LANGS:
                sub = conc[(conc["handler_mode"] == "async_blocking") & (conc["tier"] == tier) & (conc["language"] == lang)].sort_values("level")
                if sub.empty:
                    continue
                ax.plot(sub["level"], sub[col], styles[tier], marker=markers[tier], color=LANG_COLORS[lang], label=f"{LANG_LABELS[lang]} {'Tier-1' if tier == 'tier1' else 'Tier-2 INT8'}")
                if lo_col:
                    ax.fill_between(sub["level"], sub[lo_col], sub[hi_col], color=LANG_COLORS[lang], alpha=0.12, linewidth=0)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50])
        ax.set_xticklabels(["1", "5", "10", "25", "50"])
        ax.set_xlabel("Concurrent users")
        ax.set_ylabel(ylabel)
        if k > 0:
            ax.set_yscale("log")
        panel_label(ax, f"({'abc'[k]})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(w_pad=1.2)
    return save_figure(fig, out_dir, "fig5_http_concurrency")


def figure_handlers(stats_dir: Path, out_dir: Path, src: Sources) -> list[str]:
    conc = pd.read_csv(stats_dir / "http_concurrency.csv")
    src.add("figS1_handler_modes", "tables/stats/http_concurrency.csv")
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 4.6), sharex=True)
    for c, lang in enumerate(LANGS):
        for r, (col, ylabel) in enumerate([("throughput_rps", "Throughput (requests/s)"), ("latency_p95_ms", "p95 latency (ms)")]):
            ax = axes[r, c]
            for tier, ls in (("tier1", "-"), ("tier2", "--")):
                for mode, alpha, marker in (("async_blocking", 1.0, "o"), ("sync_threadpool", 0.55, "^")):
                    sub = conc[(conc["handler_mode"] == mode) & (conc["tier"] == tier) & (conc["language"] == lang)].groupby("level", as_index=False)[col].median()
                    ax.plot(sub["level"], sub[col], ls, marker=marker, color="#0072B2" if tier == "tier1" else "#D55E00", alpha=alpha, label=f"{'Tier-1' if tier == 'tier1' else 'Tier-2 INT8'}, {'async def' if mode == 'async_blocking' else 'def (thread pool)'}")
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 10, 25, 50])
            ax.set_xticklabels(["1", "5", "10", "25", "50"])
            if r == 1:
                ax.set_xlabel("Concurrent users")
                ax.set_yscale("log")
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 0:
                ax.set_title(LANG_LABELS[lang], color=LANG_COLORS[lang])
            panel_label(ax, f"({'abcdef'[r * 3 + c]})")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=1.2)
    return save_figure(fig, out_dir, "figS1_handler_modes")


def figure_hybrid(stats_dir: Path, out_dir: Path, src: Sources) -> list[str]:
    cells = pd.read_csv(stats_dir / "hybrid_cells_aggregate.csv")
    src.add("fig6_hybrid", "tables/stats/hybrid_cells_aggregate.csv")
    levels = sorted(cells["concurrency"].unique())
    fig, axes = plt.subplots(2, len(levels), figsize=(DOUBLE, 4.4), sharex=True)
    for c, level in enumerate(levels):
        for r, (col, ylabel) in enumerate([("latency_mean_ms", "Mean latency (ms)"), ("latency_p95_ms", "p95 latency (ms)")]):
            ax = axes[r, c]
            for lang in LANGS:
                sub = cells[(cells["language"] == lang) & (cells["concurrency"] == level)].sort_values("nominal_p")
                ax.plot(sub["nominal_p"] * 100, sub[col], marker="o", color=LANG_COLORS[lang], label=LANG_LABELS[lang])
            if r == 1:
                ax.set_xlabel("Requests escalated to Tier-2 (%)")
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 0:
                ax.set_title(f"{level} concurrent user{'s' if level > 1 else ''}")
            ax.set_xticks([0, 25, 50, 75, 100])
            panel_label(ax, f"({'abcdef'[r * len(levels) + c]})")
    axes[0, 0].legend(loc="upper left")
    fig.tight_layout()
    return save_figure(fig, out_dir, "fig6_hybrid")


def figure_fidelity(stats_dir: Path, fidelity_dir: Path, out_dir: Path, src: Sources) -> list[str]:
    per = pd.read_parquet(fidelity_dir / "per_sentence_fidelity.parquet")
    var = pd.read_csv(stats_dir / "ablation_variant_fidelity.csv")
    src.add("fig4_fidelity", "tables/fidelity/per_sentence_fidelity.parquet")
    src.add("fig4_fidelity", "tables/stats/ablation_variant_fidelity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 3.1), gridspec_kw={"width_ratios": [0.85, 1.55, 0.9]})
    ax = axes[0]
    data = [per.loc[per["language"] == l, "cos_token_mean"].to_numpy() for l in LANGS]
    parts = ax.violinplot(data, showmedians=True, showextrema=False, widths=0.8)
    for body, lang in zip(parts["bodies"], LANGS):
        body.set_facecolor(LANG_COLORS[lang])
        body.set_edgecolor("none")
        body.set_alpha(0.75)
    parts["cmedians"].set_color("#222222")
    parts["cmedians"].set_linewidth(1.0)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([LANG_LABELS[l] for l in LANGS], rotation=30, ha="right")
    ax.set_ylabel("Per-sentence token cosine, FP32 vs INT8")
    ax.grid(axis="x", visible=False)
    panel_label(ax, "(a)")
    for k, (mcol, lo, hi, ylabel, letter) in enumerate(
        [
            ("cos_mean", "cos_lo", "cos_hi", "Mean token cosine, FP32 vs INT8", "(b)"),
            ("flag_agreement", "flag_agreement_lo", "flag_agreement_hi", "Sentence flag agreement with FP32", "(c)"),
        ]
    ):
        ax = axes[k + 1]
        width = 0.26
        for j, lang in enumerate(LANGS):
            sub = var[var["language"] == lang].set_index("variant").reindex(VARIANT_ORDER)
            xs = np.arange(len(VARIANT_ORDER)) + (j - 1) * width
            ax.errorbar(sub[mcol], xs, xerr=[sub[mcol] - sub[lo], sub[hi] - sub[mcol]], fmt="o", color=LANG_COLORS[lang], label=LANG_LABELS[lang], markersize=3.5, elinewidth=0.9, capsize=1.5)
        ax.set_yticks(np.arange(len(VARIANT_ORDER)))
        if k == 0:
            ax.set_yticklabels([VARIANT_LABELS[v] for v in VARIANT_ORDER])
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_xlabel(ylabel, fontsize=7)
        ax.grid(axis="y", visible=False)
        if k == 0:
            ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62))
        panel_label(ax, letter)
    fig.tight_layout(w_pad=0.8)
    return save_figure(fig, out_dir, "fig4_fidelity")


def figure_threads(stats_dir: Path, out_dir: Path, src: Sources) -> list[str]:
    th = pd.read_csv(stats_dir / "ablation_thread_scaling.csv")
    src.add("fig7_thread_scaling", "tables/stats/ablation_thread_scaling.csv")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.5), sharey=True)
    for ax, lang in zip(axes, LANGS):
        for model, color, label in (("fp32", BACKEND_COLORS["onnx_fp32_cpu"], "ONNX FP32"), ("int8_default", BACKEND_COLORS["onnx_int8_cpu"], "ONNX INT8")):
            sub = th[(th["language"] == lang) & (th["model"] == model)].sort_values("threads")
            ax.plot(sub["threads"], sub["rep_median_mean_ms"], marker="o", color=color, label=label)
            ax.fill_between(sub["threads"], sub["rep_median_min_ms"], sub["rep_median_max_ms"], color=color, alpha=0.18, linewidth=0)
        ax.set_xscale("log", base=2)
        ticks = sorted(th["threads"].unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel("Intra-op threads")
        ax.set_title(LANG_LABELS[lang], color=LANG_COLORS[lang], fontweight="bold")
    axes[0].set_ylabel("Forward-pass latency (ms)")
    axes[2].legend(loc="upper right")
    for k, ax in enumerate(axes):
        panel_label(ax, f"({'abc'[k]})")
    fig.tight_layout(w_pad=1.0)
    return save_figure(fig, out_dir, "fig7_thread_scaling")


def figure_ecdf(local: pd.DataFrame, out_dir: Path, src: Sources) -> list[str]:
    med = sentence_medians(local)
    src.add("figS2_latency_ecdf", "raw/local/run*_local.csv")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.5), sharey=True)
    for ax, lang in zip(axes, LANGS):
        for backend in BACKEND_ORDER:
            v = np.sort(med[(med["language"] == lang) & (med["backend"] == backend)]["total_ms"].to_numpy())
            if v.size == 0:
                continue
            ax.plot(v, np.arange(1, v.size + 1) / v.size, color=BACKEND_COLORS[backend], label=BACKEND_LABELS[backend], linewidth=1.2)
        ax.set_xscale("log")
        ax.set_xlabel("Latency per sentence (ms)")
        ax.set_title(LANG_LABELS[lang], color=LANG_COLORS[lang], fontweight="bold")
    axes[0].set_ylabel("Cumulative share of sentences")
    for k, ax in enumerate(axes):
        panel_label(ax, f"({'abc'[k]})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=1.0)
    return save_figure(fig, out_dir, "figS2_latency_ecdf")


def figure_diagnostic(diag_dir: Path, out_dir: Path, src: Sources) -> list[str]:
    summary = pd.read_csv(diag_dir / "flag_diagnostic_summary.csv")
    by_len = pd.read_csv(diag_dir / "flag_diagnostic_by_length.csv")
    src.add("figS3_flag_diagnostic", "tables/diagnostics/flag_diagnostic_summary.csv")
    src.add("figS3_flag_diagnostic", "tables/diagnostics/flag_diagnostic_by_length.csv")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.6), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    ax = axes[0]
    ax.bar(range(len(LANGS)), [summary.set_index("language").loc[l, "flag_rate"] * 100 for l in LANGS], color=[LANG_COLORS[l] for l in LANGS], zorder=3)
    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels([LANG_LABELS[l] for l in LANGS])
    ax.set_ylabel("Sentences flagged by FP32 at 0.5 (%)")
    ax.grid(axis="x", visible=False)
    panel_label(ax, "(a)")
    ax = axes[1]
    ax.bar(range(len(LANGS)), [summary.set_index("language").loc[l, "unk_token_rate"] * 100 for l in LANGS], color=[LANG_COLORS[l] for l in LANGS], zorder=3)
    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels([LANG_LABELS[l] for l in LANGS])
    ax.set_ylabel("Unknown-token rate (% of tokens)")
    ax.grid(axis="x", visible=False)
    panel_label(ax, "(b)")
    ax = axes[2]
    bins = list(dict.fromkeys(by_len["token_bin"].tolist()))
    for lang in LANGS:
        sub = by_len[by_len["language"] == lang].set_index("token_bin").reindex(bins)
        ax.plot(range(len(bins)), sub["flag_rate"] * 100, marker="o", color=LANG_COLORS[lang], label=LANG_LABELS[lang])
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([b.replace("[", "").replace(")", "").replace(", 1000000", "+").replace(", ", "-") for b in bins], fontsize=6.5)
    ax.set_xlabel("Subword tokens per sentence")
    ax.set_ylabel("Sentences flagged (%)")
    ax.legend(loc="best")
    panel_label(ax, "(c)")
    fig.tight_layout(w_pad=1.2)
    return save_figure(fig, out_dir, "figS3_flag_diagnostic")


def figure_architecture(out_dir: Path, src: Sources) -> list[str]:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    src.add("fig1_architecture", "src/benchmarks/serving_app.py")
    fig, ax = plt.subplots(figsize=(DOUBLE, 3.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, lines, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", linewidth=1.2, edgecolor=color, facecolor="white"))
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=7, fontweight="bold", color=color)
        for i, line in enumerate(lines):
            ax.text(x + w / 2, y + h - 6.4 - i * 3.9, line, ha="center", va="top", fontsize=6.1, color="#222222")

    def arrow(x1, y1, x2, y2, label=None, color="#444444", lx=None, ly=None):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, linewidth=1.1, color=color))
        if label:
            ax.text(lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2 + 1.2, label, ha="center", va="bottom", fontsize=6.1, color=color)

    box(0.5, 16, 17, 26, "Client", ["POST /hybrid/{lang}", "text, request id,", "optional escalate", "flag"], "#0072B2")
    box(23, 34, 25, 14, "Tier 1: dictionary", ["MeCab (JA), Jieba (ZH),", "Kiwi (KO); always runs"], "#009E73")
    box(23, 1.5, 25, 22, "Escalation gate", ["forced flag (sweep), or", "natural policy: Tier-1", "length above P75 or", "unknown subword"], "#E69F00")
    box(56, 1.5, 20, 22, "Tier 2: ONNX INT8", ["CPU, ELECTRA-Small", "encoder plus", "replaced-token", "detection head"], "#D55E00")
    box(82, 14, 17.5, 28, "Response", ["escalated, reason", "tier1_ms, tier2_ms", "server_ms", "rtd_max", "n_tier1_tokens"], "#0072B2")
    arrow(18, 36, 22.5, 41, "always", "#009E73", lx=20, ly=44.5)
    arrow(18, 22, 22.5, 14, None, "#E69F00")
    arrow(48.5, 12.5, 55.5, 12.5, "escalate", "#D55E00", lx=52, ly=14)
    arrow(48.5, 42, 81.5, 36, "Tier-1 result", "#009E73", lx=66, ly=41)
    arrow(76.5, 20, 81.5, 24, "RTD score", "#D55E00", lx=71, ly=24.5)
    return save_figure(fig, out_dir, "fig1_architecture")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    root = Path(args.root)
    raw_dir = root / "raw"
    stats_dir = root / "tables" / "stats"
    fidelity_dir = root / "tables" / "fidelity"
    diag_dir = root / "tables" / "diagnostics"
    out_dir = ensure_dir(args.out_dir or root / "figures")
    if not (stats_dir / "key_numbers.csv").exists():
        print(f"statistics not found in {stats_dir}; run src.stats.run_stats first", file=sys.stderr)
        raise SystemExit(2)

    apply_style()
    src = Sources()
    local = read_local(raw_dir)
    written: list[str] = []
    written += figure_architecture(out_dir, src)
    written += figure_latency(local, stats_dir, out_dir, src)
    written += figure_stages(local, stats_dir, out_dir, src)
    written += figure_http(stats_dir, out_dir, src)
    written += figure_hybrid(stats_dir, out_dir, src)
    written += figure_fidelity(stats_dir, fidelity_dir, out_dir, src)
    written += figure_threads(stats_dir, out_dir, src)
    written += figure_handlers(stats_dir, out_dir, src)
    written += figure_ecdf(local, out_dir, src)
    if (diag_dir / "flag_diagnostic_summary.csv").exists():
        written += figure_diagnostic(diag_dir, out_dir, src)
    pd.DataFrame(src.rows).drop_duplicates().to_csv(out_dir / "figure_sources.csv", index=False)
    save_json({"generated_at_utc": utc_now_iso(), "dpi": 300, "files": written}, out_dir / "figures_meta.json")
    print(f"{len(written)} files written to {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
