import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.figures.style import BACKEND_COLORS, DOUBLE, LANG_COLORS, LANG_LABELS, LANGS, apply_style, panel_label, save_figure

FAMILIES = ["onnx_int8_cpu", "onnx_fp32_cpu", "torch_cuda_fp32"]
FAMILY_SHORT = {"onnx_int8_cpu": "INT8", "onnx_fp32_cpu": "FP32", "torch_cuda_fp32": "CUDA"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    results = Path(args.results_dir)
    stats_dir = results / "tables" / "stats"
    out_dir = Path(args.out_dir) if args.out_dir else results / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = pd.read_csv(stats_dir / "tuned_block_medians.csv")
    ratios = pd.read_csv(stats_dir / "tuned_run_ratios.csv")
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 5.0))
    positions = []
    for i, family in enumerate(FAMILIES):
        for j, config in enumerate(("fixed", "tuned")):
            positions.append((family, config, i * 3.4 + j * 1.2))
    for k, lang in enumerate(LANGS):
        ax = axes[0, k]
        for family, config, x in positions:
            sub = blocks[(blocks["language"] == lang) & (blocks["family"] == family) & (blocks["config"] == config)].sort_values("run_id")
            jitter = np.linspace(-0.25, 0.25, len(sub))
            color = BACKEND_COLORS[family]
            normal = ~sub["slow"].to_numpy()
            ax.scatter(x + jitter[normal], sub["median_ms"].to_numpy()[normal], s=14, color=color, alpha=0.9, linewidths=0)
            ax.scatter(x + jitter[~normal], sub["median_ms"].to_numpy()[~normal], s=22, facecolors="none", edgecolors="#B00020", linewidths=1.0)
        ax.set_xticks([p[2] for p in positions])
        ax.set_xticklabels(["14" if p[1] == "fixed" else "tuned" for p in positions], fontsize=6.5)
        for i, family in enumerate(FAMILIES):
            ax.text(i * 3.4 + 0.6, -0.17, FAMILY_SHORT[family], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, fontweight="bold")
        ax.set_ylabel("Block median latency (ms)" if k == 0 else "")
        ax.set_title(LANG_LABELS[lang], color=LANG_COLORS[lang], fontweight="bold")
        ax.set_ylim(0, 12)
        panel_label(ax, f"({'abc'[k]})")
    for k, lang in enumerate(LANGS):
        ax = axes[1, k]
        for j, config in enumerate(("fixed", "tuned")):
            sub = ratios[(ratios["language"] == lang) & (ratios["config"] == config) & (ratios["comparison"] == "INT8 over CUDA")].sort_values("run_id")
            jitter = np.linspace(-0.2, 0.2, len(sub))
            slow = sub["slow_cuda_block"].to_numpy()
            ax.scatter(j + jitter[~slow], sub["ratio"].to_numpy()[~slow], s=16, color=LANG_COLORS[lang], linewidths=0)
            ax.scatter(j + jitter[slow], sub["ratio"].to_numpy()[slow], s=24, facecolors="none", edgecolors="#B00020", linewidths=1.0)
            kept = sub.loc[~sub["slow_cuda_block"], "ratio"]
            ax.hlines(kept.mean(), j - 0.32, j + 0.32, color="#333333", linewidth=1.2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["14 threads", "tuned threads"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 10)
        ax.set_ylabel("INT8 over CUDA, per-run ratio" if k == 0 else "")
        panel_label(ax, f"({'def'[k]})")
    handle_normal = plt.Line2D([], [], marker="o", linestyle="", color="#555555", markersize=4, label="run")
    handle_slow = plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="none", markeredgecolor="#B00020", markersize=5, label="run with slow CUDA block")
    handle_mean = plt.Line2D([], [], color="#333333", linewidth=1.2, label="mean of runs without slow CUDA block")
    fig.legend(handles=[handle_normal, handle_slow, handle_mean], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(h_pad=1.4, w_pad=1.0, rect=(0, 0.03, 1, 1))
    for path in save_figure(fig, out_dir, "fig8_tuned_rerun"):
        print(path)


if __name__ == "__main__":
    main()
