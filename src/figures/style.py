import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANG_COLORS = {"ja": "#0072B2", "zh": "#D55E00", "ko": "#009E73"}
LANG_LABELS = {"ja": "Japanese", "zh": "Chinese", "ko": "Korean"}
BACKEND_COLORS = {
    "tier1": "#CC79A7",
    "onnx_int8_cpu": "#009E73",
    "onnx_fp32_cpu": "#56B4E9",
    "torch_cuda_fp32": "#E69F00",
    "torch_cpu_fp32": "#7F7F7F",
}
BACKEND_LABELS = {
    "tier1": "Tier-1 parser",
    "onnx_int8_cpu": "ONNX INT8 (CPU)",
    "onnx_fp32_cpu": "ONNX FP32 (CPU)",
    "torch_cuda_fp32": "PyTorch FP32 (CUDA)",
    "torch_cpu_fp32": "PyTorch FP32 (CPU)",
}
BACKEND_ORDER = ["tier1", "onnx_int8_cpu", "onnx_fp32_cpu", "torch_cuda_fp32", "torch_cpu_fp32"]
LANGS = ["ja", "zh", "ko"]
VARIANT_LABELS = {
    "default": "default",
    "reduce_range": "reduce range",
    "per_channel": "per-channel",
    "per_channel_reduce_range": "per-channel + reduce range",
    "exclude_ffn_out": "exclude FFN out",
    "per_channel_exclude_ffn_out": "per-channel + exclude FFN out",
}
VARIANT_ORDER = list(VARIANT_LABELS)
DOUBLE = 7.2
SINGLE = 3.5


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "lines.linewidth": 1.4,
            "lines.markersize": 4,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.grid": True,
            "grid.color": "#DDDDDD",
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
        }
    )


def panel_label(ax, text: str) -> None:
    ax.text(-0.02, 1.06, text, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="right")


def save_figure(fig, out_dir, name: str) -> list[str]:
    paths = []
    for ext in ("png", "pdf"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=300)
        paths.append(str(path))
    plt.close(fig)
    return paths
