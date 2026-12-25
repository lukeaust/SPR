"""Generate the SPR framework figure with Matplotlib only."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "results/paper/figures"
OUTPUT_PDF = FIGURE_DIR / "fig1_framework_spr.pdf"
OUTPUT_PNG = FIGURE_DIR / "fig1_framework_spr.png"


def _box(ax, xy, width, height, text, facecolor, edgecolor="#25344a", fontsize=9.5):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.2,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=fontsize)
    return patch


def _arrow(ax, start, end, color="#3d4f66", style="-|>", linewidth=1.3):
    arrow = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=12, linewidth=linewidth, color=color)
    ax.add_patch(arrow)


def main() -> int:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.03, 0.94, "Training", fontsize=12, fontweight="bold", color="#25344a")
    ax.text(0.03, 0.255, "Inference", fontsize=12, fontweight="bold", color="#25344a")
    ax.plot([0.03, 0.97], [0.30, 0.30], color="#b9c1ca", linewidth=1.0, linestyle="--")

    _box(ax, (0.06, 0.68), 0.18, 0.14, "Observed event prefix\n+ elapsed-time features", "#e8f1fb")
    _box(ax, (0.33, 0.68), 0.18, 0.14, "GRU remaining-time\n predictor", "#dcefe3")
    _box(ax, (0.60, 0.68), 0.16, 0.14, "Predicted\n remaining time", "#f8ead5")
    _box(ax, (0.80, 0.68), 0.14, 0.14, "Task loss\n $L_{task}$", "#f4dddd")
    _arrow(ax, (0.24, 0.75), (0.33, 0.75))
    _arrow(ax, (0.51, 0.75), (0.60, 0.75))
    _arrow(ax, (0.76, 0.75), (0.80, 0.75))

    _box(ax, (0.29, 0.50), 0.22, 0.11, "Temporal monotonicity\n $L_{mono}$", "#eee4f5")
    _box(ax, (0.56, 0.50), 0.22, 0.11, "Historical boundary\n $L_{bound}$", "#e4eef4")
    _arrow(ax, (0.68, 0.68), (0.67, 0.61), color="#65758a")
    _arrow(ax, (0.68, 0.68), (0.46, 0.61), color="#65758a")

    _box(
        ax,
        (0.35, 0.34),
        0.40,
        0.10,
        "$L = L_{task} + \\lambda_{mono}L_{mono} + \\lambda_{bound}L_{bound}$",
        "#fff4cc",
        fontsize=10,
    )
    _arrow(ax, (0.87, 0.68), (0.70, 0.44), color="#65758a")
    _arrow(ax, (0.40, 0.50), (0.46, 0.44), color="#65758a")
    _arrow(ax, (0.67, 0.50), (0.64, 0.44), color="#65758a")

    _box(ax, (0.08, 0.07), 0.22, 0.13, "Observed event prefix", "#e8f1fb")
    _box(ax, (0.39, 0.07), 0.22, 0.13, "Trained GRU predictor", "#dcefe3")
    _box(ax, (0.70, 0.07), 0.22, 0.13, "Remaining-time estimate", "#f8ead5")
    _arrow(ax, (0.30, 0.135), (0.39, 0.135))
    _arrow(ax, (0.61, 0.135), (0.70, 0.135))
    ax.text(0.50, 0.012, "Soft priors affect parameter learning; inference uses the unchanged predictor.", ha="center", fontsize=9, color="#4a5665")

    fig.savefig(OUTPUT_PDF, bbox_inches="tight", metadata={"Creator": "src.analysis.build_framework_figure"})
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {OUTPUT_PDF} and {OUTPUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
