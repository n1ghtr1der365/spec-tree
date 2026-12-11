"""Render a clean dark-theme Architecture Overview diagram for SpecTree (pure CPU)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def main() -> None:
    fig, ax = plt.subplots(figsize=(13.0, 4.2), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    boxes = [
        (
            0.35, 1.05, 2.65, 2.15, "#0ea5e9",
            "1. GPU Hardware Profiler",
            "• Measures T(k) plateau\n  (k=32 only +7.2% vs k=1)\n• Measures domain p(r)\n  (Code / Math / Prose)\n• Pure PyTorch, 0 gcc",
        ),
        (
            3.55, 1.05, 2.75, 2.15, "#8b5cf6",
            "2. Exact Tree DP Solver",
            "• O(N log N) Max-Heap DP\n  (= Brute-Force to 1e-12)\n• Builds 4-Tier Portfolio:\n  Ultra (Lin6) | Deep (D=6)\n  Bal (D=4) | Wide (D=3)",
        ),
        (
            6.85, 1.05, 2.75, 2.15, "#10b981",
            "3. CUDAGraph Engine",
            "• Pre-captured CUDA Graphs\n  + StaticCache (5.3× draft)\n• GPU-resident 2D masks\n• Single-pass 1.7B verify\n• In-place KV compaction",
        ),
        (
            10.15, 1.05, 2.55, 2.15, "#f59e0b",
            "4. Online EWMA Switch",
            "• Tracks live top-1 p₀\n• Hot-swaps active tree\n  in <0.01 ms (zero recompile)\n• Lossless greedy & T>0\n  rejection sampling",
        ),
    ]

    for x, y, w, h, color, title, body in boxes:
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.16",
            facecolor="#1e293b",
            edgecolor=color,
            linewidth=2.0,
        )
        ax.add_patch(rect)
        # Header bar accent
        hdr = FancyBboxPatch(
            (x, y + h - 0.46), w, 0.46,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=color,
            edgecolor=color,
            alpha=0.22,
            linewidth=0.0,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="center", color=color, fontsize=10.5, fontweight="bold")
        ax.text(x + 0.14, y + h - 0.62, body, ha="left", va="top", color="#e2e8f0", fontsize=8.8, linespacing=1.42)

    # Forward arrows between stages
    arrow_kw = dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#94a3b8", lw=2.0)
    for x0, x1 in [(3.08, 3.47), (6.38, 6.77), (9.68, 10.07)]:
        ax.annotate("", xy=(x1, 2.12), xytext=(x0, 2.12), arrowprops=arrow_kw)

    # Feedback loop arrow from Stage 4 -> Stage 3 (online hot-swap)
    ax.annotate(
        "",
        xy=(8.22, 0.96),
        xytext=(11.42, 0.96),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.55",
            color="#f59e0b",
            lw=2.0,
            connectionstyle="arc3,rad=0.22",
        ),
    )
    ax.text(
        9.82, 0.30,
        "Online Feedback Loop: hot-swap pre-captured CUDA-Graph tree (<0.01 ms)",
        ha="center", va="center", color="#fbbf24", fontsize=9.0, fontweight="bold",
    )

    ax.text(
        6.5, 3.78,
        "SpecTree Architecture — Hardware-Optimal Online Adaptive Tree Speculative Decoding",
        ha="center", va="center", color="#f8fafc", fontsize=13.0, fontweight="bold",
    )

    out_path = Path("media/spectree_architecture.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)
    print(f"[arch] Rendered {out_path}", flush=True)


if __name__ == "__main__":
    main()
