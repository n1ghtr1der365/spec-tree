"""Render side-by-side animated live telemetry GIF for SpecTree (pure CPU).

Left panel:  Standard Eager PyTorch AR (~40.6 tok/s) streaming tokens.
Right panel: Adaptive SpecTree (~80.8 tok/s) streaming the exact same response.
Bottom:      Live morphing verification tree + EWMA acceptance-rate telemetry.
"""

from __future__ import annotations

import io
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _wrap_text(text: str, width: int = 44, max_lines: int = 11) -> str:
    lines: list[str] = []
    for raw in text.split("\n"):
        wrapped = textwrap.wrap(raw, width=width, replace_whitespace=False) or [""]
        lines.extend(wrapped)
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    return "\n".join(lines)


def _draw_tree(ax: plt.Axes, tree_dict: dict, active_name: str) -> None:
    parents, depths, ranks = tree_dict["parents"], tree_dict["depths"], tree_dict["ranks"]
    by_depth: dict[int, list[int]] = {}
    for i, d in enumerate(depths):
        by_depth.setdefault(d, []).append(i)
    coords: dict[int, tuple[float, float]] = {}
    for d, nodes in by_depth.items():
        m = len(nodes)
        xs = np.linspace(-m / 2.0, m / 2.0, m) if m > 1 else [0.0]
        for x, nid in zip(xs, nodes):
            coords[nid] = (float(x), -float(d))

    regime_accent = {"deep": "#38bdf8", "balanced": "#a78bfa", "wide": "#f472b6"}[active_name]
    rank_colors = ["#38bdf8", "#a78bfa", "#f472b6", "#fbbf24"]

    for i in range(1, len(parents)):
        x0, y0 = coords[parents[i]]
        x1, y1 = coords[i]
        ax.plot([x0, x1], [y0, y1], color="#64748b", lw=1.1, zorder=1)
    for i in range(len(parents)):
        x, y = coords[i]
        c = "#10b981" if i == 0 else rank_colors[min(ranks[i], len(rank_colors) - 1)]
        ax.scatter([x], [y], s=75 if i == 0 else 42, color=c, edgecolors="#0f172a", lw=0.7, zorder=2)

    ax.set_title(
        f"Active CUDA-Graph Tree: {active_name.upper()} (N={tree_dict['size']}, D={tree_dict['max_depth']})",
        color=regime_accent,
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(-6.6, 0.7)
    for sp in ax.spines.values():
        sp.set_edgecolor(regime_accent)
        sp.set_linewidth(1.5)


def main() -> None:
    demo = json.loads(Path("results/demo_trace.json").read_text(encoding="utf-8"))
    trace = demo["adaptive_trace"]
    portfolio = demo["portfolio"]

    # Reconstruct full token text stream from adaptive trace (identical text for both!)
    full_text = "".join(s["text"] for s in trace)
    n_tok = trace[-1]["total_tokens"]
    adap_total_s = trace[-1]["t_ms"] / 1000.0
    eager_total_s = n_tok / 40.6  # True benchmark Eager AR speed (40.6 tok/s)

    # Render ~55 frames spanning 0 -> eager_total_s + 0.8s hold at end
    n_frames = 56
    times_s = list(np.linspace(0.0, eager_total_s, n_frames - 8)) + [eager_total_s] * 8

    frames: list[Image.Image] = []
    for t_s in times_s:
        t_ms = t_s * 1000.0

        # Adaptive state at time t_ms
        adap_steps = [s for s in trace if s["t_ms"] <= t_ms]
        if adap_steps:
            cur = adap_steps[-1]
            adap_text = "".join(s["text"] for s in adap_steps)
            adap_tok = cur["total_tokens"]
            active_name = cur["active_tree"]
            ewma_vals = [s["ewma_p0"] for s in adap_steps]
            step_xs = [s["step"] for s in adap_steps]
        else:
            adap_text = ""
            adap_tok = 0
            active_name = "balanced"
            ewma_vals = [0.72]
            step_xs = [0]

        adap_done = t_s >= adap_total_s
        eager_tok = min(n_tok, int(t_s * 40.6))
        eager_chars = int(len(full_text) * (eager_tok / max(n_tok, 1)))
        eager_text = full_text[:eager_chars]
        eager_done = eager_tok >= n_tok

        fig = plt.figure(figsize=(11.0, 6.2), facecolor="#0f172a")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.30, wspace=0.14)

        ax_l = fig.add_subplot(gs[0, 0])
        ax_r = fig.add_subplot(gs[0, 1])
        ax_tree = fig.add_subplot(gs[1, 0])
        ax_ewma = fig.add_subplot(gs[1, 1])

        for ax in (ax_l, ax_r, ax_tree, ax_ewma):
            ax.set_facecolor("#1e293b")

        # Top-Left: Standard Eager PyTorch
        ax_l.set_xticks([])
        ax_l.set_yticks([])
        l_badge = f"DONE ({eager_total_s:.2f}s)" if eager_done else f"{eager_tok:3d}/{n_tok} tok"
        ax_l.set_title(f"Standard PyTorch AR (40.6 tok/s)  |  {l_badge}", color="#f87171", fontsize=10, fontweight="bold")
        ax_l.text(
            0.03, 0.94, _wrap_text(eager_text + ("" if eager_done else "▌")),
            transform=ax_l.transAxes, va="top", ha="left",
            fontfamily="monospace", fontsize=8.3, color="#e2e8f0",
        )
        for sp in ax_l.spines.values():
            sp.set_edgecolor("#475569")

        # Top-Right: Adaptive SpecTree
        ax_r.set_xticks([])
        ax_r.set_yticks([])
        r_badge = f"DONE in {adap_total_s:.2f}s! ({demo['adaptive_tps']:.1f} tok/s)" if adap_done else f"{adap_tok:3d}/{n_tok} tok"
        ax_r.set_title(f"Adaptive SpecTree (Ours)  |  {r_badge}", color="#10b981", fontsize=10, fontweight="bold")
        ax_r.text(
            0.03, 0.94, _wrap_text(adap_text + ("" if adap_done else "▌")),
            transform=ax_r.transAxes, va="top", ha="left",
            fontfamily="monospace", fontsize=8.3, color="#ecfdf5",
        )
        for sp in ax_r.spines.values():
            sp.set_edgecolor("#10b981" if adap_done else "#38bdf8")
            sp.set_linewidth(2.0 if adap_done else 1.2)

        # Bottom-Left: Active Morphing Verification Tree
        _draw_tree(ax_tree, portfolio[active_name], active_name)

        # Bottom-Right: Live EWMA Acceptance Telemetry
        ax_ewma.plot(step_xs, ewma_vals, "o-", color="#f8fafc", lw=2.0, ms=4)
        ax_ewma.axhline(0.84, color="#38bdf8", ls="--", lw=1.0, alpha=0.8)
        ax_ewma.axhline(0.70, color="#f472b6", ls="--", lw=1.0, alpha=0.8)
        ax_ewma.set_xlim(0, len(trace) + 1)
        ax_ewma.set_ylim(0.35, 1.02)
        ax_ewma.set_title(f"Online Top-1 Acceptance EWMA (t = {t_s:.2f}s)", color="#e2e8f0", fontsize=9.5, fontweight="bold")
        ax_ewma.set_xlabel("Verification Step", color="#cbd5e1", fontsize=8.5)
        ax_ewma.set_ylabel("p₀ estimate", color="#cbd5e1", fontsize=8.5)
        ax_ewma.tick_params(colors="#cbd5e1", labelsize=8)
        ax_ewma.grid(True, color="#334155", alpha=0.5)
        for sp in ax_ewma.spines.values():
            sp.set_edgecolor("#475569")

        fig.suptitle(
            "SpecTree — Online Adaptive Tree Speculative Decoding on RTX 4060 (SmolLM2-135M → 1.7B)",
            color="#f8fafc", fontsize=11.5, fontweight="bold", y=0.97,
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=115)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE))

    out_path = Path("media/demo_spectree_live.gif")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=110,
        loop=0,
        optimize=True,
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[gif] Rendered {out_path} ({len(frames)} frames, {size_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
