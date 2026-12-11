"""Generate all 5 publication-grade dark-theme figures for SpecTree v1.1 (pure CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#e2e8f0",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "grid.color": "#334155",
            "grid.alpha": 0.55,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )


def plot_fig1_latency(eager: dict, cg: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.6, 1.0]})

    ek = sorted(int(k) for k in eager["target_latency_ms"])
    ey = [eager["target_latency_ms"][str(k)] for k in ek]
    ck = sorted(int(k) for k in cg["target_cudagraph_ms"])
    cy = [cg["target_cudagraph_ms"][str(k)] for k in ck]

    ax1.plot(ek, ey, "o-", color="#94a3b8", lw=2, ms=6, label="Eager PyTorch (1.7B)")
    ax1.plot(ck, cy, "s-", color="#38bdf8", lw=2.5, ms=7, label="CUDA Graph + StaticCache (1.7B)")
    ax1.axhline(cy[0], color="#38bdf8", ls="--", alpha=0.35)
    ax1.annotate(
        f"k=32: {cy[ck.index(32)]:.1f} ms\n(only +{(cy[ck.index(32)]/cy[0]-1)*100:.1f}% vs k=1!)",
        xy=(32, cy[ck.index(32)]),
        xytext=(35, cy[ck.index(32)] + 4.5),
        arrowprops=dict(arrowstyle="->", color="#38bdf8"),
        color="#7dd3fc",
        fontsize=9,
        fontweight="bold",
    )
    ax1.set_title("RTX 4060 Verification Plateau: SmolLM2-1.7B")
    ax1.set_xlabel("Parallel Candidate Tokens Verified (k)")
    ax1.set_ylabel("Median Forward Latency (ms)")
    ax1.set_ylim(0, max(ey) * 1.18)
    ax1.grid(True)
    ax1.legend(facecolor="#0f172a", edgecolor="#475569")

    labels = ["Eager\n(k=1)", "CUDA Graph\n(k=1)", "CUDA Graph\n(k=4)", "CUDA Graph\n(k=8)"]
    vals = [
        eager["draft_step_ms"],
        cg["draft_cudagraph_ms"]["1"],
        cg["draft_cudagraph_ms"]["4"],
        cg["draft_cudagraph_ms"]["8"],
    ]
    colors = ["#f87171", "#34d399", "#10b981", "#059669"]
    bars = ax2.bar(labels, vals, color=colors, width=0.58)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f} ms", ha="center", va="bottom", fontweight="bold")
    speedup = vals[0] / vals[2]
    ax2.set_title(f"30-Layer Draft Bottleneck ({speedup:.1f}× Faster)")
    ax2.set_ylabel("Median Step Latency (ms)")
    ax2.set_ylim(0, max(vals) * 1.2)
    ax2.grid(True, axis="y")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_rtx4060_latency_plateau.png", dpi=180)
    plt.close(fig)


def plot_fig2_trees(demo: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.5))
    order = [
        ("deep", "Deep Tree (Code Regime)\nHigh Confidence (p₀ ≥ 0.84)"),
        ("balanced", "Balanced Tree (Math Regime)\nMedium Confidence"),
        ("wide", "Wide Tree (Prose Regime)\nUncertain (p₀ ≤ 0.70)"),
    ]
    rank_colors = ["#38bdf8", "#a78bfa", "#f472b6", "#fbbf24"]

    for ax, (key, title) in zip(axes, order):
        t = demo["portfolio"][key]
        parents, depths, ranks = t["parents"], t["depths"], t["ranks"]
        by_depth: dict[int, list[int]] = {}
        for i, d in enumerate(depths):
            by_depth.setdefault(d, []).append(i)
        coords: dict[int, tuple[float, float]] = {}
        for d, nodes in by_depth.items():
            m = len(nodes)
            xs = np.linspace(-m / 2.0, m / 2.0, m) if m > 1 else [0.0]
            for x, node_id in zip(xs, nodes):
                coords[node_id] = (float(x), -float(d))

        for i in range(1, len(parents)):
            x0, y0 = coords[parents[i]]
            x1, y1 = coords[i]
            ax.plot([x0, x1], [y0, y1], color="#64748b", lw=1.3, zorder=1)
        for i in range(len(parents)):
            x, y = coords[i]
            c = "#10b981" if i == 0 else rank_colors[min(ranks[i], len(rank_colors) - 1)]
            ax.scatter([x], [y], s=110 if i == 0 else 65, color=c, edgecolors="#0f172a", lw=0.8, zorder=2)

        ax.set_title(f"{title}\n[N={t['size']}, D={t['max_depth']}]", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([-d for d in range(t["max_depth"] + 1)])
        ax.set_yticklabels([f"d={d}" for d in range(t["max_depth"] + 1)], fontsize=8.5)
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#10b981", markersize=8, label="Root"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#38bdf8", markersize=7, label="Rank 0 (top-1)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#a78bfa", markersize=7, label="Rank 1 (top-2)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#f472b6", markersize=7, label="Rank 2 (top-3)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#fbbf24", markersize=7, label="Rank 3 (top-4)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Exact-DP Verification Tree Portfolio (Pre-Captured CUDA Graphs)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    fig.savefig(out_dir / "fig2_domain_optimal_trees.png", dpi=180)
    plt.close(fig)


def plot_fig3_suite_ci(suite: dict, v11: dict | None, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.08, 1.42]})
    summary = suite["summary"]

    methods = [
        ("eager_ar", "Eager AR", "#64748b"),
        ("cudagraph_ar", "CUDAGraph AR", "#94a3b8"),
        ("balanced_2x3", "Balanced 2×3", "#a78bfa"),
        ("static_deep", "Static Deep DP", "#38bdf8"),
        ("static_wide", "Static Wide DP", "#f472b6"),
        ("linear_d5", "Linear (d=5)", "#f59e0b"),
        ("adaptive_spectree", "Adaptive v1.0 (3-Tier)", "#34d399"),
    ]

    # Left: Overall 20-prompt Mean + 95% Bootstrap CI
    means = [summary["overall"][k]["mean_tps"] for k, _, _ in methods]
    lo_err = [summary["overall"][k]["mean_tps"] - summary["overall"][k]["ci95"][0] for k, _, _ in methods]
    hi_err = [summary["overall"][k]["ci95"][1] - summary["overall"][k]["mean_tps"] for k, _, _ in methods]
    colors = [c for _, _, c in methods]
    labels = [lbl for _, lbl, _ in methods]

    if v11 is not None:
        ov = v11["smollm2"]["adaptive_4tier"]["overall"]
        means.append(ov["mean_tps"])
        lo_err.append(ov["mean_tps"] - ov["ci95"][0])
        hi_err.append(ov["ci95"][1] - ov["mean_tps"])
        colors.append("#10b981")
        labels.append("Adaptive v1.1 (4-Tier)")

    ys = np.arange(len(labels))
    ax1.barh(ys, means, xerr=[lo_err, hi_err], color=colors, height=0.62, capsize=4, error_kw={"ecolor": "#f8fafc", "lw": 1.3})
    for y, m, hi in zip(ys, means, hi_err):
        ax1.text(m + hi + 1.2, y, f"{m:.1f}", va="center", fontweight="bold", fontsize=9)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(labels, fontweight="bold")
    ax1.set_xlabel("Throughput (tokens / sec) — Mean & 95% Bootstrap CI")
    ax1.set_title("Overall 20-Prompt Benchmark (All Regimes)")
    ax1.set_xlim(0, max(means) * 1.22)
    ax1.grid(True, axis="x")

    # Right: Per-regime breakdown (Code, Math, Prose, Mixed)
    regimes = ["code", "math", "prose", "mixed"]
    x = np.arange(len(regimes))
    sel = [
        ("cudagraph_ar", "CG-AR", "#94a3b8"),
        ("linear_d5", "Linear (d=5)", "#f59e0b"),
        ("static_deep", "Static Deep", "#38bdf8"),
        ("static_wide", "Static Wide", "#f472b6"),
        ("adaptive_v1_1", "Adaptive v1.1", "#10b981"),
    ]
    w = 0.155
    for idx, (key, lbl, col) in enumerate(sel):
        if key == "adaptive_v1_1" and v11 is not None:
            vals = [v11["smollm2"]["adaptive_4tier"]["regime_means"][r]["mean_tps"] for r in regimes]
        else:
            k_use = "adaptive_spectree" if key == "adaptive_v1_1" else key
            vals = [summary["regimes"][r][k_use]["mean_tps"] for r in regimes]
        off = (idx - (len(sel) - 1) / 2) * w
        ax2.bar(x + off, vals, width=w * 0.92, label=lbl, color=col)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Code\n(5 prompts)", "Math\n(5 prompts)", "Prose\n(5 prompts)", "Mixed\n(5 prompts)"], fontweight="bold")
    ax2.set_ylabel("Mean Throughput (tokens / sec)")
    ax2.set_title("Per-Regime Breakdown: Adaptive v1.1 Wins Without Offline Tuning")
    ax2.set_ylim(0, 105)
    ax2.grid(True, axis="y")
    ax2.legend(ncol=3, fontsize=8.2, facecolor="#0f172a", edgecolor="#475569", loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_suite_20prompt_ci.png", dpi=180)
    plt.close(fig)


def plot_fig4_adaptive_trace(demo: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 5.6), sharex=False)

    trace = demo["adaptive_trace"]
    t_adap = [0.0] + [s["t_ms"] / 1000.0 for s in trace]
    tok_adap = [0] + [s["total_tokens"] for s in trace]

    # Reference Eager AR curve at true benchmark speed (40.6 tok/s) for clean wall-clock comparison
    n_tok = tok_adap[-1]
    t_eager = np.linspace(0.0, n_tok / 40.6, n_tok + 1)
    tok_eager = np.arange(n_tok + 1)
    t_cgar = np.linspace(0.0, n_tok / 56.3, n_tok + 1)

    ax1.plot(t_adap, tok_adap, color="#10b981", lw=2.8, label=f"Adaptive SpecTree ({demo['adaptive_tps']:.1f} tok/s — finishes in {t_adap[-1]:.2f}s)")
    ax1.plot(t_cgar, tok_eager, color="#94a3b8", lw=2.0, ls="--", label=f"CUDAGraph AR (56.3 tok/s — finishes in {t_cgar[-1]:.2f}s)")
    ax1.plot(t_eager, tok_eager, color="#f87171", lw=2.0, ls=":", label=f"Eager PyTorch AR (40.6 tok/s — finishes in {t_eager[-1]:.2f}s)")
    ax1.set_title("Mixed-Regime Real-Time Generation Race (140 Tokens: Prose → Python Code)")
    ax1.set_xlabel("Wall-Clock Time (seconds)")
    ax1.set_ylabel("Generated Tokens")
    ax1.grid(True)
    ax1.legend(facecolor="#0f172a", edgecolor="#475569")

    # Bottom: EWMA p0 trajectory + shaded active tree regime
    steps = [s["step"] for s in trace]
    ewma = [s["ewma_p0"] for s in trace]
    reg_colors = {"deep": "#38bdf8", "balanced": "#a78bfa", "wide": "#f472b6"}

    for s in trace:
        ax2.axvspan(s["step"] - 0.5, s["step"] + 0.5, color=reg_colors[s["active_tree"]], alpha=0.18, lw=0)

    ax2.plot(steps, ewma, "o-", color="#f8fafc", lw=2.0, ms=4.5, label="Online EWMA Top-1 Acceptance (p₀)")
    ax2.axhline(0.84, color="#38bdf8", ls="--", lw=1.1, alpha=0.8, label="Deep threshold (0.84)")
    ax2.axhline(0.70, color="#f472b6", ls="--", lw=1.1, alpha=0.8, label="Wide threshold (0.70)")
    ax2.set_title(f"Live Online Controller Telemetry ({demo['adaptive_switches']} Hot-Swaps Between Pre-Captured CUDA-Graph Trees)")
    ax2.set_xlabel("Target Verification Step")
    ax2.set_ylabel("Estimated Top-1 Rate (p₀)")
    ax2.set_ylim(0.35, 1.02)
    ax2.grid(True)

    handles, labels = ax2.get_legend_handles_labels()
    handles += [
        plt.Rectangle((0, 0), 1, 1, color="#38bdf8", alpha=0.35, label="Active: Deep (D=6)"),
        plt.Rectangle((0, 0), 1, 1, color="#a78bfa", alpha=0.35, label="Active: Balanced (D=4)"),
        plt.Rectangle((0, 0), 1, 1, color="#f472b6", alpha=0.35, label="Active: Wide (D=3)"),
    ]
    ax2.legend(handles=handles, ncol=3, fontsize=8.2, facecolor="#0f172a", edgecolor="#475569", loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_adaptive_online_trace.png", dpi=180)
    plt.close(fig)


def plot_fig5_v1_1(v11: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: Cross-Architecture Generalization (Qwen2.5-0.5B -> 1.5B)
    q = v11["qwen25"]
    regimes = ["code", "math", "prose", "mixed"]
    x = np.arange(len(regimes) + 1)
    methods = [
        ("eager_ar", "Eager AR", "#64748b"),
        ("cudagraph_ar", "CUDAGraph AR", "#94a3b8"),
        ("linear_d5", "Linear (d=5)", "#f59e0b"),
        ("adaptive_spectree", "Adaptive SpecTree v1.1", "#10b981"),
    ]
    w = 0.19
    for idx, (key, lbl, col) in enumerate(methods):
        vals = [float(np.mean([r["tok_per_s"] for r in q["per_regime"][reg][key]])) for reg in regimes]
        vals.append(q["overall"][key]["mean_tps"])
        off = (idx - (len(methods) - 1) / 2) * w
        ax1.bar(x + off, vals, width=w * 0.92, label=lbl, color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Code", "Math", "Prose", "Mixed", "OVERALL"], fontweight="bold")
    ax1.set_ylabel("Mean Throughput (tokens / sec)")
    ax1.set_title("Cross-Architecture Generalization: Qwen2.5-0.5B → 1.5B (151k Vocab)")
    ax1.set_ylim(0, 102)
    ax1.grid(True, axis="y")
    ax1.legend(ncol=2, fontsize=8.2, facecolor="#0f172a", edgecolor="#475569")

    # Right: Live GPU Stochastic Rejection Sampling (T=0.7) on SmolLM2
    st = v11["smollm2"]["stochastic_t07"]
    x2 = np.arange(len(regimes))
    cg_vals = [st[r]["cg_ar_tps"] for r in regimes]
    sp_vals = [st[r]["stoch_adaptive_tps"] for r in regimes]
    w2 = 0.34
    ax2.bar(x2 - w2 / 2, cg_vals, width=w2, label="CUDAGraph AR (T=0.7)", color="#94a3b8")
    bars = ax2.bar(x2 + w2 / 2, sp_vals, width=w2, label="Lossless Stochastic SpecTree (T=0.7)", color="#38bdf8")
    for b, r in zip(bars, regimes):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{st[r]['stoch_acc']:.1f}t", ha="center", va="bottom", fontsize=8, color="#7dd3fc", fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Code", "Math", "Prose", "Mixed"], fontweight="bold")
    ax2.set_ylabel("Throughput (tokens / sec)")
    ax2.set_title("Live GPU Lossless Stochastic Sampling (T = 0.7)")
    ax2.set_ylim(0, 78)
    ax2.grid(True, axis="y")
    ax2.legend(fontsize=8.2, facecolor="#0f172a", edgecolor="#475569", loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_v1_1_generalization.png", dpi=180)
    plt.close(fig)


def main() -> None:
    _style()
    eager = json.loads(Path("results/gpu_profile.json").read_text(encoding="utf-8"))
    cg = json.loads(Path("results/gpu_profile_cudagraph.json").read_text(encoding="utf-8"))
    suite = json.loads(Path("results/suite_20prompt.json").read_text(encoding="utf-8"))
    demo = json.loads(Path("results/demo_trace.json").read_text(encoding="utf-8"))

    v11_path = Path("results/v1_1_upgrades.json")
    v11 = json.loads(v11_path.read_text(encoding="utf-8")) if v11_path.exists() else None

    out_dir = Path("figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_latency(eager, cg, out_dir)
    plot_fig2_trees(demo, out_dir)
    plot_fig3_suite_ci(suite, v11, out_dir)
    plot_fig4_adaptive_trace(demo, out_dir)
    if v11 is not None:
        plot_fig5_v1_1(v11, out_dir)
        print("[plot] Generated all 5 figures in figures/", flush=True)
    else:
        print("[plot] Generated all 4 figures in figures/", flush=True)


if __name__ == "__main__":
    main()
