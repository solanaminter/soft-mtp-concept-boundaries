"""Generate 4 publication-quality figures (PNG 300 DPI + SVG) from real Modal GPU results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Publication styling (colorblind-safe Okabe-Ito inspired palette)
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#d1d5db",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

COLORS = {
    "ntp": "#64748b",           # Slate gray
    "hard_mtp": "#f59e0b",      # Amber
    "soft_mtp": "#06b6d4",      # Cyan
    "hnet_ntp": "#a855f7",      # Purple
    "hnet_soft_mtp": "#ec4899", # Magenta / Rose
}

LABELS = {
    "ntp": "NTP",
    "hard_mtp": "Hard-MTP",
    "soft_mtp": "Soft-MTP",
    "hnet_ntp": "H-Net+NTP",
    "hnet_soft_mtp": "H-Net+Soft-MTP",
}

ORDER = ["ntp", "hard_mtp", "soft_mtp", "hnet_ntp", "hnet_soft_mtp"]


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.svg")
    plt.close(fig)
    print(f"Saved {out_dir / stem}.png and .svg")


def make_fig1_main_comparison(data: dict, out_dir: Path) -> None:
    summary = data["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel A: Test BPB (lower is better)
    ax = axes[0]
    x = np.arange(len(ORDER))
    means = [summary[k]["test_bpb"]["mean"] for k in ORDER]
    cis = [summary[k]["test_bpb"]["ci95"] for k in ORDER]
    bars = ax.bar(
        x, means, yerr=cis, capsize=4, width=0.62,
        color=[COLORS[k] for k in ORDER], edgecolor="#0f172a", linewidth=0.8,
        error_kw={"elinewidth": 1.3, "ecolor": "#1e293b"},
    )
    ax.set_ylim(0.255, 0.296)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[k] for k in ORDER], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Test Bits-Per-Byte (BPB) ↓")
    ax.set_title("A. Language Modeling Efficiency (3 seeds)")
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.0020, f"{m:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    # Significance annotation
    ax.annotate("p=0.0136", xy=(1.0, 0.290), xytext=(1.0, 0.292), ha="center", fontsize=8, color="#0e7490", fontweight="bold")
    ax.plot([0, 0, 2, 2], [0.2875, 0.2895, 0.2895, 0.2875], color="#0e7490", lw=1.0)

    # Panel B: Multi-Step Lookahead Accuracy (t+1..t+4)
    ax = axes[1]
    horizons = ["t+1", "t+2", "t+3", "t+4"]
    hx = np.arange(len(horizons))
    for k in ["ntp", "hard_mtp", "soft_mtp", "hnet_soft_mtp"]:
        vals = [summary[k][f"acc_t{i}"]["mean"] * 100.0 for i in range(1, 5)]
        errs = [summary[k][f"acc_t{i}"]["ci95"] * 100.0 for i in range(1, 5)]
        ls = "--" if k == "hard_mtp" else "-"
        marker = "s" if "hnet" in k else "o"
        ax.errorbar(
            hx, vals, yerr=errs, label=LABELS[k], color=COLORS[k],
            linestyle=ls, marker=marker, linewidth=2.2, markersize=6, capsize=3,
        )
    ax.set_xticks(hx)
    ax.set_xticklabels(horizons)
    ax.set_ylabel("Top-1 Lookahead Accuracy (%) ↑")
    ax.set_ylim(82.5, 93.0)
    ax.set_title("B. Multi-Step Horizon Lookahead (t+1..t+4)")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.annotate(
        "+3.42 pp\n(p=0.0023)",
        xy=(3, summary["soft_mtp"]["acc_t4"]["mean"] * 100.0),
        xytext=(1.85, 83.2),
        arrowprops={"arrowstyle": "->", "color": "#0e7490", "lw": 1.2},
        fontsize=8.5, fontweight="bold", color="#0e7490",
    )

    # Panel C: Concept-Boundary Detection (grad_F1, grad_AUPRC, cosine_F1)
    ax = axes[2]
    w = 0.26
    g_f1 = [summary[k]["grad_f1"]["mean"] for k in ORDER]
    g_f1_ci = [summary[k]["grad_f1"]["ci95"] for k in ORDER]
    g_ap = [summary[k]["grad_auprc"]["mean"] for k in ORDER]
    c_f1 = [summary[k]["cosine_f1"]["mean"] for k in ORDER]

    ax.bar(x - w, g_f1, yerr=g_f1_ci, capsize=3, width=w, label="Grad-Jump F1", color="#06b6d4", edgecolor="#0f172a", lw=0.6)
    ax.bar(x, g_ap, width=w, label="Grad-Jump AUPRC", color="#0284c7", edgecolor="#0f172a", lw=0.6)
    ax.bar(x + w, c_f1, width=w, label="Cosine-Jump F1", color="#ec4899", edgecolor="#0f172a", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[k] for k in ORDER], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Boundary Alignment Score ↑")
    ax.set_ylim(0.14, 0.435)
    ax.set_title("C. Latent Boundary Alignment vs Ground Truth")
    ax.legend(loc="upper left", fontsize=8, ncol=1)
    ax.annotate(
        "+4.12 pp vs\nHard-MTP\n(p=0.0175)",
        xy=(2 - w, g_f1[2]),
        xytext=(2.0, 0.378),
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#0e7490", "lw": 1.1},
        fontsize=7.8, fontweight="bold", color="#0e7490",
    )

    fig.tight_layout()
    _save(fig, out_dir, "fig1_main_comparison")


def make_fig2_training_dynamics(data: dict, out_dir: Path) -> None:
    dyn = data["dynamics"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel A: Test BPB vs training step (steps >= 200 for clean scale)
    ax = axes[0]
    for k in ORDER:
        pts = [p for p in dyn[k] if p["step"] >= 200]
        steps = [p["step"] for p in pts]
        means = np.array([p["test_bpb_mean"] for p in pts])
        stds = np.array([p["test_bpb_std"] for p in pts])
        ls = "--" if k in ("hard_mtp", "hnet_ntp") else "-"
        ax.plot(steps, means, label=LABELS[k], color=COLORS[k], linestyle=ls, linewidth=2.2, marker="o", markersize=4.5)
        ax.fill_between(steps, means - stds, means + stds, color=COLORS[k], alpha=0.14)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Test Bits-Per-Byte (BPB) ↓")
    ax.set_title("A. Test BPB Convergence Dynamics (mean ± 1 SD)")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel B: Gradient-Discontinuity Boundary F1 over training
    ax = axes[1]
    for k in ORDER:
        pts = [p for p in dyn[k] if p["step"] >= 200]
        steps = [p["step"] for p in pts]
        means = np.array([p["grad_f1_mean"] for p in pts])
        stds = np.array([p["grad_f1_std"] for p in pts])
        ls = "--" if k in ("hard_mtp", "hnet_ntp") else "-"
        ax.plot(steps, means, label=LABELS[k], color=COLORS[k], linestyle=ls, linewidth=2.2, marker="o", markersize=4.5)
        ax.fill_between(steps, means - stds, means + stds, color=COLORS[k], alpha=0.14)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Latent Gradient-Jump Boundary F1 ↑")
    ax.set_title("B. Emergence of Sharp Concept-Boundary Gradients")
    ax.set_ylim(0.245, 0.330)
    ax.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    _save(fig, out_dir, "fig2_training_dynamics")


def make_fig3_domain_and_ablations(data: dict, out_dir: Path) -> None:
    summary = data["summary"]
    abls = data["ablation_runs"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel A: Per-Domain Gradient-Jump F1
    ax = axes[0]
    domains = ["code", "math", "physics"]
    dom_labels = ["Code (AST)", "Math (Expr)", "Physics (Events)"]
    dx = np.arange(len(domains))
    models_sub = ["ntp", "hard_mtp", "soft_mtp", "hnet_soft_mtp"]
    w = 0.19
    for idx, k in enumerate(models_sub):
        vals = [summary[k]["per_domain"][d]["grad_f1"]["mean"] for d in domains]
        errs = [summary[k]["per_domain"][d]["grad_f1"]["ci95"] for d in domains]
        ax.bar(
            dx + (idx - 1.5) * w, vals, yerr=errs, capsize=2.5, width=w,
            label=LABELS[k], color=COLORS[k], edgecolor="#0f172a", lw=0.6,
        )
    ax.set_xticks(dx)
    ax.set_xticklabels(dom_labels)
    ax.set_ylabel("Gradient-Jump Boundary F1 ↑")
    ax.set_title("A. Per-Domain Boundary Sharpening")
    ax.set_ylim(0.08, 0.46)
    ax.legend(loc="upper right", fontsize=8)
    ax.annotate("+9.7 pp", xy=(0 + 0.5 * w, 0.409), xytext=(0.1, 0.432), fontsize=8, fontweight="bold", color="#0e7490")
    ax.annotate("+53% rel.", xy=(2 + 0.5 * w, 0.210), xytext=(1.75, 0.255),
                arrowprops={"arrowstyle": "->", "color": "#0e7490", "lw": 1.0}, fontsize=8, fontweight="bold", color="#0e7490")

    # Panel B: Soft-MTP Lookahead Horizon k ablation (k=2, 4, 6)
    ax = axes[1]
    k_runs = {}
    for r in abls:
        if r["objective"] == "soft_mtp" and r["seed"] == 42:
            k_runs[r["mtp_k"]] = r
    for r in data["main_runs"]:
        if r["objective"] == "soft_mtp" and r["seed"] == 42:
            k_runs[4] = r
    ks = sorted(k_runs.keys())
    k_bpb = [k_runs[k]["final_metrics"]["test_bpb"] for k in ks]
    k_f1 = [k_runs[k]["final_metrics"]["boundary_signals"]["grad_jump"]["f1"] for k in ks]

    color_bpb = "#0f172a"
    color_f1 = "#06b6d4"
    l1 = ax.plot(ks, k_bpb, color=color_bpb, marker="o", lw=2.2, label="Test BPB ↓")
    ax.set_xlabel("Soft-MTP Lookahead Horizon (k bytes)")
    ax.set_ylabel("Test BPB ↓", color=color_bpb)
    ax.set_xticks(ks)
    ax.set_ylim(0.269, 0.278)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(ks, k_f1, color=color_f1, marker="s", lw=2.2, linestyle="-", label="Grad-Jump F1 ↑")
    ax2.set_ylabel("Grad-Jump F1 ↑", color="#0e7490")
    ax2.set_ylim(0.260, 0.315)
    ax.set_title("B. Ablation: Soft-MTP Horizon k")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)

    # Panel C: H-Net Target Compression Ratio N ablation (N=2, 4, 6)
    ax = axes[2]
    n_runs = {}
    for r in abls:
        if r["objective"] == "hnet_soft_mtp" and r["seed"] == 42:
            n_runs[int(round(r["hnet_target_n"]))] = r
    for r in data["main_runs"]:
        if r["objective"] == "hnet_soft_mtp" and r["seed"] == 42:
            n_runs[4] = r
    ns = sorted(n_runs.keys())
    n_bpb = [n_runs[n]["final_metrics"]["test_bpb"] for n in ns]
    n_rf1 = [n_runs[n]["final_metrics"]["boundary_signals"]["router_p"]["f1"] for n in ns]
    n_gf1 = [n_runs[n]["final_metrics"]["boundary_signals"]["grad_jump"]["f1"] for n in ns]

    l1 = ax.plot(ns, n_bpb, color="#0f172a", marker="o", lw=2.2, label="Test BPB ↓")
    ax.set_xlabel("H-Net Target Compression Ratio (N bytes/chunk)")
    ax.set_ylabel("Test BPB ↓", color="#0f172a")
    ax.set_xticks(ns)
    ax.set_ylim(0.274, 0.284)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(ns, n_rf1, color="#ec4899", marker="^", lw=2.2, label="Router F1 ↑")
    l3 = ax2.plot(ns, n_gf1, color="#06b6d4", marker="s", lw=2.0, linestyle="--", label="Grad-Jump F1 ↑")
    ax2.set_ylabel("Boundary F1 ↑", color="#be185d")
    ax2.set_ylim(0.21, 0.34)
    ax.set_title("C. Ablation: H-Net Compression Ratio N")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8)

    fig.tight_layout()
    _save(fig, out_dir, "fig3_domain_and_ablations")


def make_fig4_boundary_anatomy(vis: dict, out_dir: Path) -> None:
    """Visualize real per-byte gradient jumps and H-Net router spikes on held-out code & physics."""
    fig, axes = plt.subplots(2, 1, figsize=(14.5, 6.2))
    specs = [
        ("code", 0, 72, "A. Held-Out Python Code Sequence: Latent Gradient Jumps vs Ground-Truth AST Boundaries"),
        ("physics", 0, 72, "B. Held-Out Physics Collision Trajectory: Latent Gradient Jumps vs Event/State Boundaries"),
    ]

    for ax, (dom, start, end, title) in zip(axes, specs):
        text = vis["soft_mtp"][dom]["text"][start:end]
        chars = [c if c not in ("\n", "\t") else ("↵" if c == "\n" else "→") for c in text]
        gt = np.array(vis["soft_mtp"][dom]["gt_boundaries"][start:end])
        xs = np.arange(len(chars))

        # Shade ground-truth concept boundaries
        for i, flag in enumerate(gt):
            if flag == 1:
                ax.axvline(i, color="#94a3b8", alpha=0.35, linewidth=1.2, linestyle=":")

        ntp_g = np.array(vis["ntp"][dom]["grad_jump"][start:end])
        soft_g = np.array(vis["soft_mtp"][dom]["grad_jump"][start:end])
        hnet_r = np.array(vis["hnet_soft_mtp"][dom]["router_p"][start:end])

        # Normalize to [0, 1] for visual comparison on shared wave axis
        def _norm(a):
            lo, hi = np.percentile(a[1:], 5), np.percentile(a[1:], 98)
            return np.clip((a - lo) / max(1e-5, hi - lo), 0.0, 1.0)

        ax.plot(xs, _norm(ntp_g), color=COLORS["ntp"], lw=1.4, alpha=0.85, label="NTP Grad-Jump")
        ax.plot(xs, _norm(soft_g), color=COLORS["soft_mtp"], lw=2.2, label="Soft-MTP Grad-Jump")
        ax.bar(xs, hnet_r, width=0.45, color=COLORS["hnet_soft_mtp"], alpha=0.38, label="H-Net Router p(boundary)")

        # Mark ground-truth boundary dots along top
        gt_idx = np.where(gt == 1)[0]
        ax.scatter(gt_idx, np.full_like(gt_idx, 1.05, dtype=float), color="#0f172a", marker="v", s=22, label="GT Concept Boundary", zorder=5)

        ax.set_xticks(xs)
        ax.set_xticklabels(chars, fontfamily="monospace", fontsize=7.5)
        ax.set_ylim(-0.02, 1.18)
        ax.set_ylabel("Normalized Signal")
        ax.set_title(title, pad=22)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, fontsize=8, frameon=False)

    fig.tight_layout()
    _save(fig, out_dir, "fig4_boundary_anatomy")


def main() -> None:
    results_dir = Path("results")
    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)
    blog_fig_dir = Path("blog/public/figures")
    blog_fig_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "experiment_results.json") as f:
        data = json.load(f)
    with open(results_dir / "vis_trajectories.json") as f:
        vis = json.load(f)

    make_fig1_main_comparison(data, fig_dir)
    make_fig2_training_dynamics(data, fig_dir)
    make_fig3_domain_and_ablations(data, fig_dir)
    make_fig4_boundary_anatomy(vis, fig_dir)

    # Copy all generated figures into blog/public/figures/
    for p in fig_dir.glob("*"):
        if p.suffix in (".png", ".svg"):
            (blog_fig_dir / p.name).write_bytes(p.read_bytes())
    print(f"Copied figures to {blog_fig_dir}")


if __name__ == "__main__":
    main()
