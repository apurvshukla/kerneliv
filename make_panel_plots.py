#!/usr/bin/env python3
"""
Generate dot-and-whisker plots from saved experiment data.

Standalone script for quick re-plotting without re-running experiments.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.stats
import os

OUTDIR = "./figs_sincos"

# Consistent method spec (5 methods)
METHOD_SPEC = [
    ("naive",   "Naive",              "C0"),
    ("liniv",   "Linear IV (2SLS)",   "C1"),
    ("dfiv",    "DFIV (NN)",          "C4"),
    ("repriv",  "Representation IV",  "C5"),
    ("kiv",     "Kernel-IV",          "C2"),
]


# ═══════════════════════════════════════════════════════════════════
# 1. BANDIT: Dot-and-whisker final regret (methods × ρ)
# ═══════════════════════════════════════════════════════════════════
def make_bandit_dotwhisker():
    d = np.load(os.path.join(OUTDIR, "bandit_data.npz"), allow_pickle=True)
    rhos = d["rhos"]

    n_methods = len(METHOD_SPEC)
    n_rhos = len(rhos)

    fig, ax = plt.subplots(figsize=(10, 6))

    group_width = 0.7
    dot_spacing = group_width / n_rhos
    rho_colors = {0.0: "#4A90D9", 0.3: "#6ABF69", 0.6: "#E8963E", 0.9: "#D94A4A"}
    rho_markers = {0.0: "o", 0.3: "^", 0.6: "s", 0.9: "D"}

    x_centers = np.arange(n_methods)

    for ri, rho in enumerate(rhos):
        x_offset = (ri - (n_rhos - 1) / 2) * dot_spacing
        means, cis = [], []

        for mi, (key, label, _) in enumerate(METHOD_SPEC):
            npz_key = f"rho{rho:.2f}_{key}"
            if npz_key not in d:
                means.append(np.nan)
                cis.append(0)
                continue
            finals = d[npz_key][:, -1]  # last timestep
            mu = np.mean(finals)
            n = len(finals)
            se = np.std(finals, ddof=1) / np.sqrt(n)
            t_crit = scipy.stats.t.ppf(0.975, n - 1)
            means.append(mu)
            cis.append(t_crit * se)

        xs = x_centers + x_offset
        ax.errorbar(xs, means, yerr=cis,
                    fmt=rho_markers[rho], markersize=8, capsize=4,
                    linewidth=0, elinewidth=1.5, color=rho_colors[rho],
                    label=f"ρ = {rho:.1f}", zorder=3)

    ax.set_xticks(x_centers)
    ax.set_xticklabels([label for _, label, _ in METHOD_SPEC], fontsize=10)
    ax.set_ylabel("Final Cumulative Regret (T=10000)", fontsize=12)
    ax.set_yscale("log")
    ax.set_title("Pricing Bandit — Final Regret by Method and Endogeneity",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, title="Endogeneity", title_fontsize=10)
    ax.grid(True, alpha=0.3, axis="y", which="both")

    # Shade Kernel-IV column
    ax.axvspan(x_centers[-1] - 0.4, x_centers[-1] + 0.4,
               alpha=0.08, color="green", zorder=0)

    fig.tight_layout()
    out = os.path.join(OUTDIR, "bandit_final_regret_dotwhisker.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}")


# ═══════════════════════════════════════════════════════════════════
# 2. SINCOS: Dot-and-whisker final MSE (methods × ρ)
# ═══════════════════════════════════════════════════════════════════
def make_sincos_dotwhisker():
    d = np.load(os.path.join(OUTDIR, "sincos_data.npz"), allow_pickle=True)

    # sincos ran 3 ρ values × 8 runs = 24 rows, stacked in order
    rhos = [0.0, 0.6, 0.9]
    n_runs = 8
    method_keys_sincos = [
        ("naive",   "Naive",              "C0"),
        ("liniv",   "Linear IV",          "C1"),
        ("dfiv",    "DFIV (NN)",          "C4"),
        ("repriv",  "Representation IV",  "C5"),
        ("kiv",     "Kernel-IV",          "C2"),
    ]

    # Extract final MSE (last column of each time-series row)
    final_mse = {}
    for key_short, label, color in method_keys_sincos:
        npz_key = f"structural_mse_{key_short}"
        if npz_key not in d:
            continue
        arr = d[npz_key]  # (24, 41) — 24 = 3 rhos × 8 runs
        finals = arr[:, -1]  # last timestep
        # Split by ρ
        final_mse[key_short] = {}
        for ri, rho in enumerate(rhos):
            final_mse[key_short][rho] = finals[ri * n_runs : (ri + 1) * n_runs]

    n_methods = len(method_keys_sincos)
    n_rhos = len(rhos)

    fig, ax = plt.subplots(figsize=(10, 6))

    group_width = 0.7
    dot_spacing = group_width / n_rhos
    rho_colors = {0.0: "#4A90D9", 0.6: "#E8963E", 0.9: "#D94A4A"}
    rho_markers = {0.0: "o", 0.6: "s", 0.9: "D"}

    x_centers = np.arange(n_methods)

    for ri, rho in enumerate(rhos):
        x_offset = (ri - (n_rhos - 1) / 2) * dot_spacing
        means, ci_lows, ci_highs = [], [], []

        for mi, (key, label, _) in enumerate(method_keys_sincos):
            samples = final_mse[key][rho]
            mu = np.mean(samples)
            n = len(samples)
            se = np.std(samples, ddof=1) / np.sqrt(n)
            t_crit = scipy.stats.t.ppf(0.975, n - 1)
            means.append(mu)
            ci_lows.append(t_crit * se)
            ci_highs.append(t_crit * se)

        xs = x_centers + x_offset
        ax.errorbar(xs, means, yerr=[ci_lows, ci_highs],
                    fmt=rho_markers[rho], markersize=8, capsize=4,
                    linewidth=0, elinewidth=1.5, color=rho_colors[rho],
                    label=f"ρ = {rho:.1f}", zorder=3)

    ax.set_xticks(x_centers)
    ax.set_xticklabels([label for _, label, _ in method_keys_sincos],
                       fontsize=10)
    ax.set_ylabel("Final Structural MSE", fontsize=12)
    ax.set_title("Sin/Cos DGP — Final Structural MSE by Method and Endogeneity",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, title="Endogeneity", title_fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    # Shade Kernel-IV column
    ax.axvspan(x_centers[-1] - 0.4, x_centers[-1] + 0.4,
               alpha=0.08, color="green", zorder=0)

    fig.tight_layout()
    out = os.path.join(OUTDIR, "sincos_final_mse_dotwhisker.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}")


if __name__ == "__main__":
    make_bandit_dotwhisker()
    make_sincos_dotwhisker()
    print("[DONE] All dot-and-whisker plots generated.")
