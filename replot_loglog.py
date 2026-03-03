#!/usr/bin/env python3
"""
Re-run the bandit experiment from experiment_ms_revised.py, save raw data,
and produce log-log regret plots.

Usage:
    python replot_loglog.py            # re-run experiment + save data + plot
    python replot_loglog.py --load     # load saved .npz and re-plot only
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_ms_revised import (
    exp_pricing_bandit_sweep, mean_ci95, set_seed, ensure_dir
)

# ── Data saving / loading ──────────────────────────────────────────────────

METHOD_KEYS = ["naive", "liniv", "sieveiv", "dfiv", "repriv", "cfiv", "kiv"]


def save_bandit_data(filepath: str, all_results: dict, rhos, T: int, n_runs: int):
    """Save all bandit experiment data to a single .npz file."""
    save_dict = {
        "rhos": np.array(list(rhos)),
        "T": np.array(T),
        "n_runs": np.array(n_runs),
    }
    for rho in rhos:
        res = all_results[rho]
        for key in METHOD_KEYS:
            if key in res["reg_causal"]:
                arr = np.stack(res["reg_causal"][key], axis=0)  # (n_runs, T)
                save_dict[f"rho{rho:.2f}_{key}"] = arr
    np.savez_compressed(filepath, **save_dict)
    sz = os.path.getsize(filepath) / 1e6
    print(f"[saved] {filepath}  ({sz:.1f} MB)")


def load_bandit_data(filepath: str):
    """Load bandit experiment data from .npz."""
    data = np.load(filepath)
    rhos = tuple(data["rhos"])
    T = int(data["T"])
    n_runs = int(data["n_runs"])

    all_results = {}
    for rho in rhos:
        reg_causal = {}
        for key in METHOD_KEYS:
            tag = f"rho{rho:.2f}_{key}"
            if tag in data:
                arr = data[tag]  # (n_runs, T)
                reg_causal[key] = [arr[i] for i in range(arr.shape[0])]
        final_regrets_samples = {
            key: [rc[-1] for rc in reg_causal[key]] for key in reg_causal
        }
        all_results[rho] = {
            "reg_causal": reg_causal,
            "final_regrets_samples": final_regrets_samples,
        }
    return all_results, rhos, T, n_runs


# ── Plotting (log-log) ────────────────────────────────────────────────────

# Subset: Naive, Linear IV, DFIV, Representation IV, Kernel-IV
METHOD_SPEC = [
    ("naive",   "Naive",              "C0"),
    ("liniv",   "Linear IV (2SLS)",   "C1"),
    ("dfiv",    "DFIV (NN)",          "C4"),
    ("repriv",  "Representation IV",  "C5"),
    ("kiv",     "Kernel-IV",          "C2"),
]

SWEEP_SPEC = [
    ("naive",   "Naive",              "o", "C0"),
    ("liniv",   "Linear IV",          "s", "C1"),
    ("dfiv",    "DFIV (NN)",          "v", "C4"),
    ("repriv",  "Representation IV",  "p", "C5"),
    ("kiv",     "Kernel-IV",          "^", "C2"),
]


def plot_loglog_regret(all_results, rhos, T, outdir):
    """Generate log-log regret trajectory plots for each ρ."""
    tgrid = np.arange(1, T + 1)

    for rho in rhos:
        reg_causal = all_results[rho]["reg_causal"]

        fig, ax = plt.subplots(figsize=(8, 5))
        for key, label, color in METHOD_SPEC:
            if key not in reg_causal or len(reg_causal[key]) == 0:
                continue
            m, ci = mean_ci95(reg_causal[key], axis=0)
            ax.plot(tgrid, m, label=label, color=color, linewidth=2)
            ax.fill_between(tgrid, np.maximum(m - ci, 1e-2), m + ci,
                            alpha=0.15, color=color)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(left=50)
        ax.set_xlabel("t", fontsize=12)
        ax.set_ylabel("Cumulative Causal Regret", fontsize=12)
        ax.set_title(f"Pricing Bandit — log-log (ρ = {rho:.2f})", fontsize=14)
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(True, alpha=0.3, which="both")
        fig.tight_layout()
        fname = os.path.join(outdir, f"bandit_regret_loglog_rho{rho:.2f}.png")
        fig.savefig(fname, dpi=200)
        plt.close(fig)
        print(f"[plot] {fname}")

    # ── Endogeneity sweep (log-y) ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    rho_vals = np.array(list(rhos))
    for key, label, marker, color in SWEEP_SPEC:
        means, error_bars = [], []
        for rho in rhos:
            samples = all_results[rho]["final_regrets_samples"].get(key, [])
            if not samples:
                means.append(np.nan)
                error_bars.append(0)
                continue
            n = len(samples)
            mu = np.mean(samples)
            se = np.std(samples, ddof=1) / np.sqrt(n)
            t_crit = scipy.stats.t.ppf(0.975, n - 1)
            means.append(mu)
            error_bars.append(t_crit * se)
        ax.errorbar(rho_vals, means, yerr=error_bars,
                    marker=marker, markersize=8, label=label,
                    color=color, linewidth=2, capsize=4, capthick=1.5)
    ax.set_yscale("log")
    ax.set_xlabel("Endogeneity Strength (ρ)", fontsize=12)
    ax.set_ylabel(f"Final Cumulative Regret (T={T})", fontsize=12)
    ax.set_title("Price of Endogeneity — log scale (95% CI)", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fname = os.path.join(outdir, "bandit_endogeneity_sweep_log.png")
    fig.savefig(fname, dpi=200)
    plt.close(fig)
    print(f"[plot] {fname}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run bandit experiments and generate log-log plots")
    parser.add_argument("--load", action="store_true",
                        help="Load saved data instead of re-running experiments")
    parser.add_argument("--outdir", default="./figs_sincos",
                        help="Output directory (default: ./figs_sincos)")
    args = parser.parse_args()

    outdir = args.outdir
    ensure_dir(outdir)
    data_file = os.path.join(outdir, "bandit_data.npz")

    T = 5000
    rhos = (0.0, 0.3, 0.6, 0.9)
    n_runs = 3

    if args.load:
        if not os.path.exists(data_file):
            print(f"ERROR: {data_file} not found. Run without --load first.")
            sys.exit(1)
        print(f"Loading data from {data_file}...")
        all_results, rhos, T, n_runs = load_bandit_data(data_file)
    else:
        print(f"Running bandit sweep: T={T}, rhos={rhos}, n_runs={n_runs}")
        # Call the ORIGINAL experiment function to ensure identical logic
        all_results = exp_pricing_bandit_sweep(
            outdir, T=T, rhos=rhos, n_runs=n_runs, seed=1
        )
        save_bandit_data(data_file, all_results, rhos, T, n_runs)

    plot_loglog_regret(all_results, rhos, T, outdir)
    print("\nDone. Log-log plots saved to", outdir)


if __name__ == "__main__":
    main()
