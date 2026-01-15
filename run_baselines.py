#!/usr/bin/env python3
"""
Run Experiments with Literature Baselines
==========================================

Integrates baselines from:
- arXiv:2010.07154 (DFIV): DeepIV, DeepGMM, Batch KIV, Sieve IV
- arXiv:2310.01865 (CBRL.CIV): Representation learning IV

Compares against your existing methods: Naive, Linear IV, Online KIV-RFF

For Management Science submission.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List
import math

# Add paths for imports
sys.path.insert(0, '/mnt/user-data/uploads')
sys.path.insert(0, '/home/claude')

from experiment_ms_revised import (
    RFF, OnlineRidge, OnlineLinearIV, OnlineKIV_RFF,
    make_nonlinear_f, g_nonlinear, generate_synth_regression_stream,
    PricingEnvIV, ensure_dir, set_seed, pbar, heartbeat
)

from statistical_tests import (
    compare_methods_significance, print_significance_table,
    bootstrap_ci, paired_ttest, cohens_d, generate_latex_table
)

from baselines_iv import (
    OnlineSieveIV, OnlineDFIV, RepresentationIV, ControlFunctionIV,
    BatchKIV, DeepIV_MLP, DeepGMM_Simple
)


# =============================================================================
# Experiment 1: Regression with All Baselines
# =============================================================================

def run_regression_all_baselines(
    outdir: str,
    T: int = 4000,
    dz: int = 3,
    dx: int = 2,
    rho: float = 0.6,
    n_runs: int = 20,
    seed: int = 0
) -> Dict:
    """Run regression experiment with all baselines."""
    heartbeat(f"\n{'='*60}")
    heartbeat(f"Regression Experiment: rho={rho}, T={T}, n_runs={n_runs}")
    heartbeat(f"{'='*60}")
    
    f = make_nonlinear_f(dx)
    
    # Fixed test set
    rng_test = np.random.default_rng(123)
    n_test = 400
    Z_test = rng_test.normal(size=(n_test, dz))
    X_clean_test = g_nonlinear(Z_test, dx)
    Y_clean_test = np.array([f(X_clean_test[i]) for i in range(n_test)])
    
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 1.0
    lam1, lam2 = 1.0, 1.0
    
    method_names = ['naive', 'liniv', 'kiv', 'sieve', 'dfiv', 'repr_iv', 'control_func']
    final_mse = {m: [] for m in method_names}
    
    for r in range(n_runs):
        Z, X_obs, Y, _ = generate_synth_regression_stream(T, dz, dx, rho, seed=seed+1000*r)
        
        rng = np.random.default_rng(seed + 999 + r)
        rff_z = RFF(dz, D_z, sigma_z, rng)
        rff_x = RFF(dx, D_x, sigma_x, rng)
        
        methods = {
            'naive': OnlineRidge(D_x, lam2),
            'liniv': OnlineLinearIV(dz, dx, lam1, lam2),
            'kiv': OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2),
            'sieve': OnlineSieveIV(dz, dx, degree=2, lam1=lam1, lam2=lam2),
            'dfiv': OnlineDFIV(dz, dx, feature_dim=D_z, sigma_z=sigma_z, 
                              sigma_x=sigma_x, lam1=lam1, lam2=lam2, rng=rng),
            'repr_iv': RepresentationIV(dz, dx, repr_dim=64, lam1=lam1, lam2=lam2, rng=rng),
            'control_func': ControlFunctionIV(dz, dx, lam1=lam1, lam2=lam2),
        }
        
        for t in range(T):
            methods['naive'].update(rff_x.phi(X_obs[t]), Y[t])
            methods['liniv'].update(Z[t], X_obs[t], Y[t])
            methods['kiv'].update(Z[t], X_obs[t], Y[t])
            methods['sieve'].update(Z[t], X_obs[t], Y[t])
            methods['dfiv'].update(Z[t], X_obs[t], Y[t])
            methods['repr_iv'].update(Z[t], X_obs[t], Y[t])
            methods['control_func'].update(Z[t], X_obs[t], Y[t])
        
        for name in method_names:
            model = methods[name]
            if name == 'naive':
                pred = np.array([model.predict(rff_x.phi(X_clean_test[i])) 
                                for i in range(n_test)])
            elif name == 'control_func':
                pred = np.array([model.predict_y_structural(X_clean_test[i]) 
                                for i in range(n_test)])
            else:
                pred = np.array([model.predict_y_from_z(Z_test[i]) 
                                for i in range(n_test)])
            
            mse = np.mean((pred - Y_clean_test)**2)
            final_mse[name].append(mse)
        
        if (r + 1) % 5 == 0:
            heartbeat(f"  Completed run {r+1}/{n_runs}")
    
    results = {
        'rho': rho, 'T': T, 'n_runs': n_runs,
        'final_mse': final_mse,
        'stats': {},
        'significance': compare_methods_significance(final_mse, baseline='naive')
    }
    
    for method in method_names:
        vals = np.array(final_mse[method])
        results['stats'][method] = {
            'mean': np.mean(vals),
            'std': np.std(vals),
            'ci_95': bootstrap_ci(vals, ci_level=0.95)
        }
    
    heartbeat("\nResults Summary:")
    heartbeat("-" * 70)
    for method in method_names:
        s = results['stats'][method]
        ci = s['ci_95']
        heartbeat(f"{method:<15} {s['mean']:.4f} +/- {s['std']:.4f}  "
                 f"[{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]")
    heartbeat("-" * 70)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    means = [results['stats'][m]['mean'] for m in method_names]
    stds = [results['stats'][m]['std'] for m in method_names]
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    ax.bar(method_names, means, yerr=stds, capsize=5, color=colors, alpha=0.8)
    ax.set_ylabel('Causal Test MSE', fontsize=12)
    ax.set_xlabel('Method', fontsize=12)
    ax.set_title(f'Regression Performance (rho={rho}, T={T})', fontsize=14)
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    fig.savefig(os.path.join(outdir, f'regression_baselines_rho{rho}.png'), dpi=200)
    plt.close(fig)
    
    return results


def run_batch_baselines(
    outdir: str,
    T: int = 2000,
    dz: int = 3,
    dx: int = 2,
    rho: float = 0.6,
    n_runs: int = 10,
    seed: int = 0
) -> Dict:
    """Compare batch methods against online methods."""
    heartbeat(f"\n{'='*60}")
    heartbeat(f"Batch vs Online Comparison: rho={rho}, T={T}")
    heartbeat(f"{'='*60}")
    
    f = make_nonlinear_f(dx)
    
    rng_test = np.random.default_rng(123)
    n_test = 300
    Z_test = rng_test.normal(size=(n_test, dz))
    X_clean_test = g_nonlinear(Z_test, dx)
    Y_clean_test = np.array([f(X_clean_test[i]) for i in range(n_test)])
    
    method_names = ['kiv_online', 'kiv_batch', 'deepiv', 'deepgmm']
    final_mse = {m: [] for m in method_names}
    
    for r in range(n_runs):
        Z, X_obs, Y, _ = generate_synth_regression_stream(T, dz, dx, rho, seed=seed+1000*r)
        
        rng = np.random.default_rng(seed + 999 + r)
        rff_z = RFF(dz, 200, 1.0, rng)
        rff_x = RFF(dx, 200, 1.0, rng)
        
        kiv_online = OnlineKIV_RFF(dz, rff_z, rff_x, 1.0, 1.0)
        for t in range(T):
            kiv_online.update(Z[t], X_obs[t], Y[t])
        
        batch_kiv = BatchKIV(sigma_z=1.0, sigma_x=1.0, lam1=0.01, lam2=0.01)
        batch_kiv.fit(Z, X_obs, Y)
        
        deepiv = DeepIV_MLP(dz, dx, hidden_dim=64, lr=0.005, n_epochs=300)
        deepiv.fit(Z, X_obs, Y, seed=seed+r)
        
        deepgmm = DeepGMM_Simple(dz, dx, hidden_dim=64, lr=0.005, n_epochs=300)
        deepgmm.fit(Z, X_obs, Y, seed=seed+r)
        
        pred_online = np.array([kiv_online.predict_y_from_z(Z_test[i]) for i in range(n_test)])
        pred_batch = np.array([batch_kiv.predict_y_from_z(Z_test[i]) for i in range(n_test)])
        pred_deepiv = np.array([deepiv.predict_y_from_z(Z_test[i]) for i in range(n_test)])
        pred_deepgmm = np.array([deepgmm.predict_y_from_x(X_clean_test[i]) for i in range(n_test)])
        
        final_mse['kiv_online'].append(np.mean((pred_online - Y_clean_test)**2))
        final_mse['kiv_batch'].append(np.mean((pred_batch - Y_clean_test)**2))
        final_mse['deepiv'].append(np.mean((pred_deepiv - Y_clean_test)**2))
        final_mse['deepgmm'].append(np.mean((pred_deepgmm - Y_clean_test)**2))
        
        if (r + 1) % 2 == 0:
            heartbeat(f"  Completed run {r+1}/{n_runs}")
    
    results = {
        'final_mse': final_mse,
        'stats': {m: {'mean': np.mean(final_mse[m]), 'std': np.std(final_mse[m])} 
                 for m in method_names}
    }
    
    heartbeat("\nBatch vs Online Results:")
    for m in method_names:
        s = results['stats'][m]
        heartbeat(f"  {m:<15}: {s['mean']:.4f} +/- {s['std']:.4f}")
    
    return results


def run_bandit_all_baselines(
    outdir: str,
    T: int = 5000,
    rho: float = 0.6,
    n_runs: int = 10,
    seed: int = 0
) -> Dict:
    """Run bandit experiment with all baselines."""
    heartbeat(f"\n{'='*60}")
    heartbeat(f"Bandit Experiment: rho={rho}, T={T}, n_runs={n_runs}")
    heartbeat(f"{'='*60}")
    
    P_train = np.linspace(0.7, 2.2, 31)
    dz, dx = 1, 1
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.7
    lam1, lam2 = 1.0, 1.0
    
    beta_coefs = {'naive': 2.0, 'liniv': 2.0, 'kiv': 1.0, 
                  'sieve': 1.5, 'dfiv': 1.0, 'repr_iv': 1.5}
    
    method_names = list(beta_coefs.keys())
    final_regret = {m: [] for m in method_names}
    
    for r in range(n_runs):
        env = PricingEnvIV(rho, seed=seed + 1000 * r)
        
        rng = np.random.default_rng(seed + 12345 + r)
        rff_x = RFF(dx, D_x, sigma_x, rng)
        rff_z = RFF(dz, D_z, sigma_z, rng)
        rff_xz_naive = RFF(dx + dz, D_x, sigma_x, rng)
        
        methods = {
            'naive': OnlineRidge(D_x, lam2),
            'liniv': OnlineLinearIV(dz, dx, lam1, lam2),
            'kiv': OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2),
            'sieve': OnlineSieveIV(dz, dx, degree=2, lam1=lam1, lam2=lam2),
            'dfiv': OnlineDFIV(dz, dx, feature_dim=D_z, sigma_z=sigma_z,
                              sigma_x=sigma_x, lam1=lam1, lam2=lam2, rng=rng),
            'repr_iv': RepresentationIV(dz, dx, repr_dim=64, lam1=lam1, lam2=lam2, rng=rng),
        }
        
        cum_regret = {m: 0.0 for m in method_names}
        mid_p = P_train[len(P_train) // 2]
        
        def structural_x_clean(p, z_scalar):
            return p + env.gamma * env.g(z_scalar)
        
        for t in range(T):
            z_now = env.rng.normal()
            z_array = np.array([z_now])
            
            beta_t = {m: beta_coefs[m] * math.sqrt(max(math.log(t + 2), 1.0)) 
                     for m in method_names}
            
            prices = {}
            
            if t <= 5:
                for m in method_names:
                    prices[m] = mid_p
            else:
                # Naive UCB
                vals = []
                for p in P_train:
                    x_cl = structural_x_clean(p, z_now)
                    xz = np.array([x_cl, z_now])
                    phi = rff_xz_naive.phi(xz)
                    mu = methods['naive'].predict(phi)
                    s2 = methods['naive'].var_proxy(phi)
                    vals.append(mu + beta_t['naive'] * math.sqrt(max(s2, 1e-12)))
                prices['naive'] = P_train[int(np.argmax(vals))]
                
                # LinIV UCB
                vals = []
                for p in P_train:
                    x_cl = structural_x_clean(p, z_now)
                    mu = methods['liniv'].predict_y_from_x(np.array([x_cl]))
                    s2 = methods['liniv'].var_proxy_from_x(np.array([x_cl]))
                    vals.append(mu + beta_t['liniv'] * math.sqrt(max(s2, 1e-12)))
                prices['liniv'] = P_train[int(np.argmax(vals))]
                
                # KIV UCB
                vals = []
                for p in P_train:
                    x_cl = structural_x_clean(p, z_now)
                    vals.append(methods['kiv'].ucb_from_x(np.array([x_cl]), beta_t['kiv']))
                prices['kiv'] = P_train[int(np.argmax(vals))]
                
                # Sieve UCB
                vals = []
                for p in P_train:
                    x_cl = structural_x_clean(p, z_now)
                    mu = methods['sieve'].predict_y_from_x(np.array([x_cl]))
                    s2 = methods['sieve'].var_proxy_from_z(z_array)
                    vals.append(mu + beta_t['sieve'] * math.sqrt(max(s2, 1e-12)))
                prices['sieve'] = P_train[int(np.argmax(vals))]
                
                # DFIV UCB
                vals = []
                for p in P_train:
                    x_cl = structural_x_clean(p, z_now)
                    vals.append(methods['dfiv'].ucb_from_x(np.array([x_cl]), beta_t['dfiv']))
                prices['dfiv'] = P_train[int(np.argmax(vals))]
                
                # Repr IV
                vals = []
                for p in P_train:
                    x_cl = structural_x_clean(p, z_now)
                    mu = methods['repr_iv'].predict_y_from_x(np.array([x_cl]))
                    vals.append(mu + beta_t['repr_iv'] * 0.1)
                prices['repr_iv'] = P_train[int(np.argmax(vals))]
            
            for m in method_names:
                z_obs, x_obs, y_obs, _, f_cau, _ = env.step(prices[m], z_now)
                
                x_clean_grid = P_train + env.gamma * env.g(z_now)
                f_star_z = np.max([env.f(xc) for xc in x_clean_grid])
                cum_regret[m] += f_star_z - f_cau
                
                if m == 'naive':
                    xz_concat = np.concatenate([x_obs, z_obs])
                    methods['naive'].update(rff_xz_naive.phi(xz_concat), y_obs)
                else:
                    methods[m].update(z_obs, x_obs, y_obs)
        
        for m in method_names:
            final_regret[m].append(cum_regret[m])
        
        if (r + 1) % 2 == 0:
            heartbeat(f"  Completed run {r+1}/{n_runs}")
    
    results = {
        'rho': rho, 'T': T, 'n_runs': n_runs,
        'final_regret': final_regret,
        'stats': {},
        'significance': compare_methods_significance(final_regret, baseline='naive')
    }
    
    for method in method_names:
        vals = np.array(final_regret[method])
        results['stats'][method] = {
            'mean': np.mean(vals),
            'std': np.std(vals),
            'ci_95': bootstrap_ci(vals, ci_level=0.95)
        }
    
    heartbeat("\nBandit Results Summary:")
    heartbeat("-" * 70)
    for method in method_names:
        s = results['stats'][method]
        ci = s['ci_95']
        heartbeat(f"{method:<15}: {s['mean']:.1f} +/- {s['std']:.1f}  "
                 f"[{ci['ci_lower']:.1f}, {ci['ci_upper']:.1f}]")
    heartbeat("-" * 70)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    means = [results['stats'][m]['mean'] for m in method_names]
    stds = [results['stats'][m]['std'] for m in method_names]
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b', '#e377c2']
    ax.bar(method_names, means, yerr=stds, capsize=5, color=colors, alpha=0.8)
    ax.set_ylabel('Cumulative Causal Regret', fontsize=12)
    ax.set_xlabel('Method', fontsize=12)
    ax.set_title(f'Bandit Performance (rho={rho}, T={T})', fontsize=14)
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    fig.savefig(os.path.join(outdir, f'bandit_baselines_rho{rho}.png'), dpi=200)
    plt.close(fig)
    
    return results


def print_final_summary(reg_results: Dict, bandit_results: Dict):
    """Print publication-ready summary."""
    
    print("\n" + "=" * 80)
    print("PUBLICATION SUMMARY: IV BASELINES COMPARISON")
    print("=" * 80)
    
    print("\n" + "-" * 80)
    print("REGRESSION EXPERIMENT (Causal Test MSE)")
    print("-" * 80)
    print(f"{'Method':<20} {'Mean':<12} {'Std':<10} {'vs Naive':<15}")
    print("-" * 80)
    
    baseline_mean = reg_results['stats']['naive']['mean']
    for method in reg_results['stats']:
        s = reg_results['stats'][method]
        improvement = 100 * (baseline_mean - s['mean']) / baseline_mean if method != 'naive' else 0
        print(f"{method:<20} {s['mean']:<12.4f} {s['std']:<10.4f} {improvement:>+.1f}%")
    
    print("\n" + "-" * 80)
    print("BANDIT EXPERIMENT (Cumulative Causal Regret)")
    print("-" * 80)
    print(f"{'Method':<20} {'Mean':<12} {'Std':<10} {'vs Naive':<15}")
    print("-" * 80)
    
    baseline_mean = bandit_results['stats']['naive']['mean']
    for method in bandit_results['stats']:
        s = bandit_results['stats'][method]
        improvement = 100 * (baseline_mean - s['mean']) / baseline_mean if method != 'naive' else 0
        print(f"{method:<20} {s['mean']:<12.1f} {s['std']:<10.1f} {improvement:>+.1f}%")
    
    print("\n" + "=" * 80)
    
    print("\nSTATISTICAL SIGNIFICANCE (Regression)")
    print_significance_table(reg_results['significance'], "Causal Test MSE")
    
    print("\nSTATISTICAL SIGNIFICANCE (Bandit)")
    print_significance_table(bandit_results['significance'], "Cumulative Regret")
    
    print("\n" + "=" * 80)
    print("LaTeX Table for Paper")
    print("=" * 80)
    print(generate_latex_table(reg_results['significance'], 
                               caption="Regression: Statistical Significance"))


def main():
    """Run all experiments with baselines."""
    outdir = "./figs_baselines"
    ensure_dir(outdir)
    set_seed(42)
    
    heartbeat("=" * 70)
    heartbeat("Running Experiments with Literature Baselines")
    heartbeat("From arXiv:2010.07154 (DFIV) and arXiv:2310.01865 (CBRL.CIV)")
    heartbeat("=" * 70)
    
    n_runs = 10  # Set to 20+ for final submission
    
    reg_results = run_regression_all_baselines(
        outdir, T=3000, dz=3, dx=2, rho=0.6, n_runs=n_runs, seed=0
    )
    
    batch_results = run_batch_baselines(
        outdir, T=1500, dz=3, dx=2, rho=0.6, n_runs=5, seed=1
    )
    
    bandit_results = run_bandit_all_baselines(
        outdir, T=4000, rho=0.6, n_runs=n_runs, seed=2
    )
    
    print_final_summary(reg_results, bandit_results)
    
    heartbeat("\n" + "=" * 70)
    heartbeat("[DONE] All baseline experiments complete.")
    heartbeat(f"Figures saved to: {outdir}")
    heartbeat("=" * 70)


if __name__ == "__main__":
    main()
