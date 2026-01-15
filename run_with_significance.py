#!/usr/bin/env python3
"""
Run Experiments with Statistical Significance Analysis
=======================================================

This shows how to:
1. Run experiments with enough replications
2. Compute p-values and confidence intervals
3. Generate publication-ready tables

Key recommendations for MS:
- n_runs >= 20 for reliable p-values
- Report both t-test AND Wilcoxon (robustness)
- Include effect sizes (Cohen's d)
- Show bootstrap CIs for small samples
"""

import numpy as np
import os
from typing import Dict, List

# Import experiment functions
from experiment_ms_revised import (
    exp_regression_causal_eval,
    exp_pricing_bandit_sweep,
    exp_gasoline_demand,
    ensure_dir,
    set_seed,
    heartbeat,
    OnlineRidge, OnlineLinearIV, OnlineKIV_RFF, RFF
)

# Import statistical tests
from statistical_tests import (
    compare_methods_significance,
    print_significance_table,
    bootstrap_ci,
    first_stage_f_test,
    sargan_hansen_test,
    generate_latex_table,
    paired_ttest,
    cohens_d
)

from load_gasoline_data import prepare_gasoline_data_for_kiv


def run_regression_with_significance(
    outdir: str,
    T: int = 4000,
    dz: int = 3,
    dx: int = 2,
    rho: float = 0.6,
    n_runs: int = 20,  # Need >= 20 for reliable p-values
    seed: int = 0
) -> Dict:
    """
    Run regression experiment and compute statistical significance.
    """
    from experiment_ms_revised import (
        generate_synth_regression_stream, make_nonlinear_f, g_nonlinear
    )
    
    heartbeat(f"\nRunning regression experiment: ρ={rho}, n_runs={n_runs}")
    
    f = make_nonlinear_f(dx)
    
    # Fixed test set
    rng_test = np.random.default_rng(123)
    n_test = 400
    Z_test = rng_test.normal(size=(n_test, dz))
    X_clean_test = g_nonlinear(Z_test, dx)
    Y_clean_test = np.array([f(X_clean_test[i]) for i in range(n_test)])
    
    D_z, D_x = 250, 250
    sigma_z, sigma_x = 1.0, 1.0
    lam1, lam2 = 1.0, 1.0
    
    # Store final MSE per run
    final_mse = {'naive': [], 'liniv': [], 'kiv': []}
    
    for r in range(n_runs):
        Z, X_obs, Y, _ = generate_synth_regression_stream(T, dz, dx, rho, seed=seed+1000*r)
        
        rng = np.random.default_rng(seed + 999 + r)
        rff_z = RFF(dz, D_z, sigma_z, rng)
        rff_x = RFF(dx, D_x, sigma_x, rng)
        
        naive = OnlineRidge(D_x, lam2)
        liniv = OnlineLinearIV(dz, dx, lam1, lam2)
        kiv = OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2)
        
        for t in range(T):
            naive.update(rff_x.phi(X_obs[t]), Y[t])
            liniv.update(Z[t], X_obs[t], Y[t])
            kiv.update(Z[t], X_obs[t], Y[t])
        
        # Evaluate on clean test set
        predN = np.array([naive.predict(rff_x.phi(X_clean_test[i])) for i in range(n_test)])
        predL = np.array([liniv.predict_y_from_z(Z_test[i]) for i in range(n_test)])
        predK = np.array([kiv.predict_y_from_z(Z_test[i]) for i in range(n_test)])
        
        final_mse['naive'].append(np.mean((predN - Y_clean_test)**2))
        final_mse['liniv'].append(np.mean((predL - Y_clean_test)**2))
        final_mse['kiv'].append(np.mean((predK - Y_clean_test)**2))
        
        if (r + 1) % 5 == 0:
            heartbeat(f"  Completed run {r+1}/{n_runs}")
    
    # Statistical analysis
    results = {
        'rho': rho,
        'n_runs': n_runs,
        'T': T,
        'final_mse': final_mse
    }
    
    # Summary statistics with CIs
    results['stats'] = {}
    for method in ['naive', 'liniv', 'kiv']:
        vals = np.array(final_mse[method])
        results['stats'][method] = {
            'mean': np.mean(vals),
            'std': np.std(vals),
            'ci_95': bootstrap_ci(vals, ci_level=0.95)
        }
    
    # Significance tests
    results['significance'] = compare_methods_significance(final_mse, baseline='naive')
    
    # Also test KIV vs LinIV
    kiv_vs_liniv = {
        'ttest': paired_ttest(
            np.array(final_mse['kiv']), 
            np.array(final_mse['liniv']), 
            alternative='less'
        ),
        'cohens_d': cohens_d(
            np.array(final_mse['kiv']), 
            np.array(final_mse['liniv'])
        ),
        'improvement_pct': 100 * (
            np.mean(final_mse['liniv']) - np.mean(final_mse['kiv'])
        ) / np.mean(final_mse['liniv'])
    }
    results['kiv_vs_liniv'] = kiv_vs_liniv
    
    return results


def run_bandit_with_significance(
    outdir: str,
    T: int = 5000,
    rho: float = 0.6,
    n_runs: int = 20,
    seed: int = 0
) -> Dict:
    """
    Run bandit experiment and compute statistical significance.
    """
    from experiment_ms_revised import PricingEnvIV
    import math
    
    heartbeat(f"\nRunning bandit experiment: ρ={rho}, n_runs={n_runs}")
    
    P_train = np.linspace(0.7, 2.2, 31)
    dz, dx = 1, 1
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.7
    lam1, lam2 = 1.0, 1.0
    
    beta0_naive, beta0_liniv, beta0_kiv = 2.0, 2.0, 1.0
    
    final_regret = {'naive': [], 'liniv': [], 'kiv': []}
    
    for r in range(n_runs):
        env = PricingEnvIV(rho, seed=seed + 1000 * r)
        
        rng = np.random.default_rng(seed + 12345 + r)
        rff_x = RFF(dx, D_x, sigma_x, rng)
        rff_z = RFF(dz, D_z, sigma_z, rng)
        rff_xz_naive = RFF(dx + dz, D_x, sigma_x, rng)
        
        naive = OnlineRidge(D_x, lam2)
        liniv = OnlineLinearIV(dz, dx, lam1, lam2)
        kiv = OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2)
        
        cum_regret = {'naive': 0.0, 'liniv': 0.0, 'kiv': 0.0}
        mid_p = P_train[len(P_train) // 2]
        
        def structural_x_clean(p, z_scalar):
            return p + env.gamma * env.g(z_scalar)
        
        for t in range(T):
            z_now = env.rng.normal()
            z_array = np.array([z_now])
            
            betaN = beta0_naive * math.sqrt(max(math.log(t + 2), 1.0))
            betaL = beta0_liniv * math.sqrt(max(math.log(t + 2), 1.0))
            betaK = beta0_kiv * math.sqrt(max(math.log(t + 2), 1.0))
            
            # Choose prices
            if t <= 5:
                pN = pL = pK = mid_p
            else:
                # Naive
                vals = []
                for p in P_train:
                    x_cl = structural_x_clean(p, z_now)
                    xz = np.array([x_cl, z_now])
                    phi = rff_xz_naive.phi(xz)
                    mu = naive.predict(phi)
                    s2 = naive.var_proxy(phi)
                    vals.append(mu + betaN * math.sqrt(max(s2, 1e-12)))
                pN = P_train[int(np.argmax(vals))]
                
                # LinIV
                vals = []
                for p in P_train:
                    x_cl = structural_x_clean(p, z_now)
                    mu = liniv.predict_y_from_x(np.array([x_cl]))
                    s2 = liniv.var_proxy_from_x(np.array([x_cl]))
                    vals.append(mu + betaL * math.sqrt(max(s2, 1e-12)))
                pL = P_train[int(np.argmax(vals))]
                
                # KIV
                vals = []
                for p in P_train:
                    x_cl = structural_x_clean(p, z_now)
                    vals.append(kiv.ucb_from_x(np.array([x_cl]), betaK))
                pK = P_train[int(np.argmax(vals))]
            
            # Environment steps
            zN, xN, yN, _, f_cauN, _ = env.step(pN, z_now)
            zL, xL, yL, _, f_cauL, _ = env.step(pL, z_now)
            zK, xK, yK, _, f_cauK, _ = env.step(pK, z_now)
            
            # Oracle
            x_clean_grid = P_train + env.gamma * env.g(z_now)
            f_star_z = np.max([env.f(xc) for xc in x_clean_grid])
            
            cum_regret['naive'] += f_star_z - f_cauN
            cum_regret['liniv'] += f_star_z - f_cauL
            cum_regret['kiv'] += f_star_z - f_cauK
            
            # Updates
            xz_concat = np.concatenate([xN, zN])
            naive.update(rff_xz_naive.phi(xz_concat), yN)
            liniv.update(zL, xL, yL)
            kiv.update(zK, xK, yK)
        
        for key in ['naive', 'liniv', 'kiv']:
            final_regret[key].append(cum_regret[key])
        
        if (r + 1) % 5 == 0:
            heartbeat(f"  Completed run {r+1}/{n_runs}")
    
    # Statistical analysis
    results = {
        'rho': rho,
        'n_runs': n_runs,
        'T': T,
        'final_regret': final_regret,
        'stats': {},
        'significance': compare_methods_significance(final_regret, baseline='naive')
    }
    
    for method in ['naive', 'liniv', 'kiv']:
        vals = np.array(final_regret[method])
        results['stats'][method] = {
            'mean': np.mean(vals),
            'std': np.std(vals),
            'ci_95': bootstrap_ci(vals, ci_level=0.95)
        }
    
    return results


def analyze_gasoline_with_bootstrap(
    n_bootstrap: int = 1000,
    seed: int = 42
) -> Dict:
    """
    Analyze gasoline data with bootstrap standard errors for elasticity.
    """
    heartbeat("\nAnalyzing gasoline data with bootstrap...")
    
    data = prepare_gasoline_data_for_kiv(1970, 1999)
    years = data['years']
    T = data['T']
    X = data['X']
    Y = data['Y']
    Z = data['Z']
    
    # Instrument diagnostics
    f_test = first_stage_f_test(Z, X)
    heartbeat(f"  First-stage F-statistic: {f_test['F_statistic']:.2f} ({f_test['assessment']})")
    
    # Bootstrap elasticity estimates
    rng = np.random.default_rng(seed)
    
    elasticities_naive = []
    elasticities_liniv = []
    elasticities_kiv = []
    
    for b in range(n_bootstrap):
        # Resample with replacement
        idx = rng.choice(T, size=T, replace=True)
        X_b = X[idx]
        Y_b = Y[idx]
        Z_b = Z[idx]
        
        # Fit models on bootstrap sample
        dz, dx = 2, 1
        D_z, D_x = 100, 100
        
        rng_model = np.random.default_rng(seed + b)
        rff_z = RFF(dz, D_z, 1.0, rng_model)
        rff_x = RFF(dx, D_x, 1.0, rng_model)
        
        naive = OnlineRidge(D_x, 0.5)
        liniv = OnlineLinearIV(dz, dx, 0.5, 0.5)
        kiv = OnlineKIV_RFF(dz, rff_z, rff_x, 0.5, 0.5)
        
        for t in range(T):
            naive.update(rff_x.phi(np.array([X_b[t]])), Y_b[t])
            liniv.update(Z_b[t], np.array([X_b[t]]), Y_b[t])
            kiv.update(Z_b[t], np.array([X_b[t]]), Y_b[t])
        
        # Compute elasticities
        x_grid = np.linspace(X.min(), X.max(), 20)
        
        pred_naive = [naive.predict(rff_x.phi(np.array([xi]))) for xi in x_grid]
        grad_naive = np.gradient(pred_naive, x_grid)
        elasticities_naive.append(np.mean(grad_naive))
        
        elasticities_liniv.append(float(liniv.beta()[0]))
        
        pred_kiv = [kiv.predict_y_from_x(np.array([xi])) for xi in x_grid]
        grad_kiv = np.gradient(pred_kiv, x_grid)
        elasticities_kiv.append(np.mean(grad_kiv))
        
        if (b + 1) % 200 == 0:
            heartbeat(f"  Bootstrap iteration {b+1}/{n_bootstrap}")
    
    # Compute CIs
    def ci_from_bootstrap(vals, level=0.95):
        alpha = 1 - level
        return {
            'mean': np.mean(vals),
            'std': np.std(vals),
            'ci_lower': np.percentile(vals, 100 * alpha / 2),
            'ci_upper': np.percentile(vals, 100 * (1 - alpha / 2))
        }
    
    results = {
        'naive': ci_from_bootstrap(elasticities_naive),
        'liniv': ci_from_bootstrap(elasticities_liniv),
        'kiv': ci_from_bootstrap(elasticities_kiv),
        'f_test': f_test,
        'literature_benchmark': -0.3  # Hughes et al., Espey etc.
    }
    
    return results


def print_results_summary(reg_results: Dict, bandit_results: Dict, gas_results: Dict):
    """Print comprehensive results summary for MS submission."""
    
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY FOR MANAGEMENT SCIENCE SUBMISSION")
    print("=" * 70)
    
    # Regression results
    print("\n1. SYNTHETIC REGRESSION (Causal Test MSE)")
    print("-" * 50)
    print(f"   ρ = {reg_results['rho']}, T = {reg_results['T']}, n_runs = {reg_results['n_runs']}")
    print()
    for method in ['naive', 'liniv', 'kiv']:
        s = reg_results['stats'][method]
        ci = s['ci_95']
        print(f"   {method.upper():8s}: {s['mean']:.4f} ± {s['std']:.4f}")
        print(f"            95% CI: [{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]")
    
    print()
    print_significance_table(reg_results['significance'], "Causal Test MSE")
    
    if 'kiv_vs_liniv' in reg_results:
        kvl = reg_results['kiv_vs_liniv']
        print(f"   KIV vs LinIV: {kvl['improvement_pct']:.1f}% improvement, "
              f"p={kvl['ttest']['p_value']:.4f} {kvl['ttest']['stars']}")
    
    # Bandit results
    print("\n2. PRICING BANDIT (Cumulative Causal Regret)")
    print("-" * 50)
    print(f"   ρ = {bandit_results['rho']}, T = {bandit_results['T']}, n_runs = {bandit_results['n_runs']}")
    print()
    for method in ['naive', 'liniv', 'kiv']:
        s = bandit_results['stats'][method]
        ci = s['ci_95']
        print(f"   {method.upper():8s}: {s['mean']:.1f} ± {s['std']:.1f}")
        print(f"            95% CI: [{ci['ci_lower']:.1f}, {ci['ci_upper']:.1f}]")
    
    print()
    print_significance_table(bandit_results['significance'], "Final Cumulative Regret")
    
    # Gasoline results
    print("\n3. GASOLINE DEMAND (Elasticity Estimates)")
    print("-" * 50)
    print(f"   First-stage F-stat: {gas_results['f_test']['F_statistic']:.1f} "
          f"({gas_results['f_test']['assessment']} instruments)")
    print(f"   Literature benchmark: {gas_results['literature_benchmark']}")
    print()
    for method in ['naive', 'liniv', 'kiv']:
        s = gas_results[method]
        print(f"   {method.upper():8s}: {s['mean']:.3f}")
        print(f"            95% CI: [{s['ci_lower']:.3f}, {s['ci_upper']:.3f}]")
    
    print("\n" + "=" * 70)
    
    # LaTeX table for paper
    print("\nLaTeX Table (copy to paper):")
    print("-" * 50)
    print(generate_latex_table(reg_results['significance'], 
                               caption="Statistical Significance: Causal Test MSE"))


def main():
    """Run experiments with statistical significance analysis."""
    outdir = "./figs_significance"
    ensure_dir(outdir)
    set_seed(42)
    
    heartbeat("=" * 60)
    heartbeat("Running Experiments with Statistical Significance")
    heartbeat("=" * 60)
    
    # For publication, use n_runs >= 20
    # For testing, use n_runs = 10
    n_runs = 20  # <-- Set to 20+ for final submission
    
    # 1. Regression
    reg_results = run_regression_with_significance(
        outdir, T=4000, rho=0.6, n_runs=n_runs, seed=0
    )
    
    # 2. Bandit
    bandit_results = run_bandit_with_significance(
        outdir, T=5000, rho=0.6, n_runs=n_runs, seed=1
    )
    
    # 3. Gasoline (bootstrap for small sample)
    gas_results = analyze_gasoline_with_bootstrap(n_bootstrap=500, seed=42)
    
    # Print summary
    print_results_summary(reg_results, bandit_results, gas_results)
    
    heartbeat("\n[DONE] All experiments with significance analysis complete.")


if __name__ == "__main__":
    main()
