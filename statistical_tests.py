#!/usr/bin/env python3
"""
Statistical Significance Tests for Kernel-IV Experiments
=========================================================

Adds:
1. Paired t-tests and Wilcoxon tests comparing methods
2. Bootstrap confidence intervals
3. Summary tables with significance stars
4. Instrument diagnostic tests

For Management Science submission.
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# 1. Paired Hypothesis Tests (compare methods across runs)
# =============================================================================

def paired_ttest(x: np.ndarray, y: np.ndarray, alternative: str = 'less') -> Dict:
    """
    Paired t-test: H0: mean(x) >= mean(y) vs H1: mean(x) < mean(y)
    
    Use when comparing final MSE or regret: is KIV significantly better?
    
    Args:
        x: Method A results (e.g., KIV regret per run)
        y: Method B results (e.g., Naive regret per run)
        alternative: 'less' (x < y), 'greater', or 'two-sided'
    
    Returns:
        dict with t-statistic, p-value, and significance level
    """
    t_stat, p_value = stats.ttest_rel(x, y, alternative=alternative)
    
    return {
        't_statistic': t_stat,
        'p_value': p_value,
        'significant_01': p_value < 0.01,
        'significant_05': p_value < 0.05,
        'significant_10': p_value < 0.10,
        'stars': '***' if p_value < 0.01 else ('**' if p_value < 0.05 else ('*' if p_value < 0.10 else ''))
    }


def paired_wilcoxon(x: np.ndarray, y: np.ndarray, alternative: str = 'less') -> Dict:
    """
    Wilcoxon signed-rank test (non-parametric alternative to paired t-test).
    
    More robust with small samples or non-normal distributions.
    """
    # Handle ties and zero differences
    diff = x - y
    diff = diff[diff != 0]
    
    if len(diff) < 5:
        return {
            'statistic': np.nan,
            'p_value': np.nan,
            'stars': '(n<5)',
            'significant_05': False
        }
    
    stat, p_value = stats.wilcoxon(x, y, alternative=alternative)
    
    return {
        'statistic': stat,
        'p_value': p_value,
        'significant_01': p_value < 0.01,
        'significant_05': p_value < 0.05,
        'significant_10': p_value < 0.10,
        'stars': '***' if p_value < 0.01 else ('**' if p_value < 0.05 else ('*' if p_value < 0.10 else ''))
    }


def compare_methods_significance(
    results: Dict[str, List[float]],
    baseline: str = 'naive',
    metric_name: str = 'Final Regret'
) -> Dict:
    """
    Compare all methods against a baseline using paired tests.
    
    Args:
        results: dict mapping method name -> list of per-run results
        baseline: which method to compare against
        metric_name: for display
    
    Returns:
        dict with test results for each comparison
    """
    comparisons = {}
    baseline_vals = np.array(results[baseline])
    
    for method, vals in results.items():
        if method == baseline:
            continue
        
        vals = np.array(vals)
        
        comparisons[f'{method}_vs_{baseline}'] = {
            'method': method,
            'baseline': baseline,
            'method_mean': np.mean(vals),
            'method_std': np.std(vals),
            'baseline_mean': np.mean(baseline_vals),
            'baseline_std': np.std(baseline_vals),
            'improvement_pct': 100 * (np.mean(baseline_vals) - np.mean(vals)) / np.mean(baseline_vals),
            'ttest': paired_ttest(vals, baseline_vals, alternative='less'),
            'wilcoxon': paired_wilcoxon(vals, baseline_vals, alternative='less')
        }
    
    return comparisons


def print_significance_table(comparisons: Dict, metric_name: str = 'Final Regret'):
    """Print a formatted significance table."""
    print(f"\n{'='*70}")
    print(f"Statistical Significance Tests: {metric_name}")
    print(f"{'='*70}")
    print(f"{'Comparison':<25} {'Improvement':<12} {'t-test p':<12} {'Wilcoxon p':<12} {'Sig':<6}")
    print(f"{'-'*70}")
    
    for key, comp in comparisons.items():
        imp = f"{comp['improvement_pct']:.1f}%"
        t_p = f"{comp['ttest']['p_value']:.4f}"
        w_p = f"{comp['wilcoxon']['p_value']:.4f}"
        stars = comp['ttest']['stars']
        
        print(f"{comp['method']} vs {comp['baseline']:<14} {imp:<12} {t_p:<12} {w_p:<12} {stars:<6}")
    
    print(f"{'-'*70}")
    print("Significance: *** p<0.01, ** p<0.05, * p<0.10")
    print(f"{'='*70}\n")


# =============================================================================
# 2. Bootstrap Confidence Intervals
# =============================================================================

def bootstrap_ci(
    data: np.ndarray,
    statistic: callable = np.mean,
    n_bootstrap: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42
) -> Dict:
    """
    Compute bootstrap confidence interval for a statistic.
    
    Args:
        data: 1D array of observations
        statistic: function to compute (default: mean)
        n_bootstrap: number of bootstrap samples
        ci_level: confidence level (0.95 = 95% CI)
    
    Returns:
        dict with point estimate, CI bounds, and standard error
    """
    rng = np.random.default_rng(seed)
    n = len(data)
    
    # Bootstrap resampling
    boot_stats = np.array([
        statistic(rng.choice(data, size=n, replace=True))
        for _ in range(n_bootstrap)
    ])
    
    alpha = 1 - ci_level
    ci_lower = np.percentile(boot_stats, 100 * alpha / 2)
    ci_upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))
    
    return {
        'estimate': statistic(data),
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'ci_level': ci_level,
        'std_error': np.std(boot_stats),
        'bias': np.mean(boot_stats) - statistic(data)
    }


def bootstrap_difference_test(
    x: np.ndarray,
    y: np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 42
) -> Dict:
    """
    Bootstrap test for difference in means.
    
    Tests H0: mean(x) >= mean(y) vs H1: mean(x) < mean(y)
    
    Returns p-value as proportion of bootstrap samples where x >= y.
    """
    rng = np.random.default_rng(seed)
    n_x, n_y = len(x), len(y)
    
    observed_diff = np.mean(x) - np.mean(y)
    
    # Bootstrap under null (centered)
    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)
    pooled = np.concatenate([x_centered, y_centered])
    
    boot_diffs = []
    for _ in range(n_bootstrap):
        boot_x = rng.choice(pooled, size=n_x, replace=True)
        boot_y = rng.choice(pooled, size=n_y, replace=True)
        boot_diffs.append(np.mean(boot_x) - np.mean(boot_y))
    
    boot_diffs = np.array(boot_diffs)
    p_value = np.mean(boot_diffs <= observed_diff)
    
    return {
        'observed_diff': observed_diff,
        'p_value': p_value,
        'significant_05': p_value < 0.05,
        'stars': '***' if p_value < 0.01 else ('**' if p_value < 0.05 else ('*' if p_value < 0.10 else ''))
    }


# =============================================================================
# 3. Instrument Diagnostic Tests
# =============================================================================

def first_stage_f_test(Z: np.ndarray, X: np.ndarray) -> Dict:
    """
    First-stage F-statistic for instrument relevance.
    
    Rule of thumb: F > 10 indicates strong instruments (Staiger & Stock, 1997)
    
    Args:
        Z: Instruments (T x dz)
        X: Endogenous variable (T x dx or T,)
    
    Returns:
        dict with F-statistic, p-value, and strength assessment
    """
    Z = np.atleast_2d(Z)
    X = np.atleast_1d(X).flatten()
    
    if Z.shape[0] != len(X):
        Z = Z.T
    
    T, dz = Z.shape
    
    # Add constant
    Z_const = np.column_stack([np.ones(T), Z])
    
    # OLS: X on Z
    beta = np.linalg.lstsq(Z_const, X, rcond=None)[0]
    X_hat = Z_const @ beta
    residuals = X - X_hat
    
    # F-statistic (joint significance of instruments, excluding constant)
    SSR_restricted = np.sum((X - np.mean(X))**2)  # Only constant
    SSR_unrestricted = np.sum(residuals**2)
    
    df1 = dz  # Number of instruments
    df2 = T - dz - 1  # Residual df
    
    F_stat = ((SSR_restricted - SSR_unrestricted) / df1) / (SSR_unrestricted / df2)
    p_value = 1 - stats.f.cdf(F_stat, df1, df2)
    
    # R-squared
    R2 = 1 - SSR_unrestricted / SSR_restricted
    
    return {
        'F_statistic': F_stat,
        'p_value': p_value,
        'R_squared': R2,
        'df1': df1,
        'df2': df2,
        'strong_instruments': F_stat > 10,
        'assessment': 'Strong' if F_stat > 10 else ('Moderate' if F_stat > 5 else 'Weak')
    }


def partial_f_test(Z: np.ndarray, X: np.ndarray, controls: Optional[np.ndarray] = None) -> Dict:
    """
    Partial F-test: relevance of instruments after controlling for other variables.
    """
    Z = np.atleast_2d(Z)
    X = np.atleast_1d(X).flatten()
    
    if Z.shape[0] != len(X):
        Z = Z.T
    
    T, dz = Z.shape
    
    if controls is not None:
        controls = np.atleast_2d(controls)
        if controls.shape[0] != T:
            controls = controls.T
        # Partial out controls
        Z_orth = Z - controls @ np.linalg.lstsq(controls, Z, rcond=None)[0]
        X_orth = X - controls @ np.linalg.lstsq(controls, X, rcond=None)[0]
    else:
        Z_orth = Z - np.mean(Z, axis=0)
        X_orth = X - np.mean(X)
    
    # F-test on orthogonalized data
    return first_stage_f_test(Z_orth, X_orth)


def sargan_hansen_test(Z: np.ndarray, X: np.ndarray, Y: np.ndarray, beta_iv: np.ndarray) -> Dict:
    """
    Sargan-Hansen J-test for overidentifying restrictions.
    
    Tests whether instruments are valid (uncorrelated with structural error).
    Only applicable when dz > dx (overidentified).
    
    H0: Instruments are valid (exogenous)
    H1: At least one instrument is invalid
    
    Small p-value -> reject validity of instruments
    """
    Z = np.atleast_2d(Z)
    X = np.atleast_2d(X)
    Y = np.atleast_1d(Y).flatten()
    beta_iv = np.atleast_1d(beta_iv).flatten()
    
    if Z.shape[0] != len(Y):
        Z = Z.T
    if X.shape[0] != len(Y):
        X = X.T
    
    T, dz = Z.shape
    dx = X.shape[1] if X.ndim > 1 else 1
    
    if dz <= dx:
        return {
            'J_statistic': np.nan,
            'p_value': np.nan,
            'df': 0,
            'overidentified': False,
            'note': 'Just-identified: no overidentification test possible'
        }
    
    # Structural residuals
    residuals = Y - X @ beta_iv
    
    # J-statistic: T * R² from regression of residuals on Z
    Z_const = np.column_stack([np.ones(T), Z])
    gamma = np.linalg.lstsq(Z_const, residuals, rcond=None)[0]
    resid_hat = Z_const @ gamma
    
    R2 = 1 - np.sum((residuals - resid_hat)**2) / np.sum((residuals - np.mean(residuals))**2)
    J_stat = T * R2
    
    df = dz - dx  # Degrees of overidentification
    p_value = 1 - stats.chi2.cdf(J_stat, df)
    
    return {
        'J_statistic': J_stat,
        'p_value': p_value,
        'df': df,
        'overidentified': True,
        'valid_instruments': p_value > 0.05,
        'assessment': 'Valid' if p_value > 0.05 else 'Potentially invalid'
    }


# =============================================================================
# 4. Effect Size Measures
# =============================================================================

def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cohen's d effect size for difference between two groups.
    
    |d| < 0.2: small, 0.2-0.8: medium, > 0.8: large
    """
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx-1)*np.var(x, ddof=1) + (ny-1)*np.var(y, ddof=1)) / (nx + ny - 2))
    return (np.mean(x) - np.mean(y)) / pooled_std


def improvement_ratio(baseline: np.ndarray, improved: np.ndarray) -> Dict:
    """
    Compute improvement ratio with confidence interval.
    """
    ratio = np.mean(baseline) / np.mean(improved)
    
    # Bootstrap CI for ratio
    boot_ci = bootstrap_ci(
        np.column_stack([baseline, improved]),
        statistic=lambda x: np.mean(x[:, 0]) / np.mean(x[:, 1]),
        n_bootstrap=5000
    )
    
    return {
        'ratio': ratio,
        'improvement_pct': 100 * (ratio - 1),
        'ci_lower': boot_ci['ci_lower'],
        'ci_upper': boot_ci['ci_upper']
    }


# =============================================================================
# 5. Integration with Experiment Results
# =============================================================================

def analyze_regression_results(
    mse_results: Dict[str, List[np.ndarray]],
    method_names: List[str] = ['naive', 'liniv', 'kiv']
) -> Dict:
    """
    Analyze regression experiment results with statistical tests.
    
    Args:
        mse_results: dict mapping method -> list of MSE trajectories per run
    
    Returns:
        dict with significance tests and confidence intervals
    """
    # Extract final MSE per run
    final_mse = {
        method: [traj[-1] for traj in mse_results[method]]
        for method in method_names
    }
    
    analysis = {
        'final_mse_stats': {},
        'comparisons': {},
        'effect_sizes': {}
    }
    
    # Summary stats with bootstrap CIs
    for method in method_names:
        vals = np.array(final_mse[method])
        analysis['final_mse_stats'][method] = {
            'mean': np.mean(vals),
            'std': np.std(vals),
            'ci_95': bootstrap_ci(vals, ci_level=0.95)
        }
    
    # Pairwise comparisons (KIV vs others)
    if 'kiv' in method_names:
        kiv_vals = np.array(final_mse['kiv'])
        for method in method_names:
            if method != 'kiv':
                other_vals = np.array(final_mse[method])
                analysis['comparisons'][f'kiv_vs_{method}'] = {
                    'ttest': paired_ttest(kiv_vals, other_vals, alternative='less'),
                    'wilcoxon': paired_wilcoxon(kiv_vals, other_vals, alternative='less'),
                    'cohens_d': cohens_d(kiv_vals, other_vals),
                    'improvement_pct': 100 * (np.mean(other_vals) - np.mean(kiv_vals)) / np.mean(other_vals)
                }
    
    return analysis


def analyze_bandit_results(
    regret_results: Dict[str, List[np.ndarray]],
    method_names: List[str] = ['naive', 'liniv', 'kiv']
) -> Dict:
    """
    Analyze bandit experiment results with statistical tests.
    """
    # Extract final cumulative regret per run
    final_regret = {
        method: [traj[-1] for traj in regret_results[method]]
        for method in method_names
    }
    
    analysis = {
        'final_regret_stats': {},
        'comparisons': {}
    }
    
    # Summary stats
    for method in method_names:
        vals = np.array(final_regret[method])
        analysis['final_regret_stats'][method] = {
            'mean': np.mean(vals),
            'std': np.std(vals),
            'ci_95': bootstrap_ci(vals, ci_level=0.95)
        }
    
    # Pairwise comparisons
    if 'kiv' in method_names:
        kiv_vals = np.array(final_regret['kiv'])
        for method in method_names:
            if method != 'kiv':
                other_vals = np.array(final_regret[method])
                analysis['comparisons'][f'kiv_vs_{method}'] = {
                    'ttest': paired_ttest(kiv_vals, other_vals, alternative='less'),
                    'wilcoxon': paired_wilcoxon(kiv_vals, other_vals, alternative='less'),
                    'improvement_pct': 100 * (np.mean(other_vals) - np.mean(kiv_vals)) / np.mean(other_vals)
                }
    
    return analysis


def generate_latex_table(
    comparisons: Dict,
    caption: str = "Statistical Significance Tests"
) -> str:
    """
    Generate LaTeX table for MS submission.
    """
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Comparison & Improvement (\%) & $t$-test $p$ & Wilcoxon $p$ & Sig. \\",
        r"\midrule"
    ]
    
    for key, comp in comparisons.items():
        method = comp.get('method', key.split('_vs_')[0])
        baseline = comp.get('baseline', key.split('_vs_')[1])
        imp = comp['improvement_pct']
        t_p = comp['ttest']['p_value']
        w_p = comp['wilcoxon']['p_value']
        stars = comp['ttest']['stars']
        
        lines.append(
            f"{method} vs {baseline} & {imp:.1f} & {t_p:.4f} & {w_p:.4f} & {stars} \\\\"
        )
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}",
        r"\small",
        r"\item Significance levels: *** $p<0.01$, ** $p<0.05$, * $p<0.10$",
        r"\end{tablenotes}",
        r"\end{table}"
    ])
    
    return "\n".join(lines)


# =============================================================================
# Demo
# =============================================================================

if __name__ == "__main__":
    print("Statistical Significance Testing Demo")
    print("=" * 50)
    
    # Simulate experiment results
    np.random.seed(42)
    n_runs = 15
    
    # Simulated final regrets (KIV should be lower)
    results = {
        'naive': 1000 + 200 * np.random.randn(n_runs),
        'liniv': 800 + 150 * np.random.randn(n_runs),
        'kiv': 600 + 100 * np.random.randn(n_runs)
    }
    
    # Run comparisons
    comparisons = compare_methods_significance(results, baseline='naive')
    print_significance_table(comparisons, metric_name='Final Cumulative Regret')
    
    # Also compare KIV vs LinIV
    comparisons_liniv = compare_methods_significance(results, baseline='liniv')
    print_significance_table(comparisons_liniv, metric_name='Final Cumulative Regret')
    
    # Bootstrap CI example
    print("\nBootstrap 95% CI for KIV regret:")
    ci = bootstrap_ci(results['kiv'])
    print(f"  Mean: {ci['estimate']:.1f}")
    print(f"  95% CI: [{ci['ci_lower']:.1f}, {ci['ci_upper']:.1f}]")
    print(f"  SE: {ci['std_error']:.1f}")
    
    # Instrument test example
    print("\nFirst-stage F-test example:")
    Z = np.random.randn(100, 2)  # 2 instruments
    X = 0.5 * Z[:, 0] + 0.3 * Z[:, 1] + 0.2 * np.random.randn(100)
    f_test = first_stage_f_test(Z, X)
    print(f"  F-statistic: {f_test['F_statistic']:.2f}")
    print(f"  p-value: {f_test['p_value']:.4f}")
    print(f"  Assessment: {f_test['assessment']} instruments")
    
    # LaTeX table
    print("\n" + "=" * 50)
    print("LaTeX Table:")
    print("=" * 50)
    print(generate_latex_table(comparisons))
