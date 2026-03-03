# Kernel-IV: Online Kernel Instrumental Variable Regression

Experiment code for the paper *Online Kernel Instrumental Variable Regression for Causal Bandits and Reinforcement Learning* (Shukla & Basu, Management Science submission).

## Quick Start

```bash
pip install -r requirements.txt

# Run all main experiments (sin/cos, RKHS, bandit, gasoline, sensitivities)
python experiment_ms_revised.py

# Run sepsis MDP experiment (+ bridge OPE comparison)
python experiment_sepsis_mdp.py

# Run weak-IV robustness experiment
python experiment_weak_iv.py
# or with custom args:
python experiment_weak_iv.py --episodes 1000 --runs 15 --rho 0.6
```

All scripts auto-detect CPU cores. Override with `MAX_WORKERS=N` (environment variable) or `--workers N` (weak-IV CLI).

## Repository Structure

```
experiment_ms_revised.py      Main experiments (7 total):
                               1. Sin/Cos regression (rho sweep)
                               2. RKHS DGP regression (lengthscale x rho)
                               3. Pricing bandit (causal regret)
                               4. RFF sensitivity (D_RFF sweep)
                               5. Instrument strength stress test
                               6. Sample size sensitivity
                               7. Gasoline demand (empirical)

experiment_sepsis_mdp.py      Sepsis POMDP experiment:
                               - KIV Q-learning with confounded physician
                               - Oracle POMDP-optimal vaso rates
                               - Bridge experiment (OPE bounds vs KIV)

experiment_weak_iv.py         Weak-instrument robustness:
                               - Standard vs weak-IV robust KIV
                               - Smooth kappa_t annealing
                               - Gate frequency diagnostics

baselines_iv.py               Baseline methods:
                               - Representation IV
                               - Control Function IV

dfiv_proper.py                Deep Feature IV (neural baseline)

experiment_data.py            Result persistence layer

load_gasoline_data.py         Gasoline demand dataset loader

statistical_tests.py          Shared statistical testing utilities

make_panel_plots.py           Panel figure assembly for paper
replot_loglog.py              Log-scale plotting utilities
computational_insights.tex    Computational complexity discussion
```

## Experiments

### Main Experiments (`experiment_ms_revised.py`)

Runs 7 experiments comparing Naive, Linear IV, DFIV, Representation IV, Control Function IV, and Kernel-IV (RFF). Outputs to `figs_sincos/`.

Full-scale settings: T=5000, n_runs=20 (regression); T=10000, n_runs=15 (bandit).

### Sepsis MDP (`experiment_sepsis_mdp.py`)

7-dimensional state, 8 discrete actions (antibiotic x vasopressor x ventilation), diabetes as hidden confounder, physician type as instrument. Outputs to `figs_sepsis/`.

Full-scale: n_episodes=1000, n_runs=15, rho in {0, 0.3, 0.6, 0.9}.

### Weak-IV Robustness (`experiment_weak_iv.py`)

Sweeps instrument strength (physician weight) at fixed confounding. Tests smooth kappa_t annealing and policy gating. Outputs to `results_weak_iv/`.

Full-scale: n_episodes=1000, n_runs=15, pw in {0.1, 0.5, 1.5, 3.0}.

## Output Files

Each experiment produces:

- **Figures**: `.pdf` and/or `.png` plots
- **Data**: `.npz` compressed arrays (gitignored)
- **Significance**: `*_significance.txt` (human-readable) and `*_significance.tex` (LaTeX tables)
- **LaTeX tables**: Ready to paste into the manuscript

## Requirements

- Python >= 3.10
- NumPy, SciPy, Matplotlib, Pandas
- PyTorch >= 2.0 (for DFIV and Representation IV baselines)

## Hardware Notes

Full-scale experiments are compute-intensive. Approximate wall-clock times on a 32-core server:

- Main experiments: ~2-4 hours
- Sepsis MDP: ~1-2 hours
- Weak-IV: ~1-2 hours

All experiments use `ProcessPoolExecutor` for parallelism. Memory usage scales with n_runs x n_workers.
