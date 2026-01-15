# IV Regression Baselines for MS Submission

Implementation of baseline methods from:
- **arXiv:2010.07154** - "Learning Deep Features in Instrumental Variable Regression" (DFIV)
- **arXiv:2310.01865** - "Conditional Instrumental Variable Regression with Representation Learning" (CBRL.CIV)

## Methods Implemented

### From arXiv:2010.07154 (DFIV Paper)

| Method | Class | Type | Description |
|--------|-------|------|-------------|
| **Sieve IV** | `OnlineSieveIV` | Online | Polynomial basis expansion (Newey & Powell, 2003) |
| **Batch KIV** | `BatchKIV` | Batch | Kernel IV with Gaussian kernels (Singh et al., 2019) |
| **DeepIV** | `DeepIV_MLP` | Batch | MLP-based 2SLS (Hartford et al., 2017) |
| **DeepGMM** | `DeepGMM_Simple` | Batch | GMM moment conditions (Bennett et al., 2019) |
| **DFIV** | `OnlineDFIV` | Online | RFF-based feature learning (Xu et al., 2020) |

### From arXiv:2310.01865 (CBRL.CIV Paper)

| Method | Class | Type | Description |
|--------|-------|------|-------------|
| **Repr IV** | `RepresentationIV` | Online | Balanced representation learning for confounding adjustment |

### Additional Baselines

| Method | Class | Type | Description |
|--------|-------|------|-------------|
| **Control Function** | `ControlFunctionIV` | Online | Two-step residual inclusion method |

## Files

- `baselines_iv.py` - All baseline implementations
- `run_baselines.py` - Integration with your experiments
- `statistical_tests.py` - Significance testing utilities

## Usage

```python
from baselines_iv import OnlineSieveIV, OnlineDFIV, BatchKIV, RepresentationIV

# Online methods - incremental updates
sieve = OnlineSieveIV(dz=3, dx=2, degree=2)
dfiv = OnlineDFIV(dz=3, dx=2, feature_dim=200)
repr_iv = RepresentationIV(dz=3, dx=2, repr_dim=64)

for t in range(T):
    sieve.update(Z[t], X[t], Y[t])
    dfiv.update(Z[t], X[t], Y[t])
    repr_iv.update(Z[t], X[t], Y[t])

# Predictions
pred_sieve = sieve.predict_y_from_z(z_test)
pred_dfiv = dfiv.predict_y_from_z(z_test)

# UCB for bandits
ucb = dfiv.ucb_from_x(x_test, beta=1.0)

# Batch methods - fit on all data
kiv = BatchKIV(sigma_z=1.0, sigma_x=1.0, lam1=0.01, lam2=0.01)
kiv.fit(Z, X, Y)
pred = kiv.predict_y_from_z(z_test)
```

## Running Full Experiments

```bash
python run_baselines.py
```

This compares all methods on:
1. **Regression**: Causal test MSE with nonlinear structural functions
2. **Bandit**: Cumulative causal regret in pricing setting

## Key Features

- All online methods support UCB for bandit algorithms
- Compatible with your existing `OnlineKIV_RFF` and `OnlineLinearIV`
- Statistical significance testing included
- Publication-ready plots and LaTeX tables

## Tuning Parameters

| Method | Key Parameters |
|--------|----------------|
| Sieve IV | `degree` (polynomial order, typically 2-3) |
| Batch KIV | `sigma_z`, `sigma_x` (kernel bandwidths), `lam1`, `lam2` (regularization) |
| DeepIV | `hidden_dim`, `lr`, `n_epochs` |
| DFIV | `feature_dim`, `sigma_z`, `sigma_x` |
| Repr IV | `repr_dim` (representation dimension) |
