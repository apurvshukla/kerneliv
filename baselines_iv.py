#!/usr/bin/env python3
"""
IV Regression Baselines from Literature
========================================

Implements baselines from:
1. arXiv:2010.07154 - "Learning Deep Features in Instrumental Variable Regression" (DFIV)
   - DeepIV (Hartford et al., 2017)
   - DeepGMM (Bennett et al., 2019)
   - Batch KIV (Singh et al., 2019)
   - Sieve IV (Newey & Powell, 2003)

2. arXiv:2310.01865 - "Conditional Instrumental Variable Regression with Representation Learning"
   - CBRL.CIV style representation learning

Both batch and online variants where applicable.

Authors: Apurv Shukla
For Management Science submission
"""

from __future__ import annotations
import numpy as np
import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple, List
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# 1. SIEVE IV (Polynomial Basis Functions)
# =============================================================================

class SieveIV:
    """
    Sieve IV regression using polynomial basis functions.
    
    From: Newey & Powell (2003), Blundell et al. (2007)
    
    Uses polynomial expansion for nonparametric IV:
        Stage 1: E[phi_x(X) | Z] using polynomial basis of Z
        Stage 2: E[Y | phi_x_hat] 
    
    Basis grows with sample size (sieve property).
    """
    
    def __init__(self, dz: int, dx: int, degree: int = 3, 
                 lam1: float = 0.01, lam2: float = 0.01):
        self.dz = dz
        self.dx = dx
        self.degree = degree
        self.lam1 = lam1
        self.lam2 = lam2
        
        # Compute basis dimension
        self.basis_dim_z = self._poly_basis_dim(dz, degree)
        self.basis_dim_x = self._poly_basis_dim(dx, degree)
        
        # Stage 1: Z_basis -> X_basis (one regression per x basis coord)
        self.Szz = lam1 * np.eye(self.basis_dim_z)
        self.Szx = np.zeros((self.basis_dim_z, self.basis_dim_x))
        
        # Stage 2: X_hat_basis -> Y
        self.Sxx_hat = lam2 * np.eye(self.basis_dim_x)
        self.Sxy_hat = np.zeros(self.basis_dim_x)
        
        self._Pi = None
        self._beta = None
        
    def _poly_basis_dim(self, d: int, degree: int) -> int:
        """Compute dimension of polynomial basis up to given degree."""
        from math import comb
        return comb(d + degree, degree)
    
    def _simple_poly_basis(self, x: np.ndarray, d: int) -> np.ndarray:
        """Simpler polynomial basis: products up to degree."""
        x = np.asarray(x).reshape(d)
        features = [1.0]
        
        # Add powers of each dimension
        for deg in range(1, self.degree + 1):
            for i in range(d):
                features.append(x[i] ** deg)
        
        # Add cross-products for degree 2+
        if self.degree >= 2 and d > 1:
            for i in range(d):
                for j in range(i + 1, d):
                    features.append(x[i] * x[j])
        
        return np.array(features[:self._simple_basis_dim(d)])
    
    def _simple_basis_dim(self, d: int) -> int:
        """Dimension of simple polynomial basis."""
        return 1 + d * self.degree + (d * (d - 1)) // 2 if self.degree >= 2 else 1 + d * self.degree
    
    def phi_z(self, z: np.ndarray) -> np.ndarray:
        """Polynomial features for instrument."""
        return self._simple_poly_basis(z, self.dz)
    
    def phi_x(self, x: np.ndarray) -> np.ndarray:
        """Polynomial features for treatment."""
        return self._simple_poly_basis(x, self.dx)
    
    def update(self, z: np.ndarray, x: np.ndarray, y: float) -> None:
        """Update with new observation."""
        z = np.asarray(z).reshape(self.dz)
        x = np.asarray(x).reshape(self.dx)
        
        phi_z = self.phi_z(z)
        phi_x = self.phi_x(x)
        
        # Recompute basis dimensions based on actual features
        if not hasattr(self, '_actual_dim_z'):
            self._actual_dim_z = len(phi_z)
            self._actual_dim_x = len(phi_x)
            self.Szz = self.lam1 * np.eye(self._actual_dim_z)
            self.Szx = np.zeros((self._actual_dim_z, self._actual_dim_x))
            self.Sxx_hat = self.lam2 * np.eye(self._actual_dim_x)
            self.Sxy_hat = np.zeros(self._actual_dim_x)
        
        # Stage 1: accumulate
        self.Szz += np.outer(phi_z, phi_z)
        self.Szx += np.outer(phi_z, phi_x)
        
        # Invalidate cache
        self._Pi = None
        self._beta = None
        
        # Stage 2: use current Pi to get predicted phi_x
        Pi = self.Pi()
        phi_x_hat = phi_z @ Pi
        
        self.Sxx_hat += np.outer(phi_x_hat, phi_x_hat)
        self.Sxy_hat += phi_x_hat * float(y)
    
    def Pi(self) -> np.ndarray:
        """First stage: E[phi_x | Z] coefficients."""
        if self._Pi is None:
            self._Pi = np.linalg.solve(self.Szz, self.Szx)
        return self._Pi
    
    def beta(self) -> np.ndarray:
        """Second stage coefficients."""
        if self._beta is None:
            self._beta = np.linalg.solve(self.Sxx_hat, self.Sxy_hat)
        return self._beta
    
    def predict_y_from_z(self, z: np.ndarray) -> float:
        """Predict Y from instruments."""
        phi_z = self.phi_z(np.asarray(z).reshape(self.dz))
        phi_x_hat = phi_z @ self.Pi()
        return float(self.beta() @ phi_x_hat)
    
    def predict_y_from_x(self, x: np.ndarray) -> float:
        """Structural prediction at given x."""
        phi_x = self.phi_x(np.asarray(x).reshape(self.dx))
        return float(self.beta() @ phi_x)

    # VECTORIZED BATCH PREDICTION (REAL OPTIMIZATION)
    def predict_y_from_z_batch(self, Z_batch: np.ndarray) -> np.ndarray:
        """Vectorized batch prediction from instruments.

        Args:
            Z_batch: (n_samples, dz) array of instruments
        Returns:
            predictions: (n_samples,) array of predictions
        """
        n_samples = Z_batch.shape[0]
        # Compute basis features for all samples
        phi_z_batch = np.array([self.phi_z(Z_batch[i]) for i in range(n_samples)])

        # Batch computation: (n, Dz) @ (Dz, Dx) @ (Dx,) = (n,)
        Pi = self.Pi()
        beta = self.beta()
        phi_x_hat_batch = phi_z_batch @ Pi  # (n, Dx)
        predictions = phi_x_hat_batch @ beta  # (n,)

        return predictions


class OnlineSieveIV(SieveIV):
    """Online version of Sieve IV with incremental updates."""
    
    def var_proxy_from_z(self, z: np.ndarray) -> float:
        """Variance proxy for UCB."""
        phi_z = self.phi_z(np.asarray(z).reshape(self.dz))
        phi_x_hat = phi_z @ self.Pi()
        v = np.linalg.solve(self.Sxx_hat, phi_x_hat)
        return float(phi_x_hat @ v)
    
    def ucb_from_z(self, z: np.ndarray, beta: float) -> float:
        """UCB from instruments."""
        mu = self.predict_y_from_z(z)
        s2 = self.var_proxy_from_z(z)
        return float(mu + beta * math.sqrt(max(s2, 1e-12)))


# =============================================================================
# 2. BATCH KERNEL IV (Singh et al., 2019)
# =============================================================================

class BatchKIV:
    """
    Batch Kernel IV regression.
    
    From: Singh et al. (2019) "Kernel Instrumental Variable Regression"
    
    Uses kernel ridge regression in both stages:
        Stage 1: E[k_x(X, .) | Z] using kernel k_z
        Stage 2: E[Y | k_x_hat]
    
    This is a batch method - fits on all data at once.
    """
    
    def __init__(self, sigma_z: float = 1.0, sigma_x: float = 1.0,
                 lam1: float = 0.01, lam2: float = 0.01):
        self.sigma_z = sigma_z
        self.sigma_x = sigma_x
        self.lam1 = lam1
        self.lam2 = lam2
        
        self.fitted = False
        self.Z_train = None
        self.X_train = None
        self.Y_train = None
        self.alpha = None
    
    def _gaussian_kernel(self, X1: np.ndarray, X2: np.ndarray, sigma: float) -> np.ndarray:
        """Compute Gaussian kernel matrix."""
        X1 = np.atleast_2d(X1)
        X2 = np.atleast_2d(X2)
        
        sq_dist = (
            np.sum(X1**2, axis=1, keepdims=True) + 
            np.sum(X2**2, axis=1) - 
            2 * X1 @ X2.T
        )
        return np.exp(-sq_dist / (2 * sigma**2))
    
    def fit(self, Z: np.ndarray, X: np.ndarray, Y: np.ndarray) -> 'BatchKIV':
        """
        Fit Kernel IV on batch data.
        """
        Z = np.atleast_2d(Z)
        X = np.atleast_2d(X)
        Y = np.atleast_1d(Y).flatten()
        n = len(Y)
        
        self.Z_train = Z
        self.X_train = X
        self.Y_train = Y
        self.n_train = n
        
        # Compute kernel matrices
        K_z = self._gaussian_kernel(Z, Z, self.sigma_z)
        K_x = self._gaussian_kernel(X, X, self.sigma_x)
        
        # Stage 1: Compute E[K_x | Z] via kernel ridge
        K_z_reg = K_z + self.lam1 * n * np.eye(n)
        K_x_hat = K_z @ np.linalg.solve(K_z_reg, K_x)
        
        # Stage 2: Regress Y on K_x_hat
        K_hat_sq = K_x_hat.T @ K_x_hat + self.lam2 * n * np.eye(n)
        self.alpha = np.linalg.solve(K_hat_sq, K_x_hat.T @ Y)
        
        # Store intermediate for prediction
        self.K_z_reg_inv_K_x = np.linalg.solve(K_z_reg, K_x)
        
        self.fitted = True
        return self
    
    def predict_y_from_z(self, z: np.ndarray) -> float:
        """Predict Y from new instrument z."""
        assert self.fitted, "Must fit before predicting"
        
        z = np.atleast_2d(z)
        k_z = self._gaussian_kernel(z, self.Z_train, self.sigma_z)
        k_x_hat = k_z @ self.K_z_reg_inv_K_x
        
        return float(k_x_hat @ self.alpha)
    
    def predict_y_from_x(self, x: np.ndarray) -> float:
        """Structural prediction at given x."""
        assert self.fitted, "Must fit before predicting"
        
        x = np.atleast_2d(x)
        k_x = self._gaussian_kernel(x, self.X_train, self.sigma_x)
        
        return float(k_x @ self.alpha)


# =============================================================================
# 3. DEEP IV (Hartford et al., 2017) - Simplified MLP Version
# =============================================================================

class DeepIV_MLP:
    """
    Simplified Deep IV using MLPs (without mixture density network).
    
    From: Hartford et al. (2017) "Deep IV: A Flexible Approach for Counterfactual Prediction"
    
    Original uses mixture density network for P(X|Z). This simplified version:
        Stage 1: MLP predicts E[X|Z]
        Stage 2: MLP predicts E[Y|X_hat]
    
    Uses numpy with simple gradient descent (no PyTorch dependency).
    """
    
    def __init__(self, dz: int, dx: int, hidden_dim: int = 32,
                 lr: float = 0.01, n_epochs: int = 100):
        self.dz = dz
        self.dx = dx
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.n_epochs = n_epochs
        
        self.W1_s1 = None
        self.b1_s1 = None
        self.W2_s1 = None
        self.b2_s1 = None
        
        self.W1_s2 = None
        self.b1_s2 = None
        self.W2_s2 = None
        self.b2_s2 = None
        
        self.fitted = False
    
    def _init_weights(self, rng: np.random.Generator):
        """Xavier initialization."""
        self.W1_s1 = rng.normal(0, np.sqrt(2.0 / (self.dz + self.hidden_dim)), 
                                (self.dz, self.hidden_dim))
        self.b1_s1 = np.zeros(self.hidden_dim)
        self.W2_s1 = rng.normal(0, np.sqrt(2.0 / (self.hidden_dim + self.dx)), 
                                (self.hidden_dim, self.dx))
        self.b2_s1 = np.zeros(self.dx)
        
        self.W1_s2 = rng.normal(0, np.sqrt(2.0 / (self.dx + self.hidden_dim)), 
                                (self.dx, self.hidden_dim))
        self.b1_s2 = np.zeros(self.hidden_dim)
        self.W2_s2 = rng.normal(0, np.sqrt(2.0 / (self.hidden_dim + 1)), 
                                (self.hidden_dim, 1))
        self.b2_s2 = np.zeros(1)
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)
    
    def _relu_grad(self, x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)
    
    def _forward_s1(self, Z: np.ndarray) -> np.ndarray:
        """Forward pass Stage 1: Z -> X_hat."""
        self.h1_s1 = Z @ self.W1_s1 + self.b1_s1
        self.a1_s1 = self._relu(self.h1_s1)
        return self.a1_s1 @ self.W2_s1 + self.b2_s1
    
    def _forward_s2(self, X: np.ndarray) -> np.ndarray:
        """Forward pass Stage 2: X -> Y_hat."""
        self.h1_s2 = X @ self.W1_s2 + self.b1_s2
        self.a1_s2 = self._relu(self.h1_s2)
        return (self.a1_s2 @ self.W2_s2 + self.b2_s2).flatten()
    
    def fit(self, Z: np.ndarray, X: np.ndarray, Y: np.ndarray, 
            seed: int = 42) -> 'DeepIV_MLP':
        """Fit Deep IV on batch data."""
        Z = np.atleast_2d(Z)
        X = np.atleast_2d(X)
        Y = np.atleast_1d(Y).flatten()
        n = len(Y)
        
        rng = np.random.default_rng(seed)
        self._init_weights(rng)
        
        # Stage 1: Train Z -> X
        for epoch in range(self.n_epochs):
            X_hat = self._forward_s1(Z)
            loss_s1 = np.mean((X_hat - X)**2)
            
            dL_dXhat = 2 * (X_hat - X) / n
            
            dL_dW2 = self.a1_s1.T @ dL_dXhat
            dL_db2 = np.sum(dL_dXhat, axis=0)
            
            dL_da1 = dL_dXhat @ self.W2_s1.T
            dL_dh1 = dL_da1 * self._relu_grad(self.h1_s1)
            
            dL_dW1 = Z.T @ dL_dh1
            dL_db1 = np.sum(dL_dh1, axis=0)
            
            self.W2_s1 -= self.lr * dL_dW2
            self.b2_s1 -= self.lr * dL_db2
            self.W1_s1 -= self.lr * dL_dW1
            self.b1_s1 -= self.lr * dL_db1
        
        X_hat = self._forward_s1(Z)
        
        # Stage 2: Train X_hat -> Y
        for epoch in range(self.n_epochs):
            Y_hat = self._forward_s2(X_hat)
            loss_s2 = np.mean((Y_hat - Y)**2)
            
            dL_dYhat = (2 * (Y_hat - Y) / n).reshape(-1, 1)
            
            dL_dW2 = self.a1_s2.T @ dL_dYhat
            dL_db2 = np.sum(dL_dYhat, axis=0)
            
            dL_da1 = dL_dYhat @ self.W2_s2.T
            dL_dh1 = dL_da1 * self._relu_grad(self.h1_s2)
            
            dL_dW1 = X_hat.T @ dL_dh1
            dL_db1 = np.sum(dL_dh1, axis=0)
            
            self.W2_s2 -= self.lr * dL_dW2
            self.b2_s2 -= self.lr * dL_db2
            self.W1_s2 -= self.lr * dL_dW1
            self.b1_s2 -= self.lr * dL_db1
        
        self.fitted = True
        return self
    
    def predict_y_from_z(self, z: np.ndarray) -> float:
        """Predict Y from instrument z."""
        assert self.fitted
        z = np.atleast_2d(z)
        x_hat = self._forward_s1(z)
        return float(self._forward_s2(x_hat)[0])
    
    def predict_y_from_x(self, x: np.ndarray) -> float:
        """Structural prediction at x."""
        assert self.fitted
        x = np.atleast_2d(x)
        return float(self._forward_s2(x)[0])


# =============================================================================
# 4. DEEP GMM (Bennett et al., 2019) - Simplified Version
# =============================================================================

class DeepGMM_Simple:
    """
    Simplified Deep GMM for IV regression.
    
    From: Bennett et al. (2019) "Deep Generalized Method of Moments"
    
    Uses moment condition E[ψ(Z) * (Y - f(X))] = 0
    where ψ is learned via adversarial training.
    
    This simplified version uses fixed basis functions for ψ.
    """
    
    def __init__(self, dz: int, dx: int, hidden_dim: int = 32,
                 lr: float = 0.01, n_epochs: int = 100):
        self.dz = dz
        self.dx = dx
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.n_epochs = n_epochs
        
        self.W1_f = None
        self.b1_f = None
        self.W2_f = None
        self.b2_f = None
        
        self.moment_degree = 2
        self.fitted = False
    
    def _init_weights(self, rng: np.random.Generator):
        """Initialize network weights."""
        self.W1_f = rng.normal(0, np.sqrt(2.0 / (self.dx + self.hidden_dim)), 
                               (self.dx, self.hidden_dim))
        self.b1_f = np.zeros(self.hidden_dim)
        self.W2_f = rng.normal(0, np.sqrt(2.0 / (self.hidden_dim + 1)), 
                               (self.hidden_dim, 1))
        self.b2_f = np.zeros(1)
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)
    
    def _relu_grad(self, x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)
    
    def _moment_basis(self, Z: np.ndarray) -> np.ndarray:
        """Compute moment function basis from Z."""
        Z = np.atleast_2d(Z)
        n = Z.shape[0]
        
        features = [np.ones(n)]
        for i in range(Z.shape[1]):
            features.append(Z[:, i])
            features.append(Z[:, i]**2)
        
        return np.column_stack(features)
    
    def _forward_f(self, X: np.ndarray) -> np.ndarray:
        """Forward pass for structural function f."""
        self.h1_f = X @ self.W1_f + self.b1_f
        self.a1_f = self._relu(self.h1_f)
        return (self.a1_f @ self.W2_f + self.b2_f).flatten()
    
    def fit(self, Z: np.ndarray, X: np.ndarray, Y: np.ndarray,
            seed: int = 42) -> 'DeepGMM_Simple':
        """Fit DeepGMM using moment conditions."""
        Z = np.atleast_2d(Z)
        X = np.atleast_2d(X)
        Y = np.atleast_1d(Y).flatten()
        n = len(Y)
        
        rng = np.random.default_rng(seed)
        self._init_weights(rng)
        
        Psi = self._moment_basis(Z)
        
        for epoch in range(self.n_epochs):
            Y_hat = self._forward_f(X)
            residuals = Y - Y_hat
            
            moment = Psi.T @ residuals / n
            loss = np.sum(moment**2)
            
            dL_dYhat = -2 * (Psi @ moment) / n
            dL_dYhat = dL_dYhat.reshape(-1, 1)
            
            dL_dW2 = self.a1_f.T @ dL_dYhat
            dL_db2 = np.sum(dL_dYhat, axis=0)
            
            dL_da1 = dL_dYhat @ self.W2_f.T
            dL_dh1 = dL_da1 * self._relu_grad(self.h1_f)
            
            dL_dW1 = X.T @ dL_dh1
            dL_db1 = np.sum(dL_dh1, axis=0)
            
            self.W2_f -= self.lr * dL_dW2
            self.b2_f -= self.lr * dL_db2
            self.W1_f -= self.lr * dL_dW1
            self.b1_f -= self.lr * dL_db1
        
        self.fitted = True
        return self
    
    def predict_y_from_x(self, x: np.ndarray) -> float:
        """Structural prediction."""
        assert self.fitted
        x = np.atleast_2d(x)
        return float(self._forward_f(x)[0])
    
    def predict_y_from_z(self, z: np.ndarray) -> float:
        """Predict using average x (placeholder)."""
        return self.predict_y_from_x(np.zeros((1, self.dx)))


# =============================================================================
# 5. ONLINE DEEP FEATURE IV (DFIV) - REMOVED
# =============================================================================
# NOTE: The old "OnlineDFIV" class used Random Fourier Features (RFF), which is
# identical to Kernel-IV and NOT the real DFIV algorithm from the paper.
#
# The proper DFIV implementation with neural networks is now in dfiv_proper.py
# Real DFIV uses:
#   - Learned features via neural networks (not fixed RFF)
#   - Alternating optimization between stages
#   - Gradient descent for feature learning
#
# See dfiv_proper.py for the correct implementation.


# =============================================================================
# 6. REPRESENTATION LEARNING IV (Inspired by CBRL.CIV)
# =============================================================================

class RepresentationIV:
    """
    IV regression with LEARNED representations — Truly Online / Single-Pass.

    Inspired by: Cheng et al. (2023) "Conditional Instrumental Variable Regression
    with Representation Learning" (arXiv:2310.01865)

    Adapted for FAIR comparison with Kernel-IV:
    - NO replay buffer: each observation is seen exactly once
    - Single-sample SGD: 1 gradient step per observation
    - Incremental ridge: rank-1 updates to sufficient statistics (like Kernel-IV)

    Key change from the batch version:
    - OLD: replay buffer + mini-batch SGD + refit ridge on entire buffer
    - NEW: single-sample SGD + rank-1 sufficient statistic updates
    """

    def __init__(self, dz: int, dx: int, repr_dim: int = 32,
                 lam1: float = 1.0, lam2: float = 1.0,
                 lr: float = 3e-4,
                 rng: Optional[np.random.Generator] = None):
        import torch
        import torch.nn as nn
        import torch.optim as optim

        self.dz = dz
        self.dx = dx
        self.repr_dim = repr_dim
        self.lam1 = lam1
        self.lam2 = lam2

        # Neural networks for learning representations
        self.repr_z_net = nn.Sequential(
            nn.Linear(dz, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, repr_dim), nn.Tanh()
        )
        self.repr_x_net = nn.Sequential(
            nn.Linear(dx, 32), nn.ReLU(),
            nn.Linear(32, repr_dim), nn.Tanh()
        )

        # Joint optimizer for both representation networks
        self.optimizer = optim.Adam(
            list(self.repr_z_net.parameters()) + list(self.repr_x_net.parameters()),
            lr=lr
        )

        # Incremental sufficient statistics for stage 1 ridge:
        #   V = (Φ_z^T Φ_z + λ₁I)^{-1} Φ_z^T Φ_x
        self.S1_zz = lam1 * torch.eye(repr_dim)
        self.S1_zx = torch.zeros(repr_dim, repr_dim)

        # Incremental sufficient statistics for stage 2 ridge:
        #   u = (Φ_xhat^T Φ_xhat + λ₂I)^{-1} Φ_xhat^T Y
        self.S2_xx = lam2 * torch.eye(repr_dim)
        self.S2_xy = torch.zeros(repr_dim, 1)

        # Also keep numpy version of S2_xx for var_proxy
        self.S2_xx_np = lam2 * np.eye(repr_dim)

        # Ridge regression weights
        self.stage1_weight = None  # V: maps repr_z -> repr_x
        self.stage2_weight = None  # u: maps repr_x -> y

        self.n_updates = 0

    def _single_sample_sgd(self, z_t, x_t, y_t):
        """
        Single-sample gradient step on current observation.
        1 gradient step on the combined IV loss for this (z, x, y).
        """
        import torch

        self.repr_z_net.train()
        self.repr_x_net.train()
        self.optimizer.zero_grad()

        # Forward: compute learned representations
        phi_z = self.repr_z_net(z_t)   # (1, repr_dim)
        phi_x = self.repr_x_net(x_t)   # (1, repr_dim)

        if self.stage1_weight is not None and self.stage2_weight is not None:
            # Use current V to compute stage 1 prediction loss
            phi_x_hat = phi_z @ self.stage1_weight
            loss_s1 = torch.mean((phi_x - phi_x_hat) ** 2)

            # Stage 2: prediction loss through treatment features
            pred_y = phi_x @ self.stage2_weight
            loss_s2 = torch.mean((y_t - pred_y) ** 2)

            loss = loss_s1 + loss_s2
        else:
            # Before any weights exist, minimize feature distance
            loss = torch.mean((phi_x - phi_z) ** 2) + (y_t - phi_x.mean()) ** 2

        loss.backward()
        self.optimizer.step()

    def _rank1_update(self, z_t, x_t, y_t):
        """
        Rank-1 update to sufficient statistics using current NN features.
        Then solve for ridge weights.
        Same pattern as Kernel-IV's Woodbury updates.
        """
        import torch

        with torch.no_grad():
            self.repr_z_net.eval()
            self.repr_x_net.eval()

            phi_z = self.repr_z_net(z_t).squeeze(0)  # (repr_dim,)
            phi_x = self.repr_x_net(x_t).squeeze(0)  # (repr_dim,)

            # Stage 1: rank-1 update
            self.S1_zz += torch.outer(phi_z, phi_z)
            self.S1_zx += torch.outer(phi_z, phi_x)

            # Solve stage 1: V = S1_zz^{-1} S1_zx
            self.stage1_weight = torch.linalg.solve(self.S1_zz, self.S1_zx)

            # Predicted treatment feature for this observation
            phi_x_hat = phi_z @ self.stage1_weight  # (repr_dim,)

            # Stage 2: rank-1 update
            self.S2_xx += torch.outer(phi_x_hat, phi_x_hat)
            self.S2_xy += phi_x_hat.unsqueeze(1) * y_t

            # Solve stage 2: u = S2_xx^{-1} S2_xy
            self.stage2_weight = torch.linalg.solve(self.S2_xx, self.S2_xy)

            # Update numpy version for var_proxy
            self.S2_xx_np = self.S2_xx.numpy().copy()

    def update(self, z: np.ndarray, x: np.ndarray, y: float) -> None:
        """
        Online update — truly single-pass.

        1. Single-sample SGD (1 gradient step on this observation)
        2. Rank-1 update to sufficient statistics
        3. Solve for ridge weights

        NO buffer. NO replay. NO batch retraining.
        """
        import torch

        z = np.asarray(z).reshape(self.dz)
        x = np.asarray(x).reshape(self.dx)

        z_t = torch.tensor(z, dtype=torch.float32).reshape(1, self.dz)
        x_t = torch.tensor(x, dtype=torch.float32).reshape(1, self.dx)
        y_t = torch.tensor([[y]], dtype=torch.float32)

        # Step 1: Single-sample SGD to update NN representations
        self._single_sample_sgd(z_t, x_t, y_t)

        # Step 2: Rank-1 update to sufficient statistics + solve ridge
        self._rank1_update(z_t, x_t, y_t)

        self.n_updates += 1

    def predict_y_from_z(self, z: np.ndarray) -> float:
        """Predict Y from instruments using learned representations."""
        import torch

        if self.stage1_weight is None or self.stage2_weight is None:
            return 0.0

        z_t = torch.tensor(z, dtype=torch.float32).reshape(-1, self.dz)
        with torch.no_grad():
            self.repr_z_net.eval()
            phi_z = self.repr_z_net(z_t)
            phi_x_hat = phi_z @ self.stage1_weight
            pred = phi_x_hat @ self.stage2_weight
        return float(pred.item())

    def predict_y_from_x(self, x: np.ndarray) -> float:
        """Structural prediction using learned treatment representation."""
        import torch

        if self.stage2_weight is None:
            return 0.0

        x_t = torch.tensor(x, dtype=torch.float32).reshape(-1, self.dx)
        with torch.no_grad():
            self.repr_x_net.eval()
            phi_x = self.repr_x_net(x_t)
            pred = phi_x @ self.stage2_weight
        return float(pred.item())

    # VECTORIZED BATCH PREDICTION
    def predict_y_from_z_batch(self, Z_batch: np.ndarray) -> np.ndarray:
        """Vectorized batch prediction from instruments."""
        import torch

        if self.stage1_weight is None or self.stage2_weight is None:
            return np.zeros(Z_batch.shape[0])

        z_t = torch.tensor(Z_batch, dtype=torch.float32)
        with torch.no_grad():
            self.repr_z_net.eval()
            phi_z = self.repr_z_net(z_t)
            phi_x_hat = phi_z @ self.stage1_weight
            preds = phi_x_hat @ self.stage2_weight
        return preds.squeeze().numpy()

    def ucb_from_z(self, z: np.ndarray, beta_param: float) -> float:
        """UCB from instruments using learned representations."""
        import torch

        if self.stage1_weight is None or self.stage2_weight is None:
            return 0.0

        z_t = torch.tensor(z, dtype=torch.float32).reshape(-1, self.dz)
        with torch.no_grad():
            self.repr_z_net.eval()
            phi_z = self.repr_z_net(z_t)
            phi_x_hat = phi_z @ self.stage1_weight
            mu = float((phi_x_hat @ self.stage2_weight).item())

            phi_x_hat_np = phi_x_hat.numpy().flatten()
            v = np.linalg.solve(self.S2_xx_np, phi_x_hat_np)
            s2 = float(phi_x_hat_np @ v)

        return float(mu + beta_param * math.sqrt(max(s2, 1e-12)))


# =============================================================================
# 7. CONTROL FUNCTION APPROACH
# =============================================================================

class ControlFunctionIV:
    """
    Control Function approach to IV regression.
    
    A two-step method:
        Step 1: Regress X on Z to get residuals v = X - E[X|Z]
        Step 2: Regress Y on X and v jointly
    
    The coefficient on X in step 2 is the causal effect.
    """
    
    def __init__(self, dz: int, dx: int, lam1: float = 1.0, lam2: float = 1.0):
        self.dz = dz
        self.dx = dx
        self.lam1 = lam1
        self.lam2 = lam2
        
        self.Szz = lam1 * np.eye(dz)
        self.Szx = np.zeros((dz, dx))
        
        self.dim2 = 2 * dx
        self.Sxx = lam2 * np.eye(self.dim2)
        self.Sxy = np.zeros(self.dim2)
        
        self._Gamma = None
        self._beta = None
    
    def update(self, z: np.ndarray, x: np.ndarray, y: float) -> None:
        """Update with new observation."""
        z = np.asarray(z).reshape(self.dz)
        x = np.asarray(x).reshape(self.dx)
        
        self.Szz += np.outer(z, z)
        self.Szx += np.outer(z, x)
        
        self._Gamma = None
        self._beta = None
        
        Gamma = self.Gamma()
        x_hat = z @ Gamma
        v = x - x_hat
        
        xv = np.concatenate([x, v])
        self.Sxx += np.outer(xv, xv)
        self.Sxy += xv * float(y)
    
    def Gamma(self) -> np.ndarray:
        """First stage coefficients."""
        if self._Gamma is None:
            self._Gamma = np.linalg.solve(self.Szz, self.Szx)
        return self._Gamma
    
    def beta(self) -> np.ndarray:
        """Second stage coefficients [beta_x, beta_v]."""
        if self._beta is None:
            self._beta = np.linalg.solve(self.Sxx, self.Sxy)
        return self._beta
    
    def causal_effect(self) -> np.ndarray:
        """Extract causal effect (coefficient on X in stage 2)."""
        return self.beta()[:self.dx]
    
    def predict_y_from_x(self, x: np.ndarray, v: Optional[np.ndarray] = None) -> float:
        """Structural prediction at x (with v=0 for causal effect)."""
        x = np.asarray(x).reshape(self.dx)
        if v is None:
            v = np.zeros(self.dx)
        xv = np.concatenate([x, v])
        return float(self.beta() @ xv)
    
    def predict_y_structural(self, x: np.ndarray) -> float:
        """Pure structural prediction (causal effect only)."""
        x = np.asarray(x).reshape(self.dx)
        return float(self.causal_effect() @ x)

    # VECTORIZED BATCH PREDICTION (REAL OPTIMIZATION)
    def predict_y_from_x_batch(self, X_batch: np.ndarray) -> np.ndarray:
        """Vectorized batch structural prediction.

        Args:
            X_batch: (n_samples, dx) array of X values
        Returns:
            predictions: (n_samples,) array of predictions
        """
        # Structural prediction with v=0 (causal effect)
        # (n, dx) @ (dx,) = (n,)
        return X_batch @ self.causal_effect()


# =============================================================================
# Factory function to create baselines
# =============================================================================

def create_baseline(name: str, dz: int, dx: int, **kwargs) -> object:
    """
    Factory function to create baseline models.
    
    Args:
        name: One of 'sieve', 'batch_kiv', 'deepiv', 'deepgmm', 
              'dfiv', 'repr_iv', 'control_func'
        dz: Instrument dimension
        dx: Treatment dimension
        **kwargs: Additional arguments for specific models
    
    Returns:
        Baseline model instance
    """
    baselines = {
        'sieve': lambda: OnlineSieveIV(dz, dx, **kwargs),
        'batch_kiv': lambda: BatchKIV(**kwargs),
        'deepiv': lambda: DeepIV_MLP(dz, dx, **kwargs),
        'deepgmm': lambda: DeepGMM_Simple(dz, dx, **kwargs),
        # 'dfiv': OnlineDFIV removed - use ProperDFIV from dfiv_proper.py instead
        'repr_iv': lambda: RepresentationIV(dz, dx, **kwargs),
        'control_func': lambda: ControlFunctionIV(dz, dx, **kwargs),
    }
    
    if name not in baselines:
        raise ValueError(f"Unknown baseline: {name}. Choose from {list(baselines.keys())}")
    
    return baselines[name]()


# =============================================================================
# Demo
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("IV Regression Baselines Demo")
    print("=" * 60)
    
    np.random.seed(42)
    T = 500
    dz, dx = 2, 1
    rho = 0.6
    
    Z = np.random.randn(T, dz)
    X_clean = 0.5 * Z[:, 0] + 0.3 * Z[:, 1]
    
    u = np.random.randn(T)
    eps = 0.3 * u
    eta = 0.3 * (rho * u + np.sqrt(1 - rho**2) * np.random.randn(T))
    
    X_obs = (X_clean + eps).reshape(-1, 1)
    
    def f_true(x):
        return 0.8 * x - 0.2 * x**2
    
    Y = f_true(X_obs).flatten() + eta
    
    print(f"\nData: T={T}, dz={dz}, dx={dx}, rho={rho}")
    print(f"True structural: f(x) = 0.8x - 0.2x^2")
    
    baselines = {
        'Sieve IV': OnlineSieveIV(dz, dx, degree=2),
        # 'Online DFIV': OnlineDFIV removed - use ProperDFIV from dfiv_proper.py instead
        'Repr IV': RepresentationIV(dz, dx, repr_dim=32),
        'Control Func': ControlFunctionIV(dz, dx),
    }
    
    for name, model in baselines.items():
        for t in range(T):
            model.update(Z[t], X_obs[t], Y[t])
    
    batch_kiv = BatchKIV(sigma_z=1.0, sigma_x=1.0, lam1=0.01, lam2=0.01)
    batch_kiv.fit(Z, X_obs, Y)
    baselines['Batch KIV'] = batch_kiv
    
    deepiv = DeepIV_MLP(dz, dx, hidden_dim=32, lr=0.01, n_epochs=200)
    deepiv.fit(Z, X_obs, Y)
    baselines['DeepIV'] = deepiv
    
    deepgmm = DeepGMM_Simple(dz, dx, hidden_dim=32, lr=0.01, n_epochs=200)
    deepgmm.fit(Z, X_obs, Y)
    baselines['DeepGMM'] = deepgmm
    
    print("\n" + "-" * 60)
    print(f"{'Method':<20} {'MSE (structural)':<20} {'Pred at x=0.5':<15}")
    print("-" * 60)
    
    x_test = np.array([[0.5]])
    y_true_test = f_true(0.5)
    
    for name, model in baselines.items():
        try:
            y_pred = model.predict_y_from_x(x_test)
            mse = (y_pred - y_true_test)**2
            print(f"{name:<20} {mse:<20.4f} {y_pred:<15.4f}")
        except Exception as e:
            print(f"{name:<20} Error: {e}")
    
    print("-" * 60)
    print(f"{'True value':<20} {0.0:<20} {y_true_test:<15.4f}")
    print("=" * 60)
