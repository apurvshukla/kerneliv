#!/usr/bin/env python3
"""
Kernel-IV Experiments for Management Science Submission
========================================================

Corrected implementation with:
1. Fixed 2SLS (proper projection through first stage)
2. Gasoline empirical application
3. Endogeneity sweep for bandit experiments
4. RFF sensitivity analysis
5. Stress tests (instrument strength, sample size)

Authors: Apurv Shukla, Debabrota Basu
"""

from __future__ import annotations
import os
import sys
import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, List, Callable
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import scipy.stats
from concurrent.futures import ProcessPoolExecutor, as_completed

# Import additional IV baselines
from baselines_iv import RepresentationIV, ControlFunctionIV
from dfiv_proper import ProperDFIV
from experiment_data import save_experiment

# PyTorch resource management (to prevent semaphore leaks)
import gc
import torch

def _init_torch_if_needed():
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
_init_torch_if_needed()

def cleanup_pytorch_resources():
    """Clean up PyTorch resources to prevent semaphore leaks."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def _worker_init():
    """Initialize worker process."""
    _init_torch_if_needed()
    warnings.filterwarnings('ignore')


# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------
# Progress bar utilities
# -----------------------------------------------------------------------------

def make_progress():
    force = os.environ.get("TQDM_FORCE", "1") == "1"
    try:
        from tqdm.auto import tqdm as _tqdm
    except ImportError:
        try:
            from tqdm import tqdm as _tqdm
        except ImportError:
            _tqdm = None

    if _tqdm is None:
        def pbar(it, **kw):
            return it
        def heartbeat(msg: str):
            print(msg, flush=True)
        return pbar, heartbeat

    def pbar(it, **kw):
        kw.setdefault("dynamic_ncols", True)
        kw.setdefault("mininterval", 0.2)
        kw.setdefault("smoothing", 0.1)
        kw.setdefault("leave", True)
        if force:
            kw["disable"] = False
            kw.setdefault("file", sys.stderr)
        else:
            kw.setdefault("disable", not sys.stderr.isatty())
        return _tqdm(it, **kw)

    def heartbeat(msg: str):
        try:
            _tqdm.write(msg)
        except Exception:
            print(msg, flush=True)

    return pbar, heartbeat


pbar, heartbeat = make_progress()


def set_seed(seed: int = 0) -> None:
    np.random.seed(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# -----------------------------------------------------------------------------
# Random Fourier Features for Kernel Approximation
# -----------------------------------------------------------------------------

@dataclass
class RFF:
    """Random Fourier Features for Gaussian kernel approximation."""
    input_dim: int
    n_features: int
    sigma: float
    rng: np.random.Generator

    def __post_init__(self) -> None:
        # W ~ N(0, 1/sigma^2) for Gaussian kernel with bandwidth sigma
        self.W = self.rng.normal(0.0, 1.0 / self.sigma, (self.n_features, self.input_dim))
        self.b = self.rng.uniform(0.0, 2.0 * np.pi, (self.n_features,))

    def phi(self, x: np.ndarray) -> np.ndarray:
        """Compute RFF features for input x."""
        x = np.asarray(x).reshape(-1)
        return np.sqrt(2.0 / self.n_features) * np.cos(self.W @ x + self.b)

    def phi_batch(self, X_batch: np.ndarray) -> np.ndarray:
        """VECTORIZED: Compute RFF features for batch of inputs (3-5x faster than loop).

        Args:
            X_batch: (n_samples, input_dim) array of inputs
        Returns:
            features: (n_samples, n_features) array of RFF features
        """
        # Single matrix multiply: (n, d) @ (D, d)^T + (D,) = (n, D)
        # Then apply cosine element-wise
        return np.sqrt(2.0 / self.n_features) * np.cos(X_batch @ self.W.T + self.b)


class MultiScaleRFF:
    """Multi-scale Random Fourier Features — approximates a mixture kernel.

    Splits D total features across K bandwidths: σ₁, ..., σ_K.
    Each scale gets D/K features drawn from N(0, 1/σ_k²).
    The concatenated vector approximates the mixture kernel:
        k(x,x') = (1/K) Σ_k  k_{σ_k}(x,x')

    Theory: still a valid PSD kernel, so the paper's confidence sets
    and regret bounds apply with d_eff of the mixture kernel.

    The ridge regression automatically upweights scales that are
    informative for the target function — this is how the features
    "adapt" to the data without any SGD or re-initialization.
    """

    def __init__(self, input_dim: int, n_features: int,
                 sigmas: list, rng: np.random.Generator):
        """
        Args:
            input_dim: dimension of input
            n_features: TOTAL number of features (split across scales)
            sigmas: list of K bandwidths, e.g. [0.5, 1.0, 2.0]
            rng: random number generator
        """
        self.input_dim = input_dim
        self.n_features = n_features
        self.sigmas = list(sigmas)
        self.K = len(sigmas)
        self.D_per_scale = n_features // self.K  # features per scale
        # Ensure total features = n_features (give remainder to last scale)
        self._D_last = n_features - self.D_per_scale * (self.K - 1)

        # Draw RFF parameters for each scale
        W_blocks = []
        b_blocks = []
        for k, sigma in enumerate(sigmas):
            D_k = self._D_last if k == self.K - 1 else self.D_per_scale
            W_blocks.append(rng.normal(0.0, 1.0 / sigma, (D_k, input_dim)))
            b_blocks.append(rng.uniform(0.0, 2.0 * np.pi, (D_k,)))

        self.W = np.vstack(W_blocks)   # (n_features, input_dim)
        self.b = np.concatenate(b_blocks)  # (n_features,)

    def phi(self, x: np.ndarray) -> np.ndarray:
        """Compute multi-scale RFF features for input x."""
        x = np.asarray(x).reshape(-1)
        return np.sqrt(2.0 / self.n_features) * np.cos(self.W @ x + self.b)

    def phi_batch(self, X_batch: np.ndarray) -> np.ndarray:
        """Vectorized batch computation."""
        return np.sqrt(2.0 / self.n_features) * np.cos(X_batch @ self.W.T + self.b)


# -----------------------------------------------------------------------------
# Online Ridge Regression
# -----------------------------------------------------------------------------

class OnlineRidge:
    """Online ridge regression with incremental updates."""
    
    def __init__(self, d: int, lam: float = 1.0):
        self.d = d
        self.lam = lam
        self.A = lam * np.eye(d)  # Regularized design matrix
        self.b = np.zeros(d)      # X'Y accumulator
        self._w = None            # Cached weights
        self._n_updates = 0

    def update(self, phi: np.ndarray, y: float) -> None:
        """Update with new observation (phi, y)."""
        phi = np.asarray(phi).reshape(self.d)
        self.A += np.outer(phi, phi)
        self.b += phi * float(y)
        self._w = None  # Invalidate cache
        self._n_updates += 1

    def w(self) -> np.ndarray:
        """Get current weight vector."""
        if self._w is None:
            self._w = np.linalg.solve(self.A, self.b)
        return self._w

    def predict(self, phi: np.ndarray) -> float:
        """Predict y for features phi."""
        return float(self.w().dot(np.asarray(phi).reshape(self.d)))

    def var_proxy(self, phi: np.ndarray) -> float:
        """Compute variance proxy phi' A^{-1} phi for UCB."""
        phi = np.asarray(phi).reshape(self.d)
        v = np.linalg.solve(self.A, phi)
        return float(phi.dot(v))


# -----------------------------------------------------------------------------
# Online Linear IV (Corrected 2SLS Implementation)
# -----------------------------------------------------------------------------

class OnlineLinearIV:
    """
    Online Two-Stage Least Squares (2SLS) with CORRECT implementation.
    
    First stage:  X = Z'Π + ε
    Second stage: Y = X̂'β + η  where X̂ = ZΠ̂
    
    Proper 2SLS uses:
        Π̂ = (Z'Z)^{-1} Z'X
        β̂ = (Π̂'Z'ZΠ̂)^{-1} Π̂'Z'Y = (X̂'X̂)^{-1} X̂'Y
    
    NOT (X'X)^{-1}X'Y which would be OLS on observed X!
    """
    
    def __init__(self, dz: int, dx: int, lam1: float = 1.0, lam2: float = 1.0):
        self.dz = dz
        self.dx = dx
        self.lam1 = lam1
        self.lam2 = lam2
        
        # First stage accumulators: Z'Z and Z'X
        self.Szz = lam1 * np.eye(dz)
        self.Szx = np.zeros((dz, dx))
        
        # Second stage accumulator: Z'Y (NOT X'Y!)
        self.Szy = np.zeros(dz)
        
        # Cache
        self._Pi = None
        self._beta = None

    def update(self, z: np.ndarray, x: np.ndarray, y: float) -> None:
        """Update with new observation (z, x, y)."""
        z = np.asarray(z).reshape(self.dz)
        x = np.asarray(x).reshape(self.dx)
        
        # First stage: accumulate Z'Z and Z'X
        self.Szz += np.outer(z, z)
        self.Szx += np.outer(z, x)
        
        # Second stage: accumulate Z'Y (project through instruments!)
        self.Szy += z * float(y)
        
        # Invalidate caches
        self._Pi = None
        self._beta = None

    def Pi(self) -> np.ndarray:
        """First stage coefficients: Π̂ = (Z'Z)^{-1} Z'X."""
        if self._Pi is None:
            self._Pi = np.linalg.solve(self.Szz, self.Szx)
        return self._Pi

    def predict_xhat(self, z: np.ndarray) -> np.ndarray:
        """Predict X̂ = z'Π̂ from instruments."""
        return np.asarray(z).reshape(self.dz) @ self.Pi()

    def beta(self) -> np.ndarray:
        """
        Second stage coefficients using PROPER 2SLS:
        β̂ = (Π̂'Z'ZΠ̂)^{-1} Π̂'Z'Y
        """
        if self._beta is None:
            Pi = self.Pi()
            # Form X̂'X̂ = Π̂'Z'ZΠ̂
            XhatXhat = Pi.T @ self.Szz @ Pi + self.lam2 * np.eye(self.dx)
            # Form X̂'Y = Π̂'Z'Y
            XhatY = Pi.T @ self.Szy
            self._beta = np.linalg.solve(XhatXhat, XhatY)
        return self._beta

    def predict_y_from_z(self, z: np.ndarray) -> float:
        """Predict Y from instruments: ŷ = z'Π̂β̂."""
        xhat = self.predict_xhat(z)
        return float(self.beta().dot(xhat))

    def predict_y_from_x(self, x: np.ndarray) -> float:
        """
        Structural prediction at any hypothetical x.
        Uses the 2SLS β̂ as the structural slope.
        """
        x = np.asarray(x).reshape(self.dx)
        return float(self.beta().dot(x))

    # VECTORIZED BATCH PREDICTION (REAL OPTIMIZATION)
    def predict_y_from_z_batch(self, Z_batch: np.ndarray) -> np.ndarray:
        """Vectorized batch prediction from instruments.

        Args:
            Z_batch: (n_samples, dz) array of instruments
        Returns:
            predictions: (n_samples,) array of predictions
        """
        # Get coefficients once
        Pi = self.Pi()  # (dz, dx)
        beta = self.beta()  # (dx,)

        # Batch computation: Z @ Pi @ beta
        # (n, dz) @ (dz, dx) @ (dx,) = (n,)
        xhat_batch = Z_batch @ Pi  # (n, dx)
        predictions = xhat_batch @ beta  # (n,)

        return predictions

    def var_proxy_from_z(self, z: np.ndarray) -> float:
        """Variance proxy for UCB using projected design."""
        z = np.asarray(z).reshape(self.dz)
        Pi = self.Pi()
        xhat = z @ Pi
        XhatXhat = Pi.T @ self.Szz @ Pi + self.lam2 * np.eye(self.dx)
        v = np.linalg.solve(XhatXhat, xhat)
        return float(xhat.dot(v))

    def var_proxy_from_x(self, x: np.ndarray) -> float:
        """Variance proxy for UCB at a given x."""
        x = np.asarray(x).reshape(self.dx)
        Pi = self.Pi()
        XhatXhat = Pi.T @ self.Szz @ Pi + self.lam2 * np.eye(self.dx)
        v = np.linalg.solve(XhatXhat, x)
        return float(x.dot(v))


# -----------------------------------------------------------------------------
# Online Kernel IV with RFF (2SLS-style)
# -----------------------------------------------------------------------------

class OnlineKIV_RFF:
    """
    Online Kernel Instrumental Variables using Random Fourier Features.
    
    First stage:  φ_x(X) = φ_z(Z)'T + noise  (kernel ridge on each RFF coordinate)
    Second stage: Y = φ̂_x'w + η  where φ̂_x = predicted from first stage
    """
    
    def __init__(self, dz: int, rff_z: RFF, rff_x: RFF, 
                 lam1: float = 1.0, lam2: float = 1.0):
        self.dz = dz
        self.rff_z = rff_z
        self.rff_x = rff_x
        self.Dz = rff_z.n_features
        self.Dx = rff_x.n_features
        
        # First stage: one ridge regression per RFF coordinate of X
        self.stage1 = [OnlineRidge(self.Dz, lam1) for _ in range(self.Dx)]
        
        # Second stage: ridge regression on predicted φ_x
        self.stage2 = OnlineRidge(self.Dx, lam2)

    def update(self, z: np.ndarray, x: np.ndarray, y: float) -> None:
        """Update both stages with new observation."""
        z = np.asarray(z).reshape(self.dz)
        x = np.asarray(x).reshape(-1)
        
        phi_z = self.rff_z.phi(z)
        phi_x = self.rff_x.phi(x)
        
        # First stage: regress each φ_x[k] on φ_z
        for k in range(self.Dx):
            self.stage1[k].update(phi_z, float(phi_x[k]))
        
        # Second stage: regress Y on predicted φ̂_x
        phi_x_hat = self._predict_phi_x_hat(phi_z)
        self.stage2.update(phi_x_hat, float(y))

    def _predict_phi_x_hat(self, phi_z: np.ndarray) -> np.ndarray:
        """Predict φ̂_x from φ_z using first stage."""
        return np.array([m.predict(phi_z) for m in self.stage1])

    def predict_phi_x_hat_from_z(self, z: np.ndarray) -> np.ndarray:
        """Predict φ̂_x from raw instruments z."""
        phi_z = self.rff_z.phi(np.asarray(z).reshape(self.dz))
        return self._predict_phi_x_hat(phi_z)

    def predict_y_from_z(self, z: np.ndarray) -> float:
        """Predict Y from instruments."""
        phi_x_hat = self.predict_phi_x_hat_from_z(z)
        return self.stage2.predict(phi_x_hat)

    def predict_y_from_x(self, x: np.ndarray) -> float:
        """Structural prediction at any hypothetical x."""
        x = np.asarray(x).reshape(-1)
        phi_x = self.rff_x.phi(x)
        return self.stage2.predict(phi_x)

    # VECTORIZED BATCH PREDICTIONS (REAL OPTIMIZATION)
    def predict_y_from_z_batch(self, Z_batch: np.ndarray) -> np.ndarray:
        """Vectorized batch prediction from instruments.

        Args:
            Z_batch: (n_samples, dz) array of instruments
        Returns:
            predictions: (n_samples,) array of predictions
        """
        # VECTORIZED RFF features (3-5x faster than loop)
        phi_z_batch = self.rff_z.phi_batch(Z_batch)  # (n, Dz)

        # Vectorize stage 1: predict all phi_x coordinates at once
        w = self.stage2.w()  # Get stage 2 weights once
        stage1_weights = np.array([m.w() for m in self.stage1])  # (Dx, Dz)

        # Batch matrix multiply: (n, Dz) @ (Dz, Dx) = (n, Dx)
        phi_x_hat_batch = phi_z_batch @ stage1_weights.T

        # Batch stage 2: (n, Dx) @ (Dx,) = (n,)
        predictions = phi_x_hat_batch @ w

        return predictions

    def d_eff(self, cache_interval: int = 50) -> float:
        """Effective dimension: d_eff(Ĥ_t, λ) = Tr(Ĥ_t (Ĥ_t + λI)^{-1}).

        In RFF coordinates: d_eff = Σ_i (1 - λ / a_i) where a_i are eigenvalues
        of A = λI + Σ φ̂φ̂ᵀ.

        Cached: eigendecomposition recomputed every `cache_interval` updates.
        """
        n = self.stage2._n_updates
        if (not hasattr(self, '_d_eff_cache') or
                n - self._d_eff_last_n >= cache_interval):
            eigs = np.linalg.eigvalsh(self.stage2.A)
            lam = self.stage2.lam
            self._d_eff_cache = max(
                float(np.sum(1.0 - lam / np.maximum(eigs, lam + 1e-12))), 1.0)
            self._d_eff_last_n = n
        return self._d_eff_cache

    def beta_t(self, t: int, delta: float = 0.1, sigma_eta: float = 1.0,
               L_phi: float = 1.0) -> float:
        """Paper's exact bound (eq. 8):

        b_t(δ) = d_eff · σ²_η · log((1 + t·L²_φ / (λ·d_eff)) / δ)
        Returns √(b_t(δ)) for use as the UCB scaling.
        """
        d = self.d_eff()
        lam = self.stage2.lam
        log_arg = (1.0 + t * L_phi**2 / (lam * d)) / delta
        b_t = d * sigma_eta**2 * math.log(max(log_arg, 1.0))
        return math.sqrt(max(b_t, 1e-12))

    def ucb_from_z(self, z: np.ndarray, beta: float) -> float:
        """UCB from instruments."""
        phi_x_hat = self.predict_phi_x_hat_from_z(z)
        mu = self.stage2.predict(phi_x_hat)
        s2 = self.stage2.var_proxy(phi_x_hat)
        return float(mu + beta * math.sqrt(max(s2, 1e-12)))

    def ucb_from_x(self, x: np.ndarray, beta: float) -> float:
        """UCB on structural value at a given x."""
        x = np.asarray(x).reshape(-1)
        phi_x = self.rff_x.phi(x)
        mu = self.stage2.predict(phi_x)
        s2 = self.stage2.var_proxy(phi_x)
        return float(mu + beta * math.sqrt(max(s2, 1e-12)))


# ══════════════════════════════════════════════════════════════════
# Online Sieve IV (polynomial basis 2SLS)
# ══════════════════════════════════════════════════════════════════
class OnlineSieveIV:
    def __init__(self, dz, dx, degree=3, lam1=1., lam2=1.):
        self.dz = dz; self.dx = dx; self.degree = degree
        self.Dz = self._bdim(dz, degree)
        self.Dx = self._bdim(dx, degree)
        self.stage1 = [OnlineRidge(self.Dz, lam1) for _ in range(self.Dx)]
        self.stage2 = OnlineRidge(self.Dx, lam2)
        self._n = 0

    @staticmethod
    def _bdim(d, deg):
        from math import comb
        return comb(d + deg, deg)

    def _poly(self, x, d, deg):
        x = np.asarray(x).reshape(d)
        terms = [1.0]
        for i in range(d): terms.append(x[i])
        if deg >= 2:
            for i in range(d):
                for j in range(i, d): terms.append(x[i]*x[j])
        if deg >= 3:
            for i in range(d):
                for j in range(i, d):
                    for k in range(j, d): terms.append(x[i]*x[j]*x[k])
        if deg >= 4:
            for i in range(d):
                for j in range(i, d):
                    for k in range(j, d):
                        for l in range(k, d): terms.append(x[i]*x[j]*x[k]*x[l])
        return np.array(terms[:self._bdim(d, deg)])

    def phi_z(self, z): return self._poly(z, self.dz, self.degree)
    def phi_x(self, x): return self._poly(x, self.dx, self.degree)

    def update(self, z, x, y):
        pz = self.phi_z(z); px = self.phi_x(x)
        for k in range(self.Dx):
            self.stage1[k].update(pz, float(px[k]))
        px_hat = np.array([m.predict(pz) for m in self.stage1])
        self.stage2.update(px_hat, float(y))
        self._n += 1

    def predict_y_from_z(self, z):
        pz = self.phi_z(z)
        px_hat = np.array([m.predict(pz) for m in self.stage1])
        return self.stage2.predict(px_hat)

    def predict_y_from_x(self, x):
        return self.stage2.predict(self.phi_x(x))

    def predict_y_from_z_batch(self, Z_batch):
        """Vectorized batch prediction from instruments."""
        pz_batch = np.array([self.phi_z(Z_batch[i]) for i in range(len(Z_batch))])
        px_hat_batch = np.array([[m.predict(pz_batch[i]) for m in self.stage1]
                                for i in range(len(Z_batch))])
        return np.array([self.stage2.predict(px_hat_batch[i]) for i in range(len(Z_batch))])

    def ucb_from_x(self, x, beta):
        px = self.phi_x(x)
        mu = self.stage2.predict(px)
        s2 = self.stage2.var_proxy(px)
        return float(mu + beta * math.sqrt(max(s2, 1e-12)))

    def var_proxy_from_z(self, z):
        pz = self.phi_z(z)
        return float(np.sum([m.var_proxy(pz) for m in self.stage1]))

    def d_eff(self, lam=None):
        """Effective dimension: d_eff = tr(A(A+λI)^{-1})."""
        A = self.stage2.A.copy()
        if lam is None: lam = self.stage2.lam
        eigs = np.linalg.eigvalsh(A - lam*np.eye(A.shape[0]))
        eigs = np.maximum(eigs, 0.)
        return float(np.sum(eigs / (eigs + lam)))


# ══════════════════════════════════════════════════════════════════
# Online DFIV (Deep Feature IV, simplified with RFF features)
# ══════════════════════════════════════════════════════════════════
class OnlineDFIV:
    """
    DFIV (Xu et al., ICLR 2021) adapted to online setting.
    Uses RFF features for both Z and X, then solves:
      Stage 1: φ_x = Π φ_z  (feature-to-feature regression)
      Stage 2: Y = β^T φ̂_x  (structural regression on predicted features)
    """
    def __init__(self, dz, dx, D_z=200, D_x=200, sigma_z=1., sigma_x=0.5,
                 lam1=1., lam2=1., rng=None):
        if rng is None: rng = np.random.default_rng(0)
        self.dz = dz; self.dx = dx
        self.rff_z = RFF(dz, D_z, sigma_z, rng)
        self.rff_x = RFF(dx, D_x, sigma_x, rng)
        self.Dz = D_z; self.Dx = D_x
        self.Szz = lam1 * np.eye(D_z)
        self.Szx = np.zeros((D_z, D_x))
        self.stage2 = OnlineRidge(D_x, lam2)
        self._Pi = None

    def update(self, z, x, y):
        z = np.asarray(z).reshape(self.dz); x = np.asarray(x).reshape(self.dx)
        phi_z = self.rff_z.phi(z); phi_x = self.rff_x.phi(x)
        self.Szz += np.outer(phi_z, phi_z)
        self.Szx += np.outer(phi_z, phi_x)
        self._Pi = None
        phi_x_hat = self._predict_phi_x(phi_z)
        self.stage2.update(phi_x_hat, float(y))

    def _get_Pi(self):
        if self._Pi is None:
            self._Pi = np.linalg.solve(self.Szz, self.Szx)
        return self._Pi

    def _predict_phi_x(self, phi_z):
        return phi_z @ self._get_Pi()

    def predict_y_from_z(self, z):
        phi_z = self.rff_z.phi(np.asarray(z).reshape(self.dz))
        phi_x_hat = self._predict_phi_x(phi_z)
        return self.stage2.predict(phi_x_hat)

    def predict_y_from_x(self, x):
        phi_x = self.rff_x.phi(np.asarray(x).reshape(self.dx))
        return self.stage2.predict(phi_x)

    def predict_y_from_z_batch(self, Z_batch):
        """Vectorized batch prediction from instruments."""
        phi_z_batch = np.array([self.rff_z.phi(Z_batch[i]) for i in range(len(Z_batch))])
        Pi = self._get_Pi()
        phi_x_hat_batch = phi_z_batch @ Pi
        return np.array([self.stage2.predict(phi_x_hat_batch[i]) for i in range(len(Z_batch))])

    def ucb_from_x(self, x, beta):
        phi_x = self.rff_x.phi(np.asarray(x).reshape(self.dx))
        mu = self.stage2.predict(phi_x)
        s2 = self.stage2.var_proxy(phi_x)
        return float(mu + beta * math.sqrt(max(s2, 1e-12)))

    def var_proxy_from_z(self, z):
        phi_z = self.rff_z.phi(np.asarray(z).reshape(self.dz))
        return float(self.stage2.var_proxy(self._predict_phi_x(phi_z)))


# ─────────────────────────────────────────────────────────────────
# Structural Functions for Synthetic Experiments
# ─────────────────────────────────────────────────────────────────

def make_sincos_f() -> Callable:
    """h(x) = sum of sin/cos at two frequency levels."""
    def f(x):
        x = float(np.asarray(x).reshape(-1)[0])
        return (0.5*x
                + 0.8*np.sin(2*np.pi*x) + 0.4*np.cos(4*np.pi*x)
                + 0.3*np.sin(8*np.pi*x) + 0.2*np.cos(12*np.pi*x))
    return f


def make_sincos_g() -> Callable:
    def g(z):
        return 0.8*np.tanh(0.9*float(z)) + 0.3*np.sin(1.5*float(z))
    return g


def generate_sincos(T, rho=0.7, sigma_eps=0.3, sigma_eta=0.5, seed=0):
    """
    FIXED DGP:
      Z ~ N(0,1)
      u ~ N(0,1), v ~ N(0,1) independent
      eps = sigma_eps * u                        (noise on X)
      eta = sigma_eta * (rho*u + sqrt(1-rho²)*v) (confounding on Y)
      X_clean = g(Z)
      X_obs = X_clean + eps
      Y = h(X_clean) + eta          ← h depends on CLEAN X

    sigma_eta = 0.5 (LARGE) so the confounding is strong and visible.
    Returns Z (T,1), X_obs (T,1), Y (T,), X_clean (T,1) — all 1D now (dz=1, dx=1)
    """
    rng = np.random.default_rng(seed)
    h = make_sincos_f(); g = make_sincos_g()
    Z = rng.normal(size=(T, 1))
    u = rng.normal(size=T); v = rng.normal(size=T)
    eps = sigma_eps * u
    eta = sigma_eta * (rho * u + math.sqrt(max(1 - rho**2, 0.)) * v)
    X_clean = np.array([g(Z[t, 0]) for t in range(T)]).reshape(-1, 1)
    X_obs = X_clean + eps.reshape(-1, 1)
    Y = np.array([h(X_clean[t, 0]) + eta[t] for t in range(T)])
    return Z, X_obs, Y, X_clean


# ─────────────────────────────────────────────────────────────────
# RKHS DGP: Random Kernel Functions (Zhou & Ji, NeurIPS 2022 style)
# ─────────────────────────────────────────────────────────────────

def _rbf_kernel(x: float, xp: float, lengthscale: float) -> float:
    """Squared-exponential (RBF) kernel: k(x, x') = exp(-|x-x'|² / (2l²))."""
    return math.exp(-0.5 * (x - xp) ** 2 / (lengthscale ** 2))


def _rbf_gram(points: np.ndarray, lengthscale: float) -> np.ndarray:
    """Gram matrix K_{ij} = k(x_i, x_j) for 1-D points."""
    n = len(points)
    K = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            K[i, j] = K[j, i] = _rbf_kernel(points[i], points[j], lengthscale)
    return K


def make_rkhs_f(
    p: int = 12,
    lengthscale: float = 0.5,
    domain: Tuple[float, float] = (-2.0, 2.0),
    seed: int = 0,
) -> Tuple[Callable, float, np.ndarray]:
    """
    Generate random RKHS structural function h(x) = Σ aᵢ k(x, xᵢ).

    Args:
        p: Number of support points (controls complexity).
        lengthscale: RBF kernel lengthscale l (smaller → rougher).
        domain: (lo, hi) for support points.
        seed: RNG seed.

    Returns:
        h_func   – callable, evaluates h at any scalar x
        rkhs_norm – ‖h‖_Hk = √(aᵀ K a)
        x_support – (p,) array of support locations
    """
    rng = np.random.default_rng(seed)
    x_support = rng.uniform(domain[0], domain[1], size=p)
    a = rng.uniform(-1.0, 1.0, size=p)

    K = _rbf_gram(x_support, lengthscale)
    rkhs_norm = float(np.sqrt(max(a @ K @ a, 0.0)))

    def h(x):
        x = float(np.asarray(x).reshape(-1)[0])
        return float(sum(a[i] * _rbf_kernel(x, x_support[i], lengthscale)
                         for i in range(p)))

    return h, rkhs_norm, x_support


def make_rkhs_g(
    q: int = 12,
    lengthscale: float = 0.6,
    domain: Tuple[float, float] = (-3.0, 3.0),
    seed: int = 1,
) -> Tuple[Callable, np.ndarray]:
    """
    Generate random RKHS first-stage function g(z) = Σ bⱼ k(z, zⱼ).

    Returns:
        g_func    – callable, evaluates g at any scalar z
        z_support – (q,) array of support locations
    """
    rng = np.random.default_rng(seed)
    z_support = rng.uniform(domain[0], domain[1], size=q)
    b = rng.uniform(-1.0, 1.0, size=q)

    def g(z):
        z = float(np.asarray(z).reshape(-1)[0])
        return float(sum(b[j] * _rbf_kernel(z, z_support[j], lengthscale)
                         for j in range(q)))

    return g, z_support


def generate_rkhs(
    T: int,
    h_func: Callable,
    g_func: Callable,
    rho: float = 0.7,
    sigma_eps: float = 0.3,
    sigma_eta: float = 0.5,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    IV data from pre-built RKHS functions.

    Same confounding structure as generate_sincos:
        Z ~ N(0,1), eps correlated with eta via ρ,
        X_clean = g(Z), X_obs = X_clean + eps,
        Y = h(X_clean) + eta.

    Returns Z (T,1), X_obs (T,1), Y (T,), X_clean (T,1).
    """
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(T, 1))
    u = rng.normal(size=T)
    v = rng.normal(size=T)
    eps = sigma_eps * u
    eta = sigma_eta * (rho * u + math.sqrt(max(1 - rho ** 2, 0.0)) * v)
    X_clean = np.array([g_func(Z[t, 0]) for t in range(T)]).reshape(-1, 1)
    X_obs = X_clean + eps.reshape(-1, 1)
    Y = np.array([h_func(X_clean[t, 0]) + eta[t] for t in range(T)])
    return Z, X_obs, Y, X_clean


# Legacy functions (renamed with _legacy suffix for backward compatibility)
def make_nonlinear_f_legacy(dx: int) -> Callable:
    """Legacy: Complex nonlinear structural function (kept for reference)."""
    a = np.linspace(0.6, 1.2, dx)
    b = np.linspace(-0.25, -0.08, dx)

    def f(x: np.ndarray) -> float:
        x = np.asarray(x).reshape(dx)
        x0 = x[0]
        x1 = x[1] if dx > 1 else 1.0
        return float(
            a.dot(x) + b.dot(x**2) +
            1.5 * np.sin(2.0 * x0) +
            0.8 * np.cos(1.5 * x0) +
            0.6 * np.tanh(1.2 * x0) +
            0.4 * np.exp(-0.5 * x0**2) +
            0.3 * np.sin(1.5 * x0 * x1)
        )
    return f


def g_nonlinear_legacy(Z: np.ndarray, dx: int) -> np.ndarray:
    """Legacy: Nonlinear first-stage function (kept for reference)."""
    Z = np.asarray(Z)
    if Z.ndim == 1:
        Z = Z.reshape(1, -1)
    z1 = Z[:, 0]
    z2 = Z[:, 1] if Z.shape[1] > 1 else np.zeros_like(z1)
    z3 = Z[:, 2] if Z.shape[1] > 2 else np.zeros_like(z1)
    x1 = 0.9 * np.tanh(0.8 * z1 + 0.4 * z2) + 0.25 * np.sin(1.3 * z3)
    if dx == 1:
        return x1.reshape(-1, 1)
    x2 = (0.7 * np.sin(0.9 * z2) +
          0.3 * (z1 * z3) / (1.0 + z1**2) +
          0.2 * np.tanh(z1 - z2))
    return np.stack([x1, x2], axis=1)


def generate_synth_regression_stream_legacy(
    T: int, dz: int, dx: int, rho: float,
    sigma_eps: float = 0.3, sigma_eta: float = 0.3, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Legacy: Complex multivariate DGP (kept for reference)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(T, dz))
    X_clean = g_nonlinear_legacy(Z, dx)
    u = rng.normal(size=T)
    v = rng.normal(size=T)
    eta = sigma_eta * (rho * u + math.sqrt(max(1 - rho**2, 0.0)) * v)
    eps = rng.normal(scale=sigma_eps, size=(T, dx))
    eps[:, 0] = sigma_eps * u
    X_obs = X_clean + eps
    f = make_nonlinear_f_legacy(dx)
    Y = np.array([f(X_obs[t]) + eta[t] for t in range(T)])
    return Z, X_obs, Y, X_clean


# -----------------------------------------------------------------------------
# Pricing Environment with Endogeneity
# -----------------------------------------------------------------------------

def make_pricing_h(
    p: int = 15,
    lengthscale: float = 0.4,
    domain: Tuple[float, float] = (-1.0, 4.0),
    seed: int = 2024,
) -> Tuple[Callable, float]:
    """
    Random RKHS structural function for pricing, inspired by Zhou & Ji (NeurIPS 2022).

    h(x) = Σ aᵢ k(x, xᵢ)  where k is SE kernel.

    This directly models the structural mapping from treatment (observed price)
    to outcome (revenue/welfare). Multi-modal with interior optima — much harder
    than a simple logistic demand curve.

    Args:
        p:            Number of kernel support points (controls complexity).
        lengthscale:  SE kernel lengthscale (smaller → more oscillatory).
        domain:       Support point range.
        seed:         Deterministic RNG seed.

    Returns:
        h_func    – callable: h(x) -> float
        rkhs_norm – ‖h‖_Hk
    """
    rng = np.random.default_rng(seed)
    x_support = rng.uniform(domain[0], domain[1], size=p)
    a = rng.uniform(-1.0, 1.0, size=p)

    K = _rbf_gram(x_support, lengthscale)
    rkhs_norm = float(np.sqrt(max(a @ K @ a, 0.0)))

    def h(x):
        x = float(np.asarray(x).reshape(-1)[0])
        return float(sum(
            a[i] * _rbf_kernel(x, x_support[i], lengthscale)
            for i in range(p)))

    return h, rkhs_norm


def make_pricing_g(
    q: int = 10,
    lengthscale: float = 0.8,
    domain: Tuple[float, float] = (-3.0, 3.0),
    seed: int = 2025,
) -> Callable:
    """
    Random RKHS cost-shifter function g(z).

    g(z) = Σ bⱼ k(z, zⱼ)  — consistent with RKHS theory.

    Returns:
        g_func – callable: g(z) -> float
    """
    rng = np.random.default_rng(seed)
    z_support = rng.uniform(domain[0], domain[1], size=q)
    b = rng.uniform(-0.8, 0.8, size=q)

    def g(z):
        z = float(np.asarray(z).reshape(-1)[0])
        return float(sum(
            b[j] * _rbf_kernel(z, z_support[j], lengthscale)
            for j in range(q)))

    return g


@dataclass
class PricingEnvIV:
    """
    Pricing environment with endogenous treatment and RKHS functions.

    Model (Zhou & Ji NeurIPS 2022 inspired):
        h(·)  = Σ aᵢ k(·, xᵢ)           — random RKHS structural function
        g(·)  = Σ bⱼ k(·, zⱼ)           — random RKHS cost shifter
        x_clean = price + γ * g(z)        — structural treatment
        x_obs   = x_clean + ε             — observed with noise
        y       = h(x_obs) + η            — outcome (revenue/welfare)
        Cov(ε, η) = ρ * σ_ε * σ_η         — endogeneity

    σ_ε = σ_η = 0.5 (moderate noise): large enough that confounding
    shifts the observational argmax away from the true structural
    optimum at ρ ≥ 0.3, creating genuine operational impact for IV.

    h is multi-modal with interior optima, making the bandit problem
    genuinely difficult. The agent must learn h via IV to choose
    optimal prices, exactly the scenario our Kernel-IV is designed for.
    """
    rho: float
    gamma: float = 0.65
    sigma_eps: float = 0.5
    sigma_eta: float = 0.5
    seed: int = 0
    demand_seed: int = 2024
    rng: np.random.Generator = field(init=False)
    _h: Callable = field(init=False)
    _g: Callable = field(init=False)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        # Build RKHS functions (deterministic from demand_seed, not per-run seed)
        self._h, _ = make_pricing_h(seed=self.demand_seed)
        self._g = make_pricing_g(seed=self.demand_seed + 1)

    def f(self, x: float) -> float:
        """Structural function h(x): RKHS mapping treatment → outcome."""
        return self._h(x)

    def g(self, z: float) -> float:
        """RKHS cost-shifter / first-stage function."""
        return self._g(z)

    def step(self, price: float, z: float) -> Tuple:
        """
        Execute one step of the pricing environment.

        Returns: (z_arr, x_obs_arr, y_obs, f_obs, f_causal, x_clean)
        """
        # Correlated noise
        u = self.rng.normal()
        v = self.rng.normal()
        eta = self.sigma_eta * (self.rho * u + math.sqrt(max(1 - self.rho**2, 0.0)) * v)
        eps = self.sigma_eps * u

        # Structural and observed values
        x_clean = price + self.gamma * self.g(z)
        x_obs = x_clean + eps
        y_obs = self.f(x_obs) + eta

        return (
            np.array([z]),
            np.array([x_obs]),
            y_obs,
            self.f(x_obs),      # Observational value
            self.f(x_clean),    # Causal/structural value
            x_clean
        )


# -----------------------------------------------------------------------------
# Statistical Analysis Utilities
# -----------------------------------------------------------------------------

def mean_ci95(curves: List[np.ndarray], axis: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute mean and 95% confidence interval using t-distribution.

    Args:
        curves: List of arrays (one per trial)
        axis: Axis along which to compute statistics

    Returns:
        mean, ci_half_width (use as mean ± ci for plotting)
    """
    A = np.stack(curves, axis=0)
    n = A.shape[0]
    mean = A.mean(axis=axis)
    se = A.std(axis=axis, ddof=1) / np.sqrt(n)
    # 95% CI: t_{n-1, 0.975} * SE
    t_crit = scipy.stats.t.ppf(0.975, n - 1)
    ci = t_crit * se
    return mean, ci


def paired_ttest(samples_a: List[float], samples_b: List[float]) -> Tuple[float, float]:
    """
    Perform paired t-test comparing two methods.

    Args:
        samples_a: Final regrets from method A (one per trial)
        samples_b: Final regrets from method B (one per trial)

    Returns:
        t_statistic, p_value
    """
    # Paired differences
    diffs = np.array(samples_a) - np.array(samples_b)
    n = len(diffs)

    if n < 2:
        return np.nan, np.nan

    mean_diff = diffs.mean()
    se_diff = diffs.std(ddof=1) / np.sqrt(n)

    if se_diff == 0:
        return np.inf if mean_diff > 0 else -np.inf, 0.0

    t_stat = mean_diff / se_diff
    p_val = 2 * (1 - scipy.stats.t.cdf(abs(t_stat), n - 1))  # two-tailed

    return t_stat, p_val


def plot_dotwhisker(
    data: Dict[str, Dict[float, list]],
    method_spec: list,
    rhos: list,
    ylabel: str,
    title: str,
    outpath: str,
    log_y: bool = False,
    highlight_last: bool = True,
):
    """
    Dot-and-whisker plot: methods on x-axis, grouped by ρ.

    Args:
        data: {method_key: {rho: [samples]}}
        method_spec: [(key, label, color), ...]
        rhos: list of ρ values
        ylabel, title: axis labels
        outpath: save path
        log_y: whether to use log y-axis
        highlight_last: shade last method column (Kernel-IV)
    """
    n_methods = len(method_spec)
    n_rhos = len(rhos)

    fig, ax = plt.subplots(figsize=(10, 6))

    group_width = 0.7
    dot_spacing = group_width / max(n_rhos, 1)

    # ρ-specific colors and markers
    palette = ["#4A90D9", "#6ABF69", "#E8963E", "#D94A4A"]
    markers = ["o", "^", "s", "D"]
    rho_colors = {r: palette[i % len(palette)] for i, r in enumerate(rhos)}
    rho_markers = {r: markers[i % len(markers)] for i, r in enumerate(rhos)}

    x_centers = np.arange(n_methods)

    for ri, rho in enumerate(rhos):
        x_offset = (ri - (n_rhos - 1) / 2) * dot_spacing
        means, cis = [], []

        for mi, (key, label, color) in enumerate(method_spec):
            if key not in data or rho not in data[key]:
                means.append(np.nan)
                cis.append(0)
                continue
            samples = np.array(data[key][rho])
            mu = np.mean(samples)
            n = len(samples)
            if n < 2:
                means.append(mu)
                cis.append(0)
                continue
            se = np.std(samples, ddof=1) / np.sqrt(n)
            t_crit = scipy.stats.t.ppf(0.975, n - 1)
            means.append(mu)
            cis.append(t_crit * se)

        xs = x_centers + x_offset
        ax.errorbar(xs, means, yerr=cis,
                    fmt=rho_markers[rho], markersize=8, capsize=4,
                    linewidth=0, elinewidth=1.5, color=rho_colors[rho],
                    label=f"ρ = {rho:.1f}", zorder=3)

    ax.set_xticks(x_centers)
    ax.set_xticklabels([label for _, label, _ in method_spec], fontsize=10)
    ax.set_ylabel(ylabel, fontsize=12)
    if log_y:
        ax.set_yscale("log")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, title="Endogeneity", title_fontsize=10)
    ax.grid(True, alpha=0.3, axis="y", which="both" if log_y else "major")

    if highlight_last and n_methods > 0:
        ax.axvspan(x_centers[-1] - 0.4, x_centers[-1] + 0.4,
                   alpha=0.08, color="green", zorder=0)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_rkhs_compact(
    all_results: Dict,
    method_spec: list,
    lengthscales: list,
    rhos: list,
    outdir: str,
):
    """
    Compact RKHS summary figure: 1×3 panel dot-whisker (one per lengthscale),
    plus a heatmap of mean MSE across methods × (lengthscale, ρ) configurations.

    Replaces the 19+ individual RKHS plots with two clean figures suitable
    for a Management Science paper.
    """
    n_ls = len(lengthscales)
    n_rhos = len(rhos)
    n_methods = len(method_spec)

    # ── Figure 1: Compact dot-whisker panels (1 × n_ls) ──────────────────
    fig, axes = plt.subplots(1, n_ls, figsize=(5.0 * n_ls, 5.0), sharey=True)
    if n_ls == 1:
        axes = [axes]

    palette = ["#4A90D9", "#6ABF69", "#E8963E", "#D94A4A"]
    markers = ["o", "^", "s", "D"]
    rho_colors = {r: palette[i % len(palette)] for i, r in enumerate(rhos)}
    rho_markers = {r: markers[i % len(markers)] for i, r in enumerate(rhos)}

    group_width = 0.65
    dot_spacing = group_width / max(n_rhos, 1)

    for li, ls in enumerate(lengthscales):
        ax = axes[li]
        x_centers = np.arange(n_methods)

        for ri, rho in enumerate(rhos):
            x_offset = (ri - (n_rhos - 1) / 2) * dot_spacing
            means, cis = [], []

            for mi, (key, label, color) in enumerate(method_spec):
                cfg_key = f"l{ls:.2f}_rho{rho:.2f}"
                cfg = all_results.get(cfg_key, {})
                samples = cfg.get("final_struct_mse", {}).get(key, [])
                if len(samples) < 2:
                    means.append(np.mean(samples) if samples else np.nan)
                    cis.append(0)
                    continue
                samples = np.array(samples)
                mu = np.mean(samples)
                n = len(samples)
                se = np.std(samples, ddof=1) / np.sqrt(n)
                t_crit = scipy.stats.t.ppf(0.975, n - 1)
                means.append(mu)
                cis.append(t_crit * se)

            xs = x_centers + x_offset
            ax.errorbar(xs, means, yerr=cis,
                        fmt=rho_markers[rho], markersize=7, capsize=3,
                        linewidth=0, elinewidth=1.3, color=rho_colors[rho],
                        label=f"ρ = {rho:.1f}" if li == 0 else None, zorder=3)

        # Log scale so outliers don't crush the rest
        ax.set_yscale('log')
        ax.set_xticks(x_centers)
        ax.set_xticklabels([label for _, label, _ in method_spec],
                           fontsize=8.5, rotation=25, ha="right")
        ax.set_title(f"$\\ell = {ls}$", fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.25, axis="y", which='both')

        # Highlight Kernel-IV column
        if n_methods > 0:
            ax.axvspan(x_centers[-1] - 0.4, x_centers[-1] + 0.4,
                       alpha=0.07, color="green", zorder=0)

    axes[0].set_ylabel("Final Structural MSE (log scale)", fontsize=11)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center", ncol=n_rhos, fontsize=9,
        title="Endogeneity (ρ)", title_fontsize=9,
        bbox_to_anchor=(0.5, 1.02), frameon=True, edgecolor='0.8',
    )
    fig.suptitle("RKHS DGP — Final MSE by Method, Endogeneity, and Lengthscale",
                 fontsize=12, fontweight="bold", y=1.07)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "rkhs_compact_dotwhisker.png"),
                dpi=250, bbox_inches="tight")
    plt.close(fig)

    # ── Figure 2: Heatmap of mean MSE (methods × configs) ────────────────
    config_labels = [f"$\\ell$={ls}, ρ={rho}" for ls in lengthscales for rho in rhos]
    method_keys = [k for k, _, _ in method_spec]
    method_labels = [lbl for _, lbl, _ in method_spec]

    mse_matrix = np.full((n_methods, n_ls * n_rhos), np.nan)
    for ci, (ls, rho) in enumerate([(l, r) for l in lengthscales for r in rhos]):
        cfg_key = f"l{ls:.2f}_rho{rho:.2f}"
        cfg = all_results.get(cfg_key, {})
        fmse = cfg.get("final_struct_mse", {})
        for mi, key in enumerate(method_keys):
            samples = fmse.get(key, [])
            if samples:
                mse_matrix[mi, ci] = np.mean(samples)

    fig2, ax2 = plt.subplots(figsize=(1.2 * n_ls * n_rhos + 1.5, 0.6 * n_methods + 1.0))

    # Use log-scale coloring for better contrast
    with np.errstate(divide='ignore', invalid='ignore'):
        log_matrix = np.log10(mse_matrix)

    im = ax2.imshow(log_matrix, aspect="auto", cmap="RdYlGn_r")

    # Annotate cells with actual values
    for mi in range(n_methods):
        for ci in range(n_ls * n_rhos):
            val = mse_matrix[mi, ci]
            if np.isfinite(val):
                txt = f"{val:.3f}" if val < 1 else f"{val:.2f}"
                text_color = "white" if log_matrix[mi, ci] > np.nanmedian(log_matrix) else "black"
                ax2.text(ci, mi, txt, ha="center", va="center",
                         fontsize=8, color=text_color, fontweight="bold")

    ax2.set_xticks(range(len(config_labels)))
    ax2.set_xticklabels(config_labels, fontsize=8.5, rotation=35, ha="right")
    ax2.set_yticks(range(n_methods))
    ax2.set_yticklabels(method_labels, fontsize=9)
    ax2.set_title("RKHS DGP — Mean Final MSE (lower = better)",
                  fontsize=12, fontweight="bold", pad=10)

    cbar = fig2.colorbar(im, ax=ax2, shrink=0.8, pad=0.02)
    cbar.set_label("log₁₀(MSE)", fontsize=9)

    fig2.tight_layout()
    fig2.savefig(os.path.join(outdir, "rkhs_compact_heatmap.png"),
                 dpi=250, bbox_inches="tight")
    plt.close(fig2)


def plot_bias_variance(
    preds_by_method: Dict[str, list],
    y_true: np.ndarray,
    method_spec: list,
    rho: float,
    title: str,
    outpath: str,
):
    """
    Stacked bar chart: MSE = bias² + variance decomposition.

    Args:
        preds_by_method: {method_key: [pred_array_run1, pred_array_run2, ...]}
            Each pred_array has shape (n_eval,) — predictions on eval grid.
        y_true: (n_eval,) ground truth on eval grid.
        method_spec: [(key, label, color), ...]
        rho: endogeneity value (for labeling)
        title: plot title
        outpath: save path
    """
    keys = [k for k, _, _ in method_spec]
    labels = [lbl for _, lbl, _ in method_spec]
    colors_spec = [c for _, _, c in method_spec]

    bias2_vals, var_vals, mse_vals = [], [], []

    for key in keys:
        runs = preds_by_method.get(key, [])
        if len(runs) < 2:
            bias2_vals.append(0.0)
            var_vals.append(0.0)
            mse_vals.append(0.0)
            continue
        preds = np.stack(runs)  # (n_runs, n_eval)
        mean_pred = np.mean(preds, axis=0)  # (n_eval,)
        bias2 = np.mean((mean_pred - y_true) ** 2)
        variance = np.mean(np.var(preds, axis=0))
        mse = np.mean(np.mean((preds - y_true[None, :]) ** 2, axis=1))
        bias2_vals.append(bias2)
        var_vals.append(variance)
        mse_vals.append(mse)

    x = np.arange(len(keys))
    width = 0.55

    fig, ax = plt.subplots(figsize=(10, 6))
    bars_bias = ax.bar(x, bias2_vals, width, label="Bias²", color="#4A90D9", alpha=0.85)
    bars_var = ax.bar(x, var_vals, width, bottom=bias2_vals, label="Variance",
                      color="#E8963E", alpha=0.85)

    # MSE markers on top
    for i in range(len(keys)):
        total = bias2_vals[i] + var_vals[i]
        ax.plot(x[i], total, 'k_', markersize=12, markeredgewidth=2, zorder=4)
        ax.text(x[i], total * 1.02, f"{mse_vals[i]:.4f}",
                ha='center', va='bottom', fontsize=8, color='black')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Error", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    # Highlight Kernel-IV bar
    if len(keys) > 0:
        ax.axvspan(x[-1] - 0.4, x[-1] + 0.4, alpha=0.08, color="green", zorder=0)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_rkhs_curves_smallmultiples(
    all_results: Dict,
    method_spec: list,
    lengthscales: list,
    rhos: list,
    outdir: str,
):
    """
    3×3 small-multiples figure: rows = lengthscales, cols = ρ values.
    Each panel shows true h(x) (black dashed) plus mean prediction curve
    for each method, with ±1 std shading across runs.
    """
    n_ls = len(lengthscales)
    n_rhos = len(rhos)

    fig, axes = plt.subplots(
        n_ls, n_rhos, figsize=(4.2 * n_rhos, 3.5 * n_ls),
        sharex=True, sharey=False, squeeze=False,
    )

    # Consistent method colors
    method_colors = {
        "naive": "#1f77b4", "liniv": "#ff7f0e", "kiv": "#2ca02c",
        "dfiv": "#8c564b", "repriv": "#17becf",
    }

    for li, ls in enumerate(lengthscales):
        for ri, rho in enumerate(rhos):
            ax = axes[li][ri]
            cfg_key = f"l{ls:.2f}_rho{rho:.2f}"
            cfg = all_results.get(cfg_key, {})
            y_true = cfg.get("y_true_grid")
            preds = cfg.get("final_preds", {})

            # x_eval grid (matching worker code)
            x_eval = np.linspace(-1.5, 1.5, 200)

            if y_true is not None:
                ax.plot(x_eval, y_true, "k--", linewidth=1.8,
                        label="True $h(x)$", alpha=0.9, zorder=5)

            for key, label, _ in method_spec:
                runs = preds.get(key, [])
                if len(runs) < 1:
                    continue
                color = method_colors.get(key, "gray")
                arr = np.stack(runs)  # (n_runs, 200)
                mean_curve = np.mean(arr, axis=0)
                ax.plot(x_eval, mean_curve, color=color, linewidth=1.2,
                        label=label, alpha=0.85)
                if arr.shape[0] >= 2:
                    std_curve = np.std(arr, axis=0)
                    ax.fill_between(x_eval,
                                    mean_curve - std_curve,
                                    mean_curve + std_curve,
                                    color=color, alpha=0.12)

            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=7.5)

            # Row labels (leftmost column)
            if ri == 0:
                ax.set_ylabel(f"$\\ell = {ls}$", fontsize=10, fontweight="bold")

            # Column titles (top row)
            if li == 0:
                ax.set_title(f"$\\rho = {rho}$", fontsize=10, fontweight="bold")

    # Single shared legend at bottom
    handles, legend_labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center",
               ncol=len(method_spec) + 1, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fancybox=True)

    fig.suptitle("RKHS DGP — Fitted Structural Curves vs True $h(x)$",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "rkhs_curves_smallmultiples.png"),
                dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_rkhs_biasvar_heatmap(
    all_results: Dict,
    method_spec: list,
    lengthscales: list,
    rhos: list,
    outdir: str,
):
    """
    Side-by-side heatmaps: Bias² (left) and Variance (right).
    Rows = methods, columns = (lengthscale, ρ) configs.
    Replaces the 9 individual stacked-bar bias-variance plots.
    """
    n_ls = len(lengthscales)
    n_rhos = len(rhos)
    n_configs = n_ls * n_rhos
    method_keys = [k for k, _, _ in method_spec]
    method_labels = [lbl for _, lbl, _ in method_spec]
    n_methods = len(method_keys)

    bias2_matrix = np.full((n_methods, n_configs), np.nan)
    var_matrix = np.full((n_methods, n_configs), np.nan)

    config_labels = []
    for ls in lengthscales:
        for rho in rhos:
            config_labels.append(f"$\\ell$={ls}, ρ={rho}")
            ci = len(config_labels) - 1
            cfg_key = f"l{ls:.2f}_rho{rho:.2f}"
            cfg = all_results.get(cfg_key, {})
            y_true = cfg.get("y_true_grid")
            preds = cfg.get("final_preds", {})

            if y_true is None:
                continue

            for mi, key in enumerate(method_keys):
                runs = preds.get(key, [])
                if len(runs) < 2:
                    continue
                arr = np.stack(runs)  # (n_runs, n_eval)
                mean_pred = np.mean(arr, axis=0)
                bias2 = np.mean((mean_pred - y_true) ** 2)
                variance = np.mean(np.var(arr, axis=0))
                bias2_matrix[mi, ci] = bias2
                var_matrix[mi, ci] = variance

    fig, (ax_b, ax_v) = plt.subplots(
        1, 2, figsize=(1.3 * n_configs + 3.5, 0.6 * n_methods + 1.5),
        sharey=True,
    )

    for ax, matrix, title_str, cmap in [
        (ax_b, bias2_matrix, "Bias²", "Blues"),
        (ax_v, var_matrix, "Variance", "Oranges"),
    ]:
        with np.errstate(divide="ignore", invalid="ignore"):
            log_mat = np.log10(np.where(matrix > 0, matrix, np.nan))

        im = ax.imshow(log_mat, aspect="auto", cmap=cmap)

        # Annotate cells
        for mi in range(n_methods):
            for ci in range(n_configs):
                val = matrix[mi, ci]
                if np.isfinite(val):
                    txt = f"{val:.4f}" if val < 0.1 else (
                        f"{val:.3f}" if val < 1 else f"{val:.2f}")
                    lv = log_mat[mi, ci]
                    med = np.nanmedian(log_mat)
                    text_color = "white" if (np.isfinite(lv) and lv > med) else "black"
                    ax.text(ci, mi, txt, ha="center", va="center",
                            fontsize=7, color=text_color, fontweight="bold")

        ax.set_xticks(range(n_configs))
        ax.set_xticklabels(config_labels, fontsize=7.5, rotation=40, ha="right")
        ax.set_title(title_str, fontsize=11, fontweight="bold", pad=8)

        cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
        cbar.set_label(f"log₁₀({title_str})", fontsize=8)

    ax_b.set_yticks(range(n_methods))
    ax_b.set_yticklabels(method_labels, fontsize=9)

    fig.suptitle("RKHS DGP — Bias²/Variance Decomposition",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "rkhs_biasvar_heatmap.png"),
                dpi=250, bbox_inches="tight")
    plt.close(fig)


def significance_table(
    reg_causal: Dict[str, List[np.ndarray]],
    baseline_key: str = "kiv",
    method_names: Dict[str, str] = None
) -> str:
    """
    Generate statistical significance table comparing all methods to baseline.

    Args:
        reg_causal: Dict mapping method names to list of regret curves
        baseline_key: Method to compare against (default: "kiv")
        method_names: Pretty names for methods

    Returns:
        Formatted table string
    """
    if method_names is None:
        method_names = {
            "naive": "Naive",
            "liniv": "Linear IV",
            "sieveiv": "Sieve IV",
            "dfiv": "DFIV",
            "kiv": "Kernel-IV",
                    }

    # Extract final regrets (last timestep of each trial)
    final_regrets = {}
    for key in reg_causal.keys():
        final_regrets[key] = [curve[-1] for curve in reg_causal[key]]

    baseline_regrets = final_regrets[baseline_key]

    table = "\n" + "="*70 + "\n"
    table += f"Statistical Significance vs {method_names[baseline_key]}\n"
    table += "="*70 + "\n"
    table += f"{'Method':<15} {'Mean Regret':<15} {'95% CI':<20} {'p-value':<10} {'Sig':<5}\n"
    table += "-"*70 + "\n"

    for key in ["naive", "liniv", "sieveiv", "dfiv", "kiv"]:
        if key not in final_regrets:
            continue

        regrets = final_regrets[key]
        mean_reg = np.mean(regrets)

        # 95% CI
        n = len(regrets)
        se = np.std(regrets, ddof=1) / np.sqrt(n)
        t_crit = scipy.stats.t.ppf(0.975, n - 1)
        ci_low = mean_reg - t_crit * se
        ci_high = mean_reg + t_crit * se

        # Paired t-test vs baseline
        if key == baseline_key:
            p_val = np.nan
            sig = "—"
        else:
            _, p_val = paired_ttest(regrets, baseline_regrets)
            if p_val < 0.001:
                sig = "***"
            elif p_val < 0.01:
                sig = "**"
            elif p_val < 0.05:
                sig = "*"
            else:
                sig = ""

        p_str = f"{p_val:.4f}" if not np.isnan(p_val) else "—"
        table += f"{method_names[key]:<15} {mean_reg:<15.1f} [{ci_low:.1f}, {ci_high:.1f}]{'':>3} {p_str:<10} {sig:<5}\n"

    table += "-"*70 + "\n"
    table += "Significance levels: *** p<0.001, ** p<0.01, * p<0.05\n"
    table += "="*70 + "\n"

    return table


def generate_latex_results_table(
    all_results: Dict,
    rhos: List[float],
    method_names: Dict[str, str] = None,
    caption: str = "Final Cumulative Regret by Method and Endogeneity Strength",
    label: str = "tab:results"
) -> str:
    """
    Generate LaTeX table of results across multiple ρ values.

    Args:
        all_results: Dict mapping rho -> {"final_regrets_samples": {...}}
        rhos: List of rho values
        method_names: Pretty names for methods
        caption: Table caption
        label: LaTeX label

    Returns:
        LaTeX table string
    """
    if method_names is None:
        method_names = {
            "naive": "Naive",
            "liniv": "Linear IV",
            "sieveiv": "Sieve IV",
            "dfiv": "DFIV",
            "kiv": "Kernel-IV"
        }

    methods = ["naive", "liniv", "sieveiv", "dfiv", "kiv"]

    # Start table
    latex = "\\begin{table}[htbp]\n"
    latex += "  \\centering\n"
    latex += f"  \\caption{{{caption}}}\n"
    latex += f"  \\label{{{label}}}\n"
    latex += "  \\begin{tabular}{l" + "c" * len(rhos) + "}\n"
    latex += "    \\toprule\n"

    # Header row
    latex += "    Method & " + " & ".join([f"$\\rho={rho:.1f}$" for rho in rhos]) + " \\\\\n"
    latex += "    \\midrule\n"

    # Data rows
    for key in methods:
        latex += f"    {method_names[key]}"
        for rho in rhos:
            if rho not in all_results or "final_regrets_samples" not in all_results[rho]:
                latex += " & —"
                continue

            samples = all_results[rho]["final_regrets_samples"].get(key, [])
            if len(samples) == 0:
                latex += " & —"
                continue

            mean = np.mean(samples)
            n = len(samples)
            se = np.std(samples, ddof=1) / np.sqrt(n)
            t_crit = scipy.stats.t.ppf(0.975, n - 1)
            ci_width = t_crit * se

            latex += f" & ${mean:.0f} \\pm {ci_width:.0f}$"

        latex += " \\\\\n"

    # Footer
    latex += "    \\bottomrule\n"
    latex += "  \\end{tabular}\n"
    latex += "  \\vspace{2mm}\\\\\n"
    latex += "  {\\footnotesize Note: Values show mean $\\pm$ 95\\% confidence interval.}\n"
    latex += "\\end{table}\n"

    return latex


def generate_latex_significance_table(
    all_results: Dict,
    rho: float,
    baseline_key: str = "kiv",
    method_names: Dict[str, str] = None,
    caption: str = None,
    label: str = None
) -> str:
    """
    Generate LaTeX table of statistical significance for one ρ value.

    Args:
        all_results: Dict with reg_causal data
        rho: Which rho value to report
        baseline_key: Method to compare against
        method_names: Pretty names
        caption: Table caption
        label: LaTeX label

    Returns:
        LaTeX table string
    """
    if method_names is None:
        method_names = {
            "naive": "Naive",
            "liniv": "Linear IV",
            "sieveiv": "Sieve IV",
            "dfiv": "DFIV",
            "kiv": "Kernel-IV",
                    }

    if caption is None:
        caption = f"Statistical Significance Tests ($\\rho = {rho:.1f}$)"
    if label is None:
        label = f"tab:significance_rho{int(rho*10)}"

    reg_causal = all_results[rho]["reg_causal"]

    # Extract final regrets
    final_regrets = {}
    for key in reg_causal.keys():
        final_regrets[key] = [curve[-1] for curve in reg_causal[key]]

    baseline_regrets = final_regrets[baseline_key]

    # Start table
    latex = "\\begin{table}[htbp]\n"
    latex += "  \\centering\n"
    latex += f"  \\caption{{{caption}}}\n"
    latex += f"  \\label{{{label}}}\n"
    latex += "  \\begin{tabular}{lcccc}\n"
    latex += "    \\toprule\n"
    latex += "    Method & Mean Regret & 95\\% CI & $p$-value & Sig. \\\\\n"
    latex += "    \\midrule\n"

    # Data rows
    for key in ["naive", "liniv", "sieveiv", "dfiv", "kiv"]:
        if key not in final_regrets:
            continue

        regrets = final_regrets[key]
        mean_reg = np.mean(regrets)

        # 95% CI
        n = len(regrets)
        se = np.std(regrets, ddof=1) / np.sqrt(n)
        t_crit = scipy.stats.t.ppf(0.975, n - 1)
        ci_low = mean_reg - t_crit * se
        ci_high = mean_reg + t_crit * se

        # Paired t-test
        if key == baseline_key:
            p_str = "—"
            sig = "—"
        else:
            _, p_val = paired_ttest(regrets, baseline_regrets)
            if p_val < 0.001:
                p_str = "$<0.001$"
                sig = "***"
            elif p_val < 0.01:
                p_str = f"${p_val:.3f}$"
                sig = "**"
            elif p_val < 0.05:
                p_str = f"${p_val:.3f}$"
                sig = "*"
            else:
                p_str = f"${p_val:.3f}$"
                sig = ""

        latex += f"    {method_names[key]} & ${mean_reg:.0f}$ & $[{ci_low:.0f}, {ci_high:.0f}]$ & {p_str} & {sig} \\\\\n"

    # Footer
    latex += "    \\bottomrule\n"
    latex += "  \\end{tabular}\n"
    latex += "  \\vspace{2mm}\\\\\n"
    latex += "  {\\footnotesize Significance: *** $p<0.001$, ** $p<0.01$, * $p<0.05$}\n"
    latex += "\\end{table}\n"

    return latex


def generate_parameter_table(
    experiments: List[Dict],
    caption: str = "Experimental Parameters",
    label: str = "tab:parameters"
) -> str:
    """
    Generate LaTeX table of experimental parameters.

    Args:
        experiments: List of dicts with keys: name, T, n_runs, D_RFF, lambda1, lambda2, sigma_z, sigma_x
        caption: Table caption
        label: LaTeX label

    Returns:
        LaTeX table string
    """
    # Start table
    latex = "\\begin{table}[htbp]\n"
    latex += "  \\centering\n"
    latex += f"  \\caption{{{caption}}}\n"
    latex += f"  \\label{{{label}}}\n"
    latex += "  \\begin{tabular}{lcccccccc}\n"
    latex += "    \\toprule\n"
    latex += "    Experiment & $T$ & Runs & $D_{\\text{RFF}}$ & $\\lambda_1$ & $\\lambda_2$ & $\\sigma_z$ & $\\sigma_x$ \\\\\n"
    latex += "    \\midrule\n"

    # Data rows
    for exp in experiments:
        latex += f"    {exp['name']} & "
        latex += f"{exp.get('T', '—')} & "
        latex += f"{exp.get('n_runs', '—')} & "
        latex += f"{exp.get('D_RFF', '—')} & "
        latex += f"{exp.get('lambda1', '—')} & "
        latex += f"{exp.get('lambda2', '—')} & "
        latex += f"{exp.get('sigma_z', '—')} & "
        latex += f"{exp.get('sigma_x', '—')} \\\\\n"

    # Footer
    latex += "    \\bottomrule\n"
    latex += "  \\end{tabular}\n"
    latex += "\\end{table}\n"

    return latex


def generate_runtime_table(
    runtimes: Dict[str, float],
    method_names: Dict[str, str] = None,
    caption: str = "Computational Cost Comparison (Single Run)",
    label: str = "tab:runtime"
) -> str:
    """
    Generate LaTeX table of runtime comparison.

    Args:
        runtimes: Dict mapping method name -> runtime in seconds
        method_names: Pretty names
        caption: Table caption
        label: LaTeX label

    Returns:
        LaTeX table string
    """
    if method_names is None:
        method_names = {
            "naive": "Naive",
            "liniv": "Linear IV",
            "sieveiv": "Sieve IV",
            "dfiv": "DFIV",
            "kiv": "Kernel-IV",
                    }

    # Start table
    latex = "\\begin{table}[htbp]\n"
    latex += "  \\centering\n"
    latex += f"  \\caption{{{caption}}}\n"
    latex += f"  \\label{{{label}}}\n"
    latex += "  \\begin{tabular}{lcc}\n"
    latex += "    \\toprule\n"
    latex += "    Method & Time (s) & Relative \\\\\n"
    latex += "    \\midrule\n"

    # Find fastest method
    min_time = min(runtimes.values())

    # Data rows
    for key in ["naive", "liniv", "sieveiv", "dfiv", "kiv"]:
        if key not in runtimes:
            continue

        runtime = runtimes[key]
        relative = runtime / min_time

        latex += f"    {method_names[key]} & ${runtime:.1f}$ & ${relative:.2f}\\times$ \\\\\n"

    # Footer
    latex += "    \\bottomrule\n"
    latex += "  \\end{tabular}\n"
    latex += "\\end{table}\n"

    return latex


# -----------------------------------------------------------------------------
# Experiment 1: Synthetic Regression with Causal Evaluation
# -----------------------------------------------------------------------------

def _sincos_worker(rho, T, run_idx, seed):
    """Worker: single (rho, run) pair for sincos regression."""
    _worker_init()
    h_true = make_sincos_f()
    g_true = make_sincos_g()
    dz, dx = 1, 1
    x_eval = np.linspace(-1.0, 1.0, 200)

    rng_test = np.random.default_rng(777)
    n_test = 500
    Z_test = rng_test.normal(size=(n_test, 1))
    X_clean_test = np.array([g_true(Z_test[i, 0]) for i in range(n_test)]).reshape(-1, 1)
    u_test = rng_test.normal(size=n_test)
    X_obs_test = X_clean_test + 0.3 * u_test.reshape(-1, 1)
    Y_clean_test = np.array([h_true(X_clean_test[i, 0]) for i in range(n_test)])

    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.4
    lam1, lam2 = 0.5, 0.5
    method_names = ["naive", "liniv", "kiv", "sieve", "dfiv", "repriv", "cfiv"]

    eval_every = max(50, T // 50)
    steps = sorted(set(list(range(0, T, eval_every)) + [T - 1]))

    Z, X_obs, Y, X_clean = generate_sincos(T, rho=rho, sigma_eta=0.5, seed=seed + 1000 * run_idx)
    rng = np.random.default_rng(seed + 999 + run_idx)

    rff_z = RFF(dz, D_z, sigma_z, rng)
    rff_x = RFF(dx, D_x, sigma_x, rng)
    rff_xz = RFF(dx + dz, D_x, sigma_x, rng)

    naive = OnlineRidge(D_x, lam2)
    liniv = OnlineLinearIV(dz, dx, lam1, lam2)
    kiv = OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2)
    sieve = OnlineSieveIV(dz, dx, degree=4, lam1=lam1, lam2=lam2)
    dfiv = ProperDFIV(dz=dz, dx=dx, feature_dim=16, lam1=lam1, lam2=lam2,
                      lr_instrumental=3e-4, lr_treatment=3e-4)
    repriv = RepresentationIV(dz, dx, repr_dim=32, lam1=lam1, lam2=lam2, lr=3e-4)
    cfiv = ControlFunctionIV(dz, dx, lam1=lam1, lam2=lam2)

    smse = {k: np.zeros(len(steps)) for k in method_names}
    si = 0

    for t in range(T):
        xz = np.concatenate([X_obs[t], Z[t]])
        naive.update(rff_xz.phi(xz), Y[t])
        liniv.update(Z[t], X_obs[t], Y[t])
        kiv.update(Z[t], X_obs[t], Y[t])
        sieve.update(Z[t], X_obs[t], Y[t])
        dfiv.update(Z[t], X_obs[t], Y[t])
        repriv.update(Z[t], X_obs[t], Y[t])
        cfiv.update(Z[t], X_obs[t], Y[t])

        if t in steps:
            y_true_grid = np.array([h_true(xi) for xi in x_eval])
            pred_naive_struct = np.zeros(len(x_eval))
            z_mc = rng_test.normal(size=50)
            for ix, xi in enumerate(x_eval):
                vals = [naive.predict(rff_xz.phi(np.array([xi, z_mc[j]]))) for j in range(50)]
                pred_naive_struct[ix] = np.mean(vals)

            pred_liniv_struct = np.array([liniv.predict_y_from_x(np.array([xi])) for xi in x_eval])
            pred_kiv_struct = np.array([kiv.predict_y_from_x(np.array([xi])) for xi in x_eval])
            pred_sieve_struct = np.array([sieve.predict_y_from_x(np.array([xi])) for xi in x_eval])
            pred_dfiv_struct = np.array([dfiv.predict_y_from_x(np.array([xi])) for xi in x_eval])
            pred_repriv_struct = np.array([repriv.predict_y_from_x(np.array([xi])) for xi in x_eval])
            pred_cfiv_struct = np.array([cfiv.predict_y_from_x(np.array([xi])) for xi in x_eval])

            for key, pred in [("naive", pred_naive_struct), ("liniv", pred_liniv_struct),
                              ("kiv", pred_kiv_struct), ("sieve", pred_sieve_struct),
                              ("dfiv", pred_dfiv_struct), ("repriv", pred_repriv_struct),
                              ("cfiv", pred_cfiv_struct)]:
                smse[key][si] = np.mean((y_true_grid - pred) ** 2)
            si += 1

    # Final structural predictions for bias-variance decomposition
    y_true_grid = np.array([h_true(xi) for xi in x_eval])
    z_mc = rng_test.normal(size=50)
    pred_naive_final = np.zeros(len(x_eval))
    for ix, xi in enumerate(x_eval):
        pred_naive_final[ix] = np.mean([
            naive.predict(rff_xz.phi(np.array([xi, z_mc[j]]))) for j in range(50)])
    final_preds = {
        "naive": pred_naive_final,
        "liniv": np.array([liniv.predict_y_from_x(np.array([xi])) for xi in x_eval]),
        "kiv": np.array([kiv.predict_y_from_x(np.array([xi])) for xi in x_eval]),
        "sieve": np.array([sieve.predict_y_from_x(np.array([xi])) for xi in x_eval]),
        "dfiv": np.array([dfiv.predict_y_from_x(np.array([xi])) for xi in x_eval]),
        "repriv": np.array([repriv.predict_y_from_x(np.array([xi])) for xi in x_eval]),
        "cfiv": np.array([cfiv.predict_y_from_x(np.array([xi])) for xi in x_eval]),
    }

    result = {
        'rho': rho, 'run': run_idx,
        'structural_mse_ts': {k: smse[k].copy() for k in method_names},
        'final_struct_mse': {k: smse[k][-1] for k in method_names},
        'final_preds': {k: v.copy() for k, v in final_preds.items()},
        'y_true_grid': y_true_grid.copy(),
    }
    del dfiv, repriv
    cleanup_pytorch_resources()
    return result


def exp_sincos_regression(
    outdir: str,
    T: int = 2000,
    rhos: Tuple[float, ...] = (0.0, 0.6, 0.9),
    n_runs: int = 8,
    seed: int = 0,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict:
    """
    Sin/Cos DGP regression experiment with interventional evaluation.
    Evaluates structural MSE on x-grid (not tied to any Z).
    Parallelized across (rho, run) pairs.
    """
    ensure_dir(outdir)
    n_workers = max_workers or os.cpu_count()

    method_names = ["naive", "liniv", "kiv", "sieve", "dfiv", "repriv", "cfiv"]

    eval_every = max(50, T // 50)
    steps = sorted(set(list(range(0, T, eval_every)) + [T - 1]))

    # Build tasks
    tasks = [(rho, T, r, seed) for rho in rhos for r in range(n_runs)]
    heartbeat(f"  Dispatching {len(tasks)} SinCos tasks to {n_workers} workers...")

    worker_results = []
    _pool = pool if pool is not None else ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init)
    try:
        futures = {_pool.submit(_sincos_worker, *args): args for args in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            worker_results.append(fut.result())
            if i % 5 == 0 or i == len(tasks):
                heartbeat(f"  [{i}/{len(tasks)}] SinCos tasks done")
    finally:
        if pool is None:
            _pool.shutdown(wait=True)

    # Aggregate results
    structural_mse_ts = {k: [] for k in method_names}
    final_struct_mse = {k: [] for k in method_names}
    per_rho_final_mse = {rho: {k: [] for k in method_names} for rho in rhos}
    per_rho_final_preds = {rho: {k: [] for k in method_names} for rho in rhos}
    y_true_grid_sincos = None

    for res in sorted(worker_results, key=lambda r: (r['rho'], r['run'])):
        rho = res['rho']
        if y_true_grid_sincos is None:
            y_true_grid_sincos = res['y_true_grid']
        for k in method_names:
            structural_mse_ts[k].append(res['structural_mse_ts'][k])
            final_struct_mse[k].append(res['final_struct_mse'][k])
            per_rho_final_mse[rho][k].append(res['final_struct_mse'][k])
            if k in res.get('final_preds', {}):
                per_rho_final_preds[rho][k].append(res['final_preds'][k])

    # Save raw data for reproducibility
    x_steps = np.array([s + 1 for s in steps])
    save_dict = {"x_steps": x_steps}
    for k in method_names:
        save_dict[f"structural_mse_{k}"] = np.stack(structural_mse_ts[k])
    np.savez_compressed(os.path.join(outdir, "sincos_data.npz"), **save_dict)

    # ── Persist to experiment store ──────────────────────────────────────
    for rho in rhos:
        store_data = {}
        for k in method_names:
            store_data[f"final_mse_{k}"] = np.array(per_rho_final_mse[rho][k])
            mse_ts_runs = [res['structural_mse_ts'][k]
                           for res in worker_results
                           if abs(res['rho'] - rho) < 1e-6]
            if mse_ts_runs:
                store_data[f"mse_ts_{k}"] = np.stack(mse_ts_runs)
        store_data["x_steps"] = x_steps
        save_experiment(
            experiment="sincos_regression",
            config={"rho": rho, "T": T, "n_runs": n_runs, "seed": seed},
            data=store_data,
            metadata={"outdir": outdir},
        )

    # ── Significance testing (per ρ) ─────────────────────────────────────
    sincos_labels = {
        "naive": "Naive", "liniv": "Linear IV", "kiv": "Kernel-IV (RFF)",
        "sieve": "Sieve IV", "dfiv": "DFIV (NN)",
        "repriv": "Representation IV", "cfiv": "Control Function IV"
    }
    sincos_method_order = ["naive", "liniv", "sieve", "dfiv", "repriv", "cfiv", "kiv"]
    baseline_key = "kiv"

    sig_txt = "Statistical Significance Analysis — Sin/Cos Regression (Structural MSE)\n"
    sig_txt += "=" * 70 + "\n"

    sig_latex = "% Auto-generated LaTeX significance tables for Sin/Cos regression\n\n"

    for rho in rhos:
        mse_samples = per_rho_final_mse[rho]
        baseline_samples = mse_samples[baseline_key]

        sig_txt += f"\nEndogeneity ρ = {rho:.2f}\n\n"
        sig_txt += "=" * 70 + "\n"
        sig_txt += f"Statistical Significance vs {sincos_labels[baseline_key]}\n"
        sig_txt += "=" * 70 + "\n"
        sig_txt += f"{'Method':<20} {'Mean MSE':<15} {'95% CI':<22} {'p-value':<10} {'Sig':<5}\n"
        sig_txt += "-" * 70 + "\n"

        for key in sincos_method_order:
            if key not in mse_samples or len(mse_samples[key]) < 2:
                continue
            samples = mse_samples[key]
            mu = np.mean(samples)
            n = len(samples)
            se = np.std(samples, ddof=1) / np.sqrt(n)
            t_crit = scipy.stats.t.ppf(0.975, n - 1)
            ci_lo = mu - t_crit * se
            ci_hi = mu + t_crit * se

            if key == baseline_key:
                p_str, sig_str = "—", "—"
            else:
                _, p_val = paired_ttest(samples, baseline_samples)
                if np.isnan(p_val):
                    p_str, sig_str = "—", "—"
                else:
                    p_str = f"{p_val:.4f}"
                    if p_val < 0.001:
                        sig_str = "***"
                    elif p_val < 0.01:
                        sig_str = "**"
                    elif p_val < 0.05:
                        sig_str = "*"
                    else:
                        sig_str = ""

            sig_txt += f"{sincos_labels[key]:<20} {mu:<15.4f} [{ci_lo:.4f}, {ci_hi:.4f}]{'':>1} {p_str:<10} {sig_str:<5}\n"

        sig_txt += "-" * 70 + "\n"
        sig_txt += "Significance levels: *** p<0.001, ** p<0.01, * p<0.05\n"
        sig_txt += "=" * 70 + "\n"

        # LaTeX table for this ρ
        sig_latex += f"% Table: Sin/Cos Regression Significance (ρ = {rho:.2f})\n"
        sig_latex += "\\begin{table}[htbp]\n"
        sig_latex += "  \\centering\n"
        sig_latex += f"  \\caption{{Statistical Significance — Sin/Cos Regression ($\\rho = {rho:.2f}$)}}\n"
        sig_latex += f"  \\label{{tab:sincos_sig_rho{rho:.2f}}}\n"
        sig_latex += "  \\begin{tabular}{lcccc}\n"
        sig_latex += "    \\toprule\n"
        sig_latex += "    Method & Mean MSE & 95\\% CI & $p$-value & Sig. \\\\\n"
        sig_latex += "    \\midrule\n"

        for key in sincos_method_order:
            if key not in mse_samples or len(mse_samples[key]) < 2:
                continue
            samples = mse_samples[key]
            mu = np.mean(samples)
            n = len(samples)
            se = np.std(samples, ddof=1) / np.sqrt(n)
            t_crit = scipy.stats.t.ppf(0.975, n - 1)
            ci_lo = mu - t_crit * se
            ci_hi = mu + t_crit * se

            if key == baseline_key:
                p_str_l, sig_str_l = "---", "---"
            else:
                _, p_val = paired_ttest(samples, baseline_samples)
                if np.isnan(p_val):
                    p_str_l, sig_str_l = "---", "---"
                else:
                    p_str_l = f"${p_val:.3f}$"
                    if p_val < 0.001:
                        sig_str_l = "***"
                    elif p_val < 0.01:
                        sig_str_l = "**"
                    elif p_val < 0.05:
                        sig_str_l = "*"
                    else:
                        sig_str_l = ""

            sig_latex += f"    {sincos_labels[key]} & ${mu:.4f}$ & $[{ci_lo:.4f}, {ci_hi:.4f}]$ & {p_str_l} & {sig_str_l} \\\\\n"

        sig_latex += "    \\bottomrule\n"
        sig_latex += "  \\end{tabular}\n"
        sig_latex += "  \\vspace{2mm}\\\\\n"
        sig_latex += "  {\\footnotesize Significance: *** $p<0.001$, ** $p<0.01$, * $p<0.05$}\n"
        sig_latex += "\\end{table}\n\n"

    # Save significance files
    with open(os.path.join(outdir, "sincos_significance.txt"), "w") as f:
        f.write(sig_txt)
    with open(os.path.join(outdir, "sincos_significance.tex"), "w") as f:
        f.write(sig_latex)
    print(sig_txt)
    heartbeat(f"[OK] Saved Sin/Cos significance tables to {outdir}")

    # ── Dot-and-whisker: final MSE by method × ρ ──────────────────────────
    dw_spec = [
        ("naive",  "Naive",              "#d62728"),
        ("liniv",  "Linear IV",          "#ff7f0e"),
        ("dfiv",   "DFIV (NN)",          "#8c564b"),
        ("repriv", "Representation IV",  "#17becf"),
        ("kiv",    "Kernel-IV",          "#2ca02c"),
    ]
    dw_data = {}
    for key, _, _ in dw_spec:
        dw_data[key] = {}
        for rho in rhos:
            if key in per_rho_final_mse[rho] and len(per_rho_final_mse[rho][key]) > 0:
                dw_data[key][rho] = per_rho_final_mse[rho][key]
    plot_dotwhisker(
        data=dw_data,
        method_spec=dw_spec,
        rhos=list(rhos),
        ylabel="Final Structural MSE",
        title="Sin/Cos DGP — Final Structural MSE by Method and Endogeneity",
        outpath=os.path.join(outdir, "sincos_final_mse_dotwhisker.png"),
        log_y=False,
    )
    heartbeat(f"[OK] Saved Sin/Cos dot-and-whisker to {outdir}")

    # ── Bias-variance waterfall plots (per ρ) ─────────────────────────────
    bv_spec = [
        ("naive",  "Naive",              "#d62728"),
        ("liniv",  "Linear IV",          "#ff7f0e"),
        ("dfiv",   "DFIV (NN)",          "#8c564b"),
        ("repriv", "Representation IV",  "#17becf"),
        ("kiv",    "Kernel-IV",          "#2ca02c"),
    ]
    if y_true_grid_sincos is not None:
        for rho in rhos:
            preds_for_rho = per_rho_final_preds[rho]
            # Only plot if we have enough runs
            if any(len(v) >= 2 for v in preds_for_rho.values()):
                plot_bias_variance(
                    preds_by_method=preds_for_rho,
                    y_true=y_true_grid_sincos,
                    method_spec=bv_spec,
                    rho=rho,
                    title=f"Sin/Cos DGP — Bias²/Variance Decomposition (ρ={rho:.1f})",
                    outpath=os.path.join(outdir, f"sincos_bias_variance_rho{rho:.2f}.png"),
                )
        heartbeat(f"[OK] Saved Sin/Cos bias-variance plots to {outdir}")

    heartbeat(f"[OK] Saved Sin/Cos regression plots + data to {outdir}")
    return {
        'structural_mse': final_struct_mse,
        'per_rho_final_mse': per_rho_final_mse,
    }




# -----------------------------------------------------------------------------
# Experiment 2: Pricing Bandit with Endogeneity Sweep
# -----------------------------------------------------------------------------

def _bandit_worker(rho, T, run_idx, seed):
    """Worker: single (rho, run) pair for pricing bandit."""
    _worker_init()

    P_train = np.linspace(0.7, 2.2, 31)
    dz, dx = 1, 1
    D_z, D_x = 250, 200
    D_z_kiv, D_x_kiv = 75, 50
    sigma_z, sigma_x = 1.0, 1.0
    lam1, lam2 = 1.0, 1.0
    kiv_sigmas_z = [0.3, 0.6, 1.0, 1.8, 3.0]
    kiv_sigmas_x = [0.3, 0.6, 1.0, 1.8, 3.0]
    delta = 0.1
    method_keys = ["naive", "liniv", "sieveiv", "dfiv", "repriv", "cfiv", "kiv"]

    env = PricingEnvIV(rho, seed=seed + 1000 * run_idx)
    rng = np.random.default_rng(seed + 12345 + run_idx)
    rff_x = RFF(dx, D_x, sigma_x, rng)
    rff_z = RFF(dz, D_z, sigma_z, rng)
    rng_kiv = np.random.default_rng(seed + 77777 + run_idx)
    ms_rff_z = MultiScaleRFF(dz, D_z_kiv, kiv_sigmas_z, rng_kiv)
    ms_rff_x = MultiScaleRFF(dx, D_x_kiv, kiv_sigmas_x, rng_kiv)

    naive = OnlineRidge(D_x, lam2)
    liniv = OnlineLinearIV(dz, dx, lam1, lam2)
    sieveiv = OnlineSieveIV(dz, dx, degree=4, lam1=lam1, lam2=lam2)
    dfiv = ProperDFIV(dz=dz, dx=dx, feature_dim=16, lam1=lam1, lam2=lam2,
                      lr_instrumental=3e-4, lr_treatment=3e-4)
    repriv = RepresentationIV(dz, dx, repr_dim=32, lam1=lam1, lam2=lam2, lr=3e-4)
    cfiv = ControlFunctionIV(dz, dx, lam1=lam1, lam2=lam2)
    kiv = OnlineKIV_RFF(dz, ms_rff_z, ms_rff_x, lam1, lam2)

    cum_causal = {k: np.zeros(T) for k in method_keys}
    kiv_residual_ss = 0.0
    kiv_n_residuals = 0
    kiv_sigma_hat = 1.0

    def structural_x_clean(p, z_scalar):
        return p + env.gamma * env.g(z_scalar)

    def choose_price(model, model_type, z_arr, beta):
        z_scalar = float(z_arr[0])
        vals = []
        for p in P_train:
            x_cl = structural_x_clean(p, z_scalar)
            if model_type == "naive":
                phi = rff_x.phi(np.array([x_cl]))
                mu = model.predict(phi)
                s2 = model.var_proxy(phi)
            elif model_type == "liniv":
                mu = model.predict_y_from_x(np.array([x_cl]))
                s2 = model.var_proxy_from_x(np.array([x_cl]))
            elif model_type == "sieveiv":
                mu = model.predict_y_from_x(np.array([x_cl]))
                s2 = model.var_proxy_from_z(z_arr)
            elif model_type == "dfiv":
                mu = model.predict_y_from_x(np.array([x_cl]))
                s2 = model.var_proxy_from_z(z_arr)
            elif model_type == "repriv":
                mu = model.predict_y_from_x(np.array([x_cl]))
                s2 = 1.0
            elif model_type == "cfiv":
                mu = model.predict_y_from_x(np.array([x_cl]))
                s2 = 1.0
            else:  # kiv
                mu = model.predict_y_from_x(np.array([x_cl]))
                s2 = model.stage2.var_proxy(model.rff_x.phi(np.array([x_cl])))
            vals.append(mu + beta * math.sqrt(max(s2, 1e-12)))
        return P_train[int(np.argmax(vals))]

    mid_p = P_train[len(P_train) // 2]

    for t in range(T):
        z_now = env.rng.normal()
        z_array = np.array([z_now])
        log_t_delta = math.log((t + 2) / delta)
        sqrt_log_t = math.sqrt(max(log_t_delta, 1.0))

        betaN = 0.0  # Naive: greedy exploitation (no exploration bonus)
        if t > 10:
            L_phi = math.sqrt(2.0 / D_x_kiv)
            betaK = kiv.beta_t(t, delta=delta, sigma_eta=kiv_sigma_hat, L_phi=L_phi)
        else:
            betaK = 2.0 * sqrt_log_t

        pN = choose_price(naive, "naive", z_array, betaN) if t > 5 else mid_p
        pL = choose_price(liniv, "liniv", z_array, 0.0) if t > 5 else mid_p
        pS = choose_price(sieveiv, "sieveiv", z_array, 0.0) if t > 5 else mid_p
        pD = choose_price(dfiv, "dfiv", z_array, 0.0) if t > 5 else mid_p
        pR = choose_price(repriv, "repriv", z_array, 0.0) if t > 5 else mid_p
        pC = choose_price(cfiv, "cfiv", z_array, 0.0) if t > 5 else mid_p
        pK = choose_price(kiv, "kiv", z_array, betaK) if t > 5 else mid_p

        zN, xN, yN, _, f_cauN, _ = env.step(pN, z_now)
        zL, xL, yL, _, f_cauL, _ = env.step(pL, z_now)
        zS, xS, yS, _, f_cauS, _ = env.step(pS, z_now)
        zD, xD, yD, _, f_cauD, _ = env.step(pD, z_now)
        zR, xR, yR, _, f_cauR, _ = env.step(pR, z_now)
        zC, xC, yC, _, f_cauC, _ = env.step(pC, z_now)
        zK, xK, yK, _, f_cauK, _ = env.step(pK, z_now)

        x_clean_grid = P_train + env.gamma * env.g(z_now)
        f_star_z = np.max([env.f(xc) for xc in x_clean_grid])

        for key, r_cau in [("naive", f_star_z - f_cauN), ("liniv", f_star_z - f_cauL),
                           ("sieveiv", f_star_z - f_cauS), ("dfiv", f_star_z - f_cauD),
                           ("repriv", f_star_z - f_cauR), ("cfiv", f_star_z - f_cauC),
                           ("kiv", f_star_z - f_cauK)]:
            cum_causal[key][t] = r_cau + (cum_causal[key][t-1] if t > 0 else 0.0)

        naive.update(rff_x.phi(xN), yN)
        liniv.update(zL, xL, yL)
        sieveiv.update(zS, xS, yS)
        dfiv.update(zD, xD, float(yD))
        repriv.update(zR, xR, float(yR))
        cfiv.update(zC, xC, float(yC))

        if t > 5:
            y_pred_kiv = kiv.predict_y_from_x(xK)
            resid = float(yK) - y_pred_kiv
            kiv_residual_ss += resid ** 2
            kiv_n_residuals += 1
            kiv_sigma_hat = max(math.sqrt(kiv_residual_ss / kiv_n_residuals), 0.01)
        kiv.update(zK, xK, yK)

    # ── First-stage diagnostics: R² of KIV's stage-1 (Z → X) ──────────
    # Compute R² = 1 - SS_res / SS_tot for predicting X from Z
    # using KIV's first-stage model
    fs_ss_res, fs_ss_tot = 0.0, 0.0
    x_bar = 0.0
    n_fs = min(200, T)
    fs_z_samples = env.rng.normal(size=n_fs)
    fs_x_samples = []
    fs_x_pred = []
    for i in range(n_fs):
        z_i = fs_z_samples[i]
        x_cl_i = structural_x_clean(P_train[len(P_train)//2], z_i)
        fs_x_samples.append(x_cl_i)
        # KIV first stage: predict X from Z features
        phi_z_i = ms_rff_z.phi(np.array([z_i]))
        x_hat_i = kiv.stage1.predict(phi_z_i)
        fs_x_pred.append(x_hat_i)
    fs_x_samples = np.array(fs_x_samples)
    fs_x_pred = np.array(fs_x_pred)
    x_bar = np.mean(fs_x_samples)
    fs_ss_tot = np.sum((fs_x_samples - x_bar)**2)
    fs_ss_res = np.sum((fs_x_samples - fs_x_pred)**2)
    first_stage_r2 = 1.0 - fs_ss_res / max(fs_ss_tot, 1e-12)

    result = {
        'rho': rho, 'run': run_idx,
        'cum_causal': {k: cum_causal[k].copy() for k in method_keys},
        'first_stage_r2': first_stage_r2,
    }
    del dfiv, repriv
    cleanup_pytorch_resources()
    return result


def exp_pricing_bandit_sweep(
    outdir: str,
    T: int = 10000,
    rhos: Tuple[float, ...] = (0.0, 0.3, 0.6, 0.9),
    n_runs: int = 15,
    seed: int = 0,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict:
    """
    Pricing bandit experiment with endogeneity sweep.
    
    Validates Theorem 3: regret scales with √T plus γ-dependent term.
    """
    ensure_dir(outdir)
    
    # Price grids
    P_train = np.linspace(0.7, 2.2, 31)
    P_test = np.linspace(0.2, 2.8, 53)
    
    dz, dx = 1, 1
    D_z, D_x = 250, 200  # for naive/other baselines

    # Kernel-IV: right-sized feature dimension for 1D problem
    # Too many features → large d_eff → over-exploration via β_t
    # 50 features across 5 scales = 10 per scale — still 12.5x richer than Sieve IV's 4
    D_z_kiv, D_x_kiv = 75, 50

    sigma_z, sigma_x = 1.0, 1.0
    lam1, lam2 = 1.0, 1.0

    # Multi-scale bandwidths for Kernel-IV (mixture kernel)
    kiv_sigmas_z = [0.3, 0.6, 1.0, 1.8, 3.0]
    kiv_sigmas_x = [0.3, 0.6, 1.0, 1.8, 3.0]

    # Exploration parameters
    delta = 0.1  # Confidence parameter (10% failure probability)

    # All baselines (including Naive): greedy exploitation, no UCB exploration.
    # Only Kernel-IV uses calibrated UCB via kiv.beta_t().
    # This is fair: Naive's advantage was always exploitation accuracy,
    # and now IV methods don't pay an exploration penalty either.

    method_keys = ["naive", "liniv", "sieveiv", "dfiv", "repriv", "cfiv", "kiv"]
    all_results = {}
    final_regrets = {k: [] for k in method_keys}
    runtimes = {k: [] for k in method_keys}

    n_workers = max_workers or os.cpu_count()

    # Build task list: all (rho, run) pairs
    tasks = [(rho, T, r, seed) for rho in rhos for r in range(n_runs)]
    heartbeat(f"  Dispatching {len(tasks)} Bandit tasks to {n_workers} workers...")

    worker_results = []
    _pool = pool if pool is not None else ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init)
    try:
        futures = {_pool.submit(_bandit_worker, *args): args for args in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            worker_results.append(fut.result())
            if i % 5 == 0 or i == len(tasks):
                heartbeat(f"  [{i}/{len(tasks)}] Bandit tasks done")
    finally:
        if pool is None:
            _pool.shutdown(wait=True)

    # Aggregate results by rho
    for rho in rhos:
        rho_results = sorted(
            [r for r in worker_results if r['rho'] == rho],
            key=lambda r: r['run'])
        reg_causal = {k: [] for k in method_keys}
        for res in rho_results:
            for key in method_keys:
                reg_causal[key].append(res['cum_causal'][key])

        final_regrets_samples = {}
        for key in method_keys:
            samples = [rc[-1] for rc in reg_causal[key]]
            final_regrets_samples[key] = samples
            final_regrets[key].append(np.mean(samples))

        # Collect first-stage R² values across runs
        fs_r2_samples = [r.get('first_stage_r2', np.nan) for r in rho_results]

        all_results[rho] = {
            "reg_causal": reg_causal,
            "final_regrets_samples": final_regrets_samples,
            "first_stage_r2": fs_r2_samples,
            "runtimes": {},
        }

        # Print statistical significance table for this rho
        sig_table = significance_table(reg_causal, baseline_key="kiv")
        print(f"\n{'='*70}")
        print(f"Endogeneity ρ = {rho:.2f}")
        print(sig_table)
        
    # Save raw bandit data for reproducibility
    bandit_save = {"rhos": np.array(list(rhos)), "T": np.array(T), "n_runs": np.array(n_runs)}
    for rho in rhos:
        for key in method_keys:
            arr = np.stack(all_results[rho]["reg_causal"][key], axis=0)
            bandit_save[f"rho{rho:.2f}_{key}"] = arr
    np.savez_compressed(os.path.join(outdir, "bandit_data.npz"), **bandit_save)
    heartbeat(f"[OK] Saved bandit raw data to {outdir}/bandit_data.npz")

    # ── Persist to experiment store ──────────────────────────────────────
    for rho in rhos:
        store_data = {}
        for key in method_keys:
            store_data[f"regret_{key}"] = np.stack(
                all_results[rho]["reg_causal"][key], axis=0)
        if "final_regrets_samples" in all_results[rho]:
            for key, samples in all_results[rho]["final_regrets_samples"].items():
                store_data[f"final_regret_{key}"] = np.array(samples)
        save_experiment(
            experiment="bandit_endogeneity",
            config={"rho": rho, "T": T, "n_runs": n_runs, "seed": seed},
            data=store_data,
            metadata={"outdir": outdir},
        )

    # Save significance tables to text file
    with open(os.path.join(outdir, "statistical_significance.txt"), "w") as f:
        f.write("Statistical Significance Analysis\n")
        f.write("=" * 70 + "\n\n")
        for rho in rhos:
            f.write(f"\nEndogeneity ρ = {rho:.2f}\n")
            f.write(significance_table(all_results[rho]["reg_causal"], baseline_key="kiv"))
            f.write("\n")

    # Generate LaTeX tables for paper
    with open(os.path.join(outdir, "latex_tables.tex"), "w") as f:
        f.write("% Auto-generated LaTeX tables for paper\n")
        f.write("% Copy these into your manuscript\n\n")

        # Main results table
        f.write("% Table 1: Summary Results\n")
        latex_results = generate_latex_results_table(
            all_results, rhos,
            caption="Final Cumulative Regret by Method and Endogeneity Strength",
            label="tab:bandit_results"
        )
        f.write(latex_results)
        f.write("\n\n")

        # Significance table for highest endogeneity
        f.write("% Table 2: Statistical Significance (highest ρ)\n")
        max_rho = max(rhos)
        latex_sig = generate_latex_significance_table(
            all_results, max_rho,
            caption=f"Statistical Significance Tests ($\\rho = {max_rho:.1f}$)",
            label="tab:bandit_significance"
        )
        f.write(latex_sig)
        f.write("\n\n")

        # Runtime comparison table (skip if no timing data available)
        last_rho = list(rhos)[-1]
        if all_results[last_rho]["runtimes"]:
            f.write("% Table 3: Computational Cost\n")
            latex_runtime = generate_runtime_table(
                all_results[last_rho]["runtimes"],
                caption=f"Per-Step Computational Cost ($\\rho = {last_rho:.1f}$, T={T})",
                label="tab:bandit_runtime"
            )
            f.write(latex_runtime)
            f.write("\n")

    # ── Dot-and-whisker: final regret by method × ρ ────────────────────
    dw_spec = [
        ("naive",  "Naive",              "C0"),
        ("liniv",  "Linear IV (2SLS)",   "C1"),
        ("dfiv",   "DFIV (NN)",          "C4"),
        ("repriv", "Representation IV",  "C5"),
        ("kiv",    "Kernel-IV",          "C2"),
    ]
    dw_data = {}
    for key, _, _ in dw_spec:
        dw_data[key] = {}
        for rho in rhos:
            if key in all_results[rho]["final_regrets_samples"]:
                dw_data[key][rho] = all_results[rho]["final_regrets_samples"][key]
    plot_dotwhisker(
        data=dw_data,
        method_spec=dw_spec,
        rhos=list(rhos),
        ylabel=f"Final Cumulative Regret (T={T})",
        title="Pricing Bandit — Final Regret by Method and Endogeneity",
        outpath=os.path.join(outdir, "bandit_final_regret_dotwhisker.png"),
        log_y=True,
    )
    heartbeat(f"[OK] Saved bandit dot-and-whisker to {outdir}")

    # ── Multi-horizon regret dot-whisker (T=1k, 3k, 5k, 10k) ─────────
    horizons = [h for h in [1000, 3000, 5000, 10000] if h <= T]
    if len(horizons) > 1:
        n_horiz = len(horizons)
        n_meth = len(dw_spec)
        fig, axes = plt.subplots(1, n_horiz, figsize=(5 * n_horiz, 6), sharey=True)
        if n_horiz == 1:
            axes = [axes]

        palette = ["#4A90D9", "#6ABF69", "#E8963E", "#D94A4A"]
        mkrs = ["o", "^", "s", "D"]
        rho_colors = {r: palette[i % len(palette)] for i, r in enumerate(rhos)}
        rho_markers = {r: mkrs[i % len(mkrs)] for i, r in enumerate(rhos)}

        x_centers = np.arange(n_meth)
        group_width = 0.7
        dot_spacing = group_width / max(len(rhos), 1)

        for hi, h in enumerate(horizons):
            ax = axes[hi]
            t_idx = h - 1  # 0-indexed

            for ri, rho in enumerate(rhos):
                x_offset = (ri - (len(rhos) - 1) / 2) * dot_spacing
                means, cis = [], []

                for key, label, _ in dw_spec:
                    if rho not in all_results or key not in all_results[rho]["reg_causal"]:
                        means.append(np.nan)
                        cis.append(0)
                        continue
                    trajs = all_results[rho]["reg_causal"][key]
                    samples = [traj[t_idx] for traj in trajs if len(traj) > t_idx]
                    if len(samples) < 2:
                        means.append(np.mean(samples) if samples else np.nan)
                        cis.append(0)
                        continue
                    mu = np.mean(samples)
                    se = np.std(samples, ddof=1) / np.sqrt(len(samples))
                    t_crit = scipy.stats.t.ppf(0.975, len(samples) - 1)
                    means.append(mu)
                    cis.append(t_crit * se)

                xs = x_centers + x_offset
                ax.errorbar(xs, means, yerr=cis,
                            fmt=rho_markers[rho], markersize=7, capsize=3,
                            linewidth=0, elinewidth=1.3, color=rho_colors[rho],
                            label=f"ρ = {rho:.1f}" if hi == 0 else None, zorder=3)

            ax.set_xticks(x_centers)
            ax.set_xticklabels([label for _, label, _ in dw_spec],
                               fontsize=9, rotation=25, ha="right")
            ax.set_title(f"T = {h:,}", fontsize=11, fontweight="bold")
            ax.set_yscale("log")
            ax.grid(True, alpha=0.3, axis="y", which="both")
            # Shade Kernel-IV column
            ax.axvspan(x_centers[-1] - 0.4, x_centers[-1] + 0.4,
                       alpha=0.08, color="green", zorder=0)

        axes[0].set_ylabel("Cumulative Causal Regret", fontsize=12)
        axes[0].legend(fontsize=9, title="Endogeneity", title_fontsize=9)
        fig.suptitle("Pricing Bandit — Regret at Multiple Horizons",
                     fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout()
        out_mh = os.path.join(outdir, "bandit_regret_multi_horizon_dotwhisker.png")
        fig.savefig(out_mh, dpi=200, bbox_inches="tight")
        plt.close(fig)
        heartbeat(f"[OK] Saved multi-horizon dot-and-whisker to {out_mh}")

    # ── Diagnostics Panel 1: First-stage R² vs ρ ──────────────────────────
    fig_fs, ax_fs = plt.subplots(figsize=(6, 4))
    rho_list = sorted(all_results.keys())
    r2_means, r2_cis = [], []
    for rho in rho_list:
        r2s = np.array(all_results[rho].get("first_stage_r2", []))
        r2s = r2s[np.isfinite(r2s)]
        if len(r2s) >= 2:
            mu = np.mean(r2s)
            se = np.std(r2s, ddof=1) / np.sqrt(len(r2s))
            ci = scipy.stats.t.ppf(0.975, len(r2s) - 1) * se
        else:
            mu = np.mean(r2s) if len(r2s) else np.nan
            ci = 0.0
        r2_means.append(mu)
        r2_cis.append(ci)
    ax_fs.errorbar(rho_list, r2_means, yerr=r2_cis, fmt='o-', capsize=4,
                   color='#2ca02c', linewidth=2, markersize=8)
    ax_fs.set_xlabel(r"Endogeneity ($\rho$)", fontsize=12)
    ax_fs.set_ylabel("First-stage $R^2$ (KIV: $Z \\to X$)", fontsize=12)
    ax_fs.set_title("Instrument Relevance Diagnostic", fontsize=13, fontweight='bold')
    ax_fs.set_ylim(-0.05, 1.05)
    ax_fs.axhline(0.1, color='red', linestyle='--', alpha=0.5, label='Weak IV threshold')
    ax_fs.legend(fontsize=9)
    ax_fs.grid(True, alpha=0.25)
    fig_fs.tight_layout()
    fig_fs.savefig(os.path.join(outdir, "bandit_first_stage_r2.png"),
                   dpi=200, bbox_inches="tight")
    plt.close(fig_fs)
    heartbeat(f"[OK] Saved first-stage R² diagnostic to {outdir}")

    # ── Diagnostics Panel 2: Does confounding shift the optimal price? ──
    env_diag = PricingEnvIV(rho=0.0, seed=seed)
    P_diag = np.linspace(0.7, 2.2, 101)
    z_diag_vals = [0.0, 0.5, -0.5]
    n_mc_diag = 3000

    fig_as, axes_as = plt.subplots(1, len(z_diag_vals), figsize=(5 * len(z_diag_vals), 4.5),
                                    sharey=True)
    if len(z_diag_vals) == 1:
        axes_as = [axes_as]
    rho_colors_as = {0.0: "#4A90D9", 0.3: "#6ABF69", 0.6: "#E8963E", 0.9: "#D94A4A"}

    for zi, z_val in enumerate(z_diag_vals):
        ax = axes_as[zi]
        # Causal surface (same for all rho)
        causal = np.array([env_diag.f(p + env_diag.gamma * env_diag.g(z_val))
                           for p in P_diag])
        ax.plot(P_diag, causal, 'k-', linewidth=2.5, label='$h(p + \\gamma g(z))$ (causal)',
                zorder=5)
        p_star = P_diag[np.argmax(causal)]
        ax.axvline(p_star, color='black', linestyle=':', alpha=0.4, linewidth=1)

        # Observational surface per ρ (what Naive learns)
        for rho in rho_list:
            rng_mc = np.random.default_rng(42 + int(rho * 1000))
            obs_means = np.zeros(len(P_diag))
            for pi, p in enumerate(P_diag):
                x_cl = p + env_diag.gamma * env_diag.g(z_val)
                us = rng_mc.normal(size=n_mc_diag)
                vs = rng_mc.normal(size=n_mc_diag)
                sigma_e, sigma_n = env_diag.sigma_eps, env_diag.sigma_eta
                epsilons = sigma_e * us
                etas = sigma_n * (rho * us + math.sqrt(max(1 - rho**2, 0)) * vs)
                ys = np.array([env_diag.f(x_cl + epsilons[j]) + etas[j]
                               for j in range(n_mc_diag)])
                obs_means[pi] = np.mean(ys)
            p_obs = P_diag[np.argmax(obs_means)]
            ax.plot(P_diag, obs_means, color=rho_colors_as.get(rho, '#999'),
                    linewidth=1.5, linestyle='--',
                    label=f'$\\rho={rho:.1f}$: $p^*_{{obs}}={p_obs:.2f}$')
            ax.axvline(p_obs, color=rho_colors_as.get(rho, '#999'),
                       linestyle=':', alpha=0.3, linewidth=1)

        ax.set_xlabel("Price $p$", fontsize=11)
        ax.set_title(f"$z = {z_val:.1f}$", fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.2)
        if zi == 0:
            ax.set_ylabel("$E[Y]$", fontsize=11)
        ax.legend(fontsize=7.5, loc='best')

    fig_as.suptitle("Does Confounding Shift the Optimal Price?",
                    fontsize=13, fontweight='bold', y=1.02)
    fig_as.tight_layout()
    fig_as.savefig(os.path.join(outdir, "bandit_argmax_shift.png"),
                   dpi=200, bbox_inches="tight")
    plt.close(fig_as)
    heartbeat(f"[OK] Saved argmax-shift diagnostic to {outdir}")

    heartbeat(f"[OK] Saved bandit plots and LaTeX tables to {outdir}")
    return all_results


# -----------------------------------------------------------------------------
# Experiment 7: RKHS DGP Regression (random kernel functions)
# -----------------------------------------------------------------------------

def _rkhs_worker(ls, rho, T, run_idx, seed, p_support, q_support):
    """Worker: single (lengthscale, rho, run) pair for RKHS regression."""
    _worker_init()

    dz, dx = 1, 1
    x_eval = np.linspace(-1.5, 1.5, 200)
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.4
    lam1, lam2 = 0.5, 0.5
    method_names = ["naive", "liniv", "kiv", "dfiv", "repriv"]

    eval_every = max(50, T // 50)
    steps = sorted(set(list(range(0, T, eval_every)) + [T - 1]))

    # Generate RKHS functions (deterministic from seed + config)
    func_seed = seed + int(ls * 1000) + int(rho * 100)
    h_func, h_norm, h_supp = make_rkhs_f(
        p=p_support, lengthscale=ls, domain=(-2.0, 2.0), seed=func_seed)
    g_func, g_supp = make_rkhs_g(
        q=q_support, lengthscale=ls * 1.2, domain=(-3.0, 3.0),
        seed=func_seed + 1)

    y_true_grid = np.array([h_func(xi) for xi in x_eval])

    # Test set for observational eval
    rng_test = np.random.default_rng(777)
    n_test = 500

    Z, X_obs, Y, X_clean = generate_rkhs(
        T, h_func, g_func, rho=rho, sigma_eta=0.5,
        seed=seed + 1000 * run_idx)

    rng = np.random.default_rng(seed + 999 + run_idx)
    rff_z = RFF(dz, D_z, sigma_z, rng)
    rff_x = RFF(dx, D_x, sigma_x, rng)
    rff_xz = RFF(dx + dz, D_x, sigma_x, rng)

    naive = OnlineRidge(D_x, lam2)
    liniv = OnlineLinearIV(dz, dx, lam1, lam2)
    kiv = OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2)
    dfiv = ProperDFIV(dz=dz, dx=dx, feature_dim=16,
                      lam1=lam1, lam2=lam2,
                      lr_instrumental=3e-4, lr_treatment=3e-4)
    repriv = RepresentationIV(dz, dx, repr_dim=32,
                              lam1=lam1, lam2=lam2, lr=3e-4)

    smse = {k: np.zeros(len(steps)) for k in method_names}
    si = 0

    for t in range(T):
        xz = np.concatenate([X_obs[t], Z[t]])
        naive.update(rff_xz.phi(xz), Y[t])
        liniv.update(Z[t], X_obs[t], Y[t])
        kiv.update(Z[t], X_obs[t], Y[t])
        dfiv.update(Z[t], X_obs[t], Y[t])
        repriv.update(Z[t], X_obs[t], Y[t])

        if t in steps:
            # Structural MSE on interventional x-grid
            z_mc = rng_test.normal(size=50)
            pred_naive_s = np.zeros(len(x_eval))
            for ix, xi in enumerate(x_eval):
                vals = [naive.predict(
                    rff_xz.phi(np.array([xi, z_mc[j]])))
                    for j in range(50)]
                pred_naive_s[ix] = np.mean(vals)

            pred_liniv_s = np.array(
                [liniv.predict_y_from_x(np.array([xi]))
                 for xi in x_eval])
            pred_kiv_s = np.array(
                [kiv.predict_y_from_x(np.array([xi]))
                 for xi in x_eval])
            pred_dfiv_s = np.array(
                [dfiv.predict_y_from_x(np.array([xi]))
                 for xi in x_eval])
            pred_repriv_s = np.array(
                [repriv.predict_y_from_x(np.array([xi]))
                 for xi in x_eval])

            for key, pred in [
                ("naive", pred_naive_s),
                ("liniv", pred_liniv_s),
                ("kiv", pred_kiv_s),
                ("dfiv", pred_dfiv_s),
                ("repriv", pred_repriv_s),
            ]:
                smse[key][si] = np.mean((y_true_grid - pred) ** 2)
            si += 1

    # Final structural predictions for bias-variance data
    final_preds = {}
    pred_k = np.array([kiv.predict_y_from_x(np.array([xi])) for xi in x_eval])
    pred_l = np.array([liniv.predict_y_from_x(np.array([xi])) for xi in x_eval])
    pred_d = np.array([dfiv.predict_y_from_x(np.array([xi])) for xi in x_eval])
    pred_r = np.array([repriv.predict_y_from_x(np.array([xi])) for xi in x_eval])
    z_mc = rng_test.normal(size=50)
    pred_n = np.zeros(len(x_eval))
    for ix, xi in enumerate(x_eval):
        pred_n[ix] = np.mean([
            naive.predict(rff_xz.phi(np.array([xi, z_mc[j]])))
            for j in range(50)])
    final_preds = {"naive": pred_n, "liniv": pred_l, "kiv": pred_k,
                   "dfiv": pred_d, "repriv": pred_r}

    result = {
        'ls': ls, 'rho': rho, 'run': run_idx,
        'h_rkhs_norm': h_norm,
        'structural_mse_ts': {k: smse[k].copy() for k in method_names},
        'final_struct_mse': {k: float(smse[k][-1]) for k in method_names},
        'final_preds': {k: v.copy() for k, v in final_preds.items()},
        'y_true_grid': y_true_grid.copy(),
    }
    del dfiv, repriv
    cleanup_pytorch_resources()
    return result


def exp_rkhs_regression(
    outdir: str,
    T: int = 2000,
    rhos: Tuple[float, ...] = (0.0, 0.6, 0.9),
    lengthscales: Tuple[float, ...] = (0.3, 0.6, 1.0),
    p_support: int = 12,
    q_support: int = 12,
    n_runs: int = 8,
    seed: int = 0,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict:
    """
    RKHS DGP regression experiment.

    Structural function h(x) and first-stage g(z) are *random* RKHS functions
    (kernel combination in an SE-RKHS), so h ∈ H_k by construction with a
    known, analytically computable RKHS norm ‖h‖_Hk.

    Sweeps over endogeneity (ρ) and kernel lengthscale (l).
    Same 7 methods and evaluation protocol as exp_sincos_regression.
    """
    ensure_dir(outdir)
    dz, dx = 1, 1

    # Interventional evaluation grid
    x_eval = np.linspace(-1.5, 1.5, 200)

    # RFF params (same as sincos for fair comparison)
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.4
    lam1, lam2 = 0.5, 0.5

    method_names = ["naive", "liniv", "kiv", "dfiv", "repriv"]
    colors = {"naive": "C0", "liniv": "C1", "kiv": "C2",
              "dfiv": "C4", "repriv": "C5"}
    labels = {"naive": "Naive", "liniv": "Linear IV",
              "kiv": "Kernel-IV (RFF)",
              "dfiv": "DFIV (NN)", "repriv": "Representation IV"}

    eval_every = max(50, T // 50)
    steps = sorted(set(list(range(0, T, eval_every)) + [T - 1]))

    all_results: Dict = {}
    per_config_final_mse: Dict[str, Dict[str, list]] = {}
    n_workers = max_workers or os.cpu_count()

    # Build task list: all (ls, rho, run) triples
    tasks = [(ls, rho, T, r, seed, p_support, q_support)
             for ls in lengthscales for rho in rhos for r in range(n_runs)]
    heartbeat(f"  Dispatching {len(tasks)} RKHS tasks to {n_workers} workers...")

    worker_results = []
    _pool = pool if pool is not None else ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init)
    try:
        futures = {_pool.submit(_rkhs_worker, *args): args for args in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            worker_results.append(fut.result())
            if i % 5 == 0 or i == len(tasks):
                heartbeat(f"  [{i}/{len(tasks)}] RKHS tasks done")
    finally:
        if pool is None:
            _pool.shutdown(wait=True)

    # Aggregate results by (lengthscale, rho) config
    for ls in lengthscales:
        for rho in rhos:
            config_key = f"l{ls:.2f}_rho{rho:.2f}"
            config_results = sorted(
                [r for r in worker_results if r['ls'] == ls and r['rho'] == rho],
                key=lambda r: r['run'])

            structural_mse_ts = {k: [] for k in method_names}
            final_struct_mse = {k: [] for k in method_names}

            h_norm = config_results[0]['h_rkhs_norm'] if config_results else 0.0

            for res in config_results:
                for k in method_names:
                    structural_mse_ts[k].append(res['structural_mse_ts'][k])
                    final_struct_mse[k].append(res['final_struct_mse'][k])

            all_results[config_key] = {
                "lengthscale": ls,
                "rho": rho,
                "h_rkhs_norm": h_norm,
                "structural_mse_ts": {k: list(v) for k, v in structural_mse_ts.items()},
                "final_struct_mse": {k: list(v) for k, v in final_struct_mse.items()},
                "final_preds": {k: [r['final_preds'][k] for r in config_results] for k in method_names},
                "y_true_grid": config_results[0]['y_true_grid'] if config_results else None,
            }
            per_config_final_mse[config_key] = {
                k: list(v) for k, v in final_struct_mse.items()
            }

    # ── Save raw data for reproducibility ──
    save_dict = {}
    for cfg_key, cfg_data in all_results.items():
        save_dict[f"{cfg_key}_lengthscale"] = np.array(cfg_data["lengthscale"])
        save_dict[f"{cfg_key}_rho"] = np.array(cfg_data["rho"])
        save_dict[f"{cfg_key}_h_norm"] = np.array(cfg_data["h_rkhs_norm"])
        for k in method_names:
            save_dict[f"{cfg_key}_{k}_mse_ts"] = np.stack(
                cfg_data["structural_mse_ts"][k])
            save_dict[f"{cfg_key}_{k}_final_mse"] = np.array(
                cfg_data["final_struct_mse"][k])
    np.savez_compressed(os.path.join(outdir, "rkhs_data.npz"), **save_dict)

    # ── Persist to experiment store ──────────────────────────────────────
    for ls in lengthscales:
        for rho in rhos:
            cfg_key = f"l{ls:.2f}_rho{rho:.2f}"
            cfg_data = all_results.get(cfg_key)
            if cfg_data is None:
                continue
            store_data = {
                "h_rkhs_norm": cfg_data["h_rkhs_norm"],
            }
            for k in method_names:
                store_data[f"mse_ts_{k}"] = np.stack(cfg_data["structural_mse_ts"][k])
                store_data[f"final_mse_{k}"] = np.array(cfg_data["final_struct_mse"][k])
            save_experiment(
                experiment="rkhs_regression",
                config={"ls": ls, "rho": rho, "T": T, "n_runs": n_runs, "seed": seed},
                data=store_data,
                metadata={"outdir": outdir, "p_support": p_support,
                          "q_support": q_support},
            )

    # ── Compact summary figures ─────────────────────────────────────────
    dw_spec = [
        ("naive",  "Naive",              "C0"),
        ("liniv",  "Linear IV",          "C1"),
        ("dfiv",   "DFIV (NN)",          "C4"),
        ("repriv", "Representation IV",  "C5"),
        ("kiv",    "Kernel-IV",          "C2"),
    ]
    plot_rkhs_compact(
        all_results=all_results,
        method_spec=dw_spec,
        lengthscales=list(lengthscales),
        rhos=list(rhos),
        outdir=outdir,
    )
    heartbeat(f"[OK] Saved compact RKHS figures to {outdir}")

    # ── Compact bias²/variance dual heatmap ────────────────────────────
    bv_spec = [
        ("naive",  "Naive",              "#d62728"),
        ("liniv",  "Linear IV",          "#ff7f0e"),
        ("dfiv",   "DFIV (NN)",          "#8c564b"),
        ("repriv", "Representation IV",  "#17becf"),
        ("kiv",    "Kernel-IV",          "#2ca02c"),
    ]
    plot_rkhs_biasvar_heatmap(
        all_results=all_results,
        method_spec=bv_spec,
        lengthscales=list(lengthscales),
        rhos=list(rhos),
        outdir=outdir,
    )
    heartbeat(f"[OK] Saved compact bias-variance heatmap to {outdir}")

    # ── 3×3 small-multiples structural curves ────────────────────────
    plot_rkhs_curves_smallmultiples(
        all_results=all_results,
        method_spec=dw_spec,
        lengthscales=list(lengthscales),
        rhos=list(rhos),
        outdir=outdir,
    )
    heartbeat(f"[OK] Saved structural curves small-multiples to {outdir}")

    # ── Significance testing (per config: lengthscale × ρ) ──
    rkhs_labels = labels  # reuse
    rkhs_method_order = ["naive", "liniv", "dfiv", "repriv", "kiv"]
    baseline_key = "kiv"

    sig_txt = "Statistical Significance — RKHS DGP Regression (Structural MSE)\n"
    sig_txt += "=" * 75 + "\n"

    sig_latex = "% Auto-generated LaTeX significance tables for RKHS DGP regression\n\n"

    for ls in lengthscales:
        for rho in rhos:
            cfg = f"l{ls:.2f}_rho{rho:.2f}"
            mse_samples = per_config_final_mse[cfg]
            baseline_samples = mse_samples[baseline_key]

            sig_txt += f"\nLengthscale l = {ls:.2f}, Endogeneity ρ = {rho:.2f}\n"
            sig_txt += "=" * 75 + "\n"
            sig_txt += f"Statistical Significance vs {rkhs_labels[baseline_key]}\n"
            sig_txt += "-" * 75 + "\n"
            sig_txt += f"{'Method':<22} {'Mean MSE':<15} {'95% CI':<24} {'p-value':<10} {'Sig':<5}\n"
            sig_txt += "-" * 75 + "\n"

            for key in rkhs_method_order:
                if key not in mse_samples or len(mse_samples[key]) < 2:
                    continue
                samples = mse_samples[key]
                mu = np.mean(samples)
                n = len(samples)
                se = np.std(samples, ddof=1) / np.sqrt(n)
                t_crit = scipy.stats.t.ppf(0.975, n - 1)
                ci_lo = mu - t_crit * se
                ci_hi = mu + t_crit * se

                if key == baseline_key:
                    p_str, sig_str = "—", "—"
                else:
                    _, p_val = paired_ttest(samples, baseline_samples)
                    if np.isnan(p_val):
                        p_str, sig_str = "—", "—"
                    else:
                        p_str = f"{p_val:.4f}"
                        if p_val < 0.001:
                            sig_str = "***"
                        elif p_val < 0.01:
                            sig_str = "**"
                        elif p_val < 0.05:
                            sig_str = "*"
                        else:
                            sig_str = ""

                sig_txt += (f"{rkhs_labels[key]:<22} {mu:<15.4f} "
                            f"[{ci_lo:.4f}, {ci_hi:.4f}]{'':>1} "
                            f"{p_str:<10} {sig_str:<5}\n")

            sig_txt += "-" * 75 + "\n"
            sig_txt += "Significance: *** p<0.001, ** p<0.01, * p<0.05\n"
            sig_txt += "=" * 75 + "\n"

            # LaTeX table
            sig_latex += f"% Table: RKHS Regression Significance (l={ls:.2f}, ρ={rho:.2f})\n"
            sig_latex += "\\begin{table}[htbp]\n"
            sig_latex += "  \\centering\n"
            sig_latex += (f"  \\caption{{Statistical Significance — RKHS DGP "
                          f"($l = {ls:.2f}$, $\\rho = {rho:.2f}$)}}\n")
            sig_latex += f"  \\label{{tab:rkhs_sig_l{ls:.2f}_rho{rho:.2f}}}\n"
            sig_latex += "  \\begin{tabular}{lcccc}\n"
            sig_latex += "    \\toprule\n"
            sig_latex += "    Method & Mean MSE & 95\\% CI & $p$-value & Sig. \\\\\n"
            sig_latex += "    \\midrule\n"

            for key in rkhs_method_order:
                if key not in mse_samples or len(mse_samples[key]) < 2:
                    continue
                samples = mse_samples[key]
                mu = np.mean(samples)
                n = len(samples)
                se = np.std(samples, ddof=1) / np.sqrt(n)
                t_crit = scipy.stats.t.ppf(0.975, n - 1)
                ci_lo = mu - t_crit * se
                ci_hi = mu + t_crit * se

                if key == baseline_key:
                    p_str_l, sig_str_l = "---", "---"
                else:
                    _, p_val = paired_ttest(samples, baseline_samples)
                    if np.isnan(p_val):
                        p_str_l, sig_str_l = "---", "---"
                    else:
                        p_str_l = f"${p_val:.3f}$"
                        if p_val < 0.001:
                            sig_str_l = "***"
                        elif p_val < 0.01:
                            sig_str_l = "**"
                        elif p_val < 0.05:
                            sig_str_l = "*"
                        else:
                            sig_str_l = ""

                sig_latex += (f"    {rkhs_labels[key]} & ${mu:.4f}$ & "
                              f"$[{ci_lo:.4f}, {ci_hi:.4f}]$ & "
                              f"{p_str_l} & {sig_str_l} \\\\\n")

            sig_latex += "    \\bottomrule\n"
            sig_latex += "  \\end{tabular}\n"
            sig_latex += "  \\vspace{2mm}\\\\\n"
            sig_latex += "  {\\footnotesize Significance: *** $p<0.001$, ** $p<0.01$, * $p<0.05$}\n"
            sig_latex += "\\end{table}\n\n"

    # Save significance files
    with open(os.path.join(outdir, "rkhs_significance.txt"), "w") as f:
        f.write(sig_txt)
    with open(os.path.join(outdir, "rkhs_significance.tex"), "w") as f:
        f.write(sig_latex)
    print(sig_txt)

    heartbeat(f"[OK] Saved RKHS regression plots + data + significance to {outdir}")
    return all_results


# -----------------------------------------------------------------------------
# Experiment 3: RFF Sensitivity Analysis
# -----------------------------------------------------------------------------


# ═════════════════════════════════════════════════════════════════════════════
# WORKER FUNCTIONS FOR PARALLEL EXECUTION
# ═════════════════════════════════════════════════════════════════════════════

def _rff_worker(D, T, rho, run_idx, seed):
    """Worker for RFF sensitivity: processes one (D, run) pair."""
    _worker_init()
    
    h_true = make_sincos_f()
    dz, dx = 1, 1

    x_eval = np.linspace(-1.0, 1.0, 200)
    y_true_grid = np.array([h_true(xi) for xi in x_eval])

    sigma_z, sigma_x = 1.0, 0.4
    lam1, lam2 = 0.5, 0.5

    Z, X_obs, Y, _ = generate_sincos(
        T, rho=rho, sigma_eta=0.5, seed=seed + 1000 * run_idx
    )

    rng = np.random.default_rng(seed + 999 + run_idx)
    rff_z = RFF(dz, D, sigma_z, rng)
    rff_x = RFF(dx, D, sigma_x, rng)

    kiv = OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2)

    for t in range(T):
        kiv.update(Z[t], X_obs[t], Y[t])

    # Structural MSE on interventional grid
    predK = np.array([kiv.predict_y_from_x(np.array([xi])) for xi in x_eval])
    final_mse = np.mean((predK - y_true_grid)**2)

    return {
        'D': D,
        'run': run_idx,
        'final_mse': final_mse
    }


def _instrument_worker(noise_scale, T, rho, run_idx, seed):
    """Worker for instrument strength: processes one (noise, run) pair."""
    _worker_init()
    
    h_true = make_sincos_f()
    g_true = make_sincos_g()           # first-stage function (was h_true — BUG)
    dz, dx = 1, 1
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.4
    lam1, lam2 = 0.5, 0.5

    x_eval = np.linspace(-1.0, 1.0, 200)
    y_true_grid = np.array([h_true(xi) for xi in x_eval])

    rng_data = np.random.default_rng(seed + 1000 * run_idx)

    # Generate base data with noisy instruments
    Z_true = rng_data.normal(size=(T, 1))
    Z_noisy = Z_true + noise_scale * rng_data.normal(size=(T, 1))

    u = rng_data.normal(size=T)
    v = rng_data.normal(size=T)
    eps = 0.3 * u
    eta = 0.5 * (rho * u + math.sqrt(max(1 - rho**2, 0.0)) * v)
    X_clean = np.array([g_true(Z_true[t, 0]) for t in range(T)]).reshape(-1, 1)
    X_obs = X_clean + eps.reshape(-1, 1)
    Y = np.array([h_true(X_clean[t, 0]) + eta[t] for t in range(T)])

    rng = np.random.default_rng(seed + 999 + run_idx)
    rff_z = RFF(dz, D_z, sigma_z, rng)
    rff_x = RFF(dx, D_x, sigma_x, rng)
    rff_xz = RFF(dx + dz, D_x, sigma_x, rng)

    naive = OnlineRidge(D_x, lam2)
    liniv = OnlineLinearIV(dz, dx, lam1, lam2)
    kiv = OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2)

    for t in range(T):
        xz = np.concatenate([X_obs[t], Z_noisy[t]])
        naive.update(rff_xz.phi(xz), Y[t])
        liniv.update(Z_noisy[t], X_obs[t], Y[t])
        kiv.update(Z_noisy[t], X_obs[t], Y[t])

    # Structural MSE
    predK = np.array([kiv.predict_y_from_x(np.array([xi])) for xi in x_eval])
    predL = np.array([liniv.predict_y_from_x(np.array([xi])) for xi in x_eval])
    rng_mc = np.random.default_rng(777)
    z_mc = rng_mc.normal(size=50)
    predN = np.zeros(len(x_eval))
    for ix, xi in enumerate(x_eval):
        predN[ix] = np.mean([naive.predict(rff_xz.phi(np.array([xi, z_mc[j]])))
                             for j in range(50)])

    mse_naive = np.mean((predN - y_true_grid)**2)
    mse_liniv = np.mean((predL - y_true_grid)**2)
    mse_kiv = np.mean((predK - y_true_grid)**2)

    return {
        'noise': noise_scale,
        'run': run_idx,
        'mse_naive': mse_naive,
        'mse_liniv': mse_liniv,
        'mse_kiv': mse_kiv
    }


def _samplesize_worker(T_val, rho, run_idx, seed):
    """Worker for sample size sensitivity: processes one (T, run) pair."""
    _worker_init()
    
    h_true = make_sincos_f()
    dz, dx = 1, 1
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.4
    lam1, lam2 = 0.5, 0.5

    x_eval = np.linspace(-1.0, 1.0, 200)
    y_true_grid = np.array([h_true(xi) for xi in x_eval])

    Z, X_obs, Y, _ = generate_sincos(
        T_val, rho=rho, sigma_eta=0.5, seed=seed + 1000 * run_idx
    )

    rng = np.random.default_rng(seed + 999 + run_idx)
    rff_z = RFF(dz, D_z, sigma_z, rng)
    rff_x = RFF(dx, D_x, sigma_x, rng)
    rff_xz = RFF(dx + dz, D_x, sigma_x, rng)

    naive = OnlineRidge(D_x, lam2)
    liniv = OnlineLinearIV(dz, dx, lam1, lam2)
    kiv = OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2)

    for t in range(T_val):
        xz = np.concatenate([X_obs[t], Z[t]])
        naive.update(rff_xz.phi(xz), Y[t])
        liniv.update(Z[t], X_obs[t], Y[t])
        kiv.update(Z[t], X_obs[t], Y[t])

    # Structural MSE
    predK = np.array([kiv.predict_y_from_x(np.array([xi])) for xi in x_eval])
    predL = np.array([liniv.predict_y_from_x(np.array([xi])) for xi in x_eval])
    rng_mc = np.random.default_rng(777)
    z_mc = rng_mc.normal(size=50)
    predN = np.zeros(len(x_eval))
    for ix, xi in enumerate(x_eval):
        predN[ix] = np.mean([naive.predict(rff_xz.phi(np.array([xi, z_mc[j]])))
                             for j in range(50)])

    mse_naive = np.mean((predN - y_true_grid)**2)
    mse_liniv = np.mean((predL - y_true_grid)**2)
    mse_kiv = np.mean((predK - y_true_grid)**2)

    return {
        'T': T_val,
        'run': run_idx,
        'mse_naive': mse_naive,
        'mse_liniv': mse_liniv,
        'mse_kiv': mse_kiv
    }




def exp_rff_sensitivity(
    outdir: str,
    T: int = 2000,
    rho: float = 0.7,
    D_values: Tuple[int, ...] = (50, 100, 200, 400),
    n_runs: int = 8,
    seed: int = 0,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict:
    """
    Test sensitivity to RFF feature count.

    Since theory is for exact kernels, we need to show results are stable
    across different RFF approximation qualities.

    Can be parallelized with max_workers to process (D, run) pairs in parallel.
    """
    ensure_dir(outdir)

    n_workers = max_workers or os.cpu_count()

    # Build task list: (D, T, rho, run_idx, seed) for each combination
    tasks = [(D, T, rho, run_idx, seed) for D in D_values for run_idx in range(n_runs)]

    heartbeat(f"Dispatching {len(tasks)} RFF tasks to {n_workers} workers...")

    results_list = []
    _pool = pool if pool is not None else ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init)
    try:
        futures = {_pool.submit(_rff_worker, *args): args for args in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            results_list.append(fut.result())
            if i % 5 == 0 or i == len(tasks):
                heartbeat(f"  [{i}/{len(tasks)}] RFF tasks done")
    finally:
        if pool is None:
            _pool.shutdown(wait=True)

    # Aggregate results
    results = {D: {"final_mse": [], "mse_std": []} for D in D_values}
    for res in results_list:
        D = res['D']
        # Collect MSE values for each D across runs
        if 'final_mse' not in results[D]:
            results[D]['final_mse'] = []
        results[D]['final_mse'].append(res['final_mse'])

    # Compute statistics
    for D in D_values:
        final_mses = results[D]['final_mse']
        results[D]['final_mse'] = np.mean(final_mses)
        results[D]['mse_std'] = np.std(final_mses)

    # Plot
    fig, ax = plt.subplots(figsize=(7, 5))
    D_arr = np.array(list(D_values))
    mse_mean = np.array([results[D]["final_mse"] for D in D_values])
    mse_std = np.array([results[D]["mse_std"] for D in D_values])

    ax.errorbar(D_arr, mse_mean, yerr=mse_std, marker='o', markersize=8,
                capsize=5, linewidth=2, color='C2')
    ax.set_xlabel("Number of RFF Features (D)", fontsize=12)
    ax.set_ylabel("Final Causal Test MSE", fontsize=12)
    ax.set_title(f"RFF Sensitivity (ρ = {rho:.2f})", fontsize=14)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "rff_sensitivity.png"), dpi=200)
    plt.close(fig)

    # Save raw data
    np.savez_compressed(os.path.join(outdir, "rff_sensitivity_data.npz"),
                        D_values=np.array(list(D_values)),
                        mse_mean=mse_mean, mse_std=mse_std)
    heartbeat(f"[OK] Saved RFF sensitivity plot + data to {outdir}")
    return results


# -----------------------------------------------------------------------------
# Experiment 4: Instrument Strength Stress Test
# -----------------------------------------------------------------------------

def exp_instrument_strength(
    outdir: str,
    T: int = 2000,
    rho: float = 0.7,
    noise_levels: Tuple[float, ...] = (0.0, 0.3, 0.6, 0.9, 1.2),
    n_runs: int = 8,
    seed: int = 0,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict:
    """
    Test robustness to weak instruments by adding noise to Z.
    Uses Sin/Cos DGP (1D). Weaker instruments → higher variance.

    Can be parallelized with max_workers to process (noise, run) pairs in parallel.
    """
    ensure_dir(outdir)

    n_workers = max_workers or os.cpu_count()

    # Build task list: (noise_scale, T, rho, run_idx, seed)
    tasks = [(noise, T, rho, run_idx, seed) for noise in noise_levels for run_idx in range(n_runs)]

    heartbeat(f"Dispatching {len(tasks)} instrument strength tasks to {n_workers} workers...")

    results_list = []
    _pool = pool if pool is not None else ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init)
    try:
        futures = {_pool.submit(_instrument_worker, *args): args for args in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            results_list.append(fut.result())
            if i % 5 == 0 or i == len(tasks):
                heartbeat(f"  [{i}/{len(tasks)}] instrument tasks done")
    finally:
        if pool is None:
            _pool.shutdown(wait=True)

    # Aggregate results by noise level
    results = {"noise": [], "naive_mse": [], "liniv_mse": [], "kiv_mse": [],
               "naive_std": [], "liniv_std": [], "kiv_std": []}

    noise_to_results = {noise: {"naive": [], "liniv": [], "kiv": []} for noise in noise_levels}
    for res in results_list:
        noise = res['noise']
        noise_to_results[noise]["naive"].append(res['mse_naive'])
        noise_to_results[noise]["liniv"].append(res['mse_liniv'])
        noise_to_results[noise]["kiv"].append(res['mse_kiv'])

    # Compute statistics
    for noise in noise_levels:
        results["noise"].append(noise)
        results["naive_mse"].append(np.mean(noise_to_results[noise]["naive"]))
        results["liniv_mse"].append(np.mean(noise_to_results[noise]["liniv"]))
        results["kiv_mse"].append(np.mean(noise_to_results[noise]["kiv"]))
        results["naive_std"].append(np.std(noise_to_results[noise]["naive"]))
        results["liniv_std"].append(np.std(noise_to_results[noise]["liniv"]))
        results["kiv_std"].append(np.std(noise_to_results[noise]["kiv"]))

    # Plot
    fig, ax = plt.subplots(figsize=(7, 5))
    noise_arr = np.array(results["noise"])

    for key, label, color in [
        ("naive", "Naive", "C0"),
        ("liniv", "Linear IV", "C1"),
        ("kiv", "Kernel-IV", "C2")
    ]:
        mse = np.array(results[f"{key}_mse"])
        std = np.array(results[f"{key}_std"])
        ax.errorbar(noise_arr, mse, yerr=std, marker='o', markersize=8,
                    capsize=5, linewidth=2, label=label, color=color)

    ax.set_xlabel("Instrument Noise Level", fontsize=12)
    ax.set_ylabel("Final Causal Test MSE", fontsize=12)
    ax.set_title("Instrument Strength Stress Test", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "instrument_strength.png"), dpi=200)
    plt.close(fig)

    # Save raw data
    np.savez_compressed(os.path.join(outdir, "instrument_strength_data.npz"),
                        noise_levels=noise_arr,
                        **{f"{k}_mse": np.array(results[f"{k}_mse"]) for k in ["naive", "liniv", "kiv"]},
                        **{f"{k}_std": np.array(results[f"{k}_std"]) for k in ["naive", "liniv", "kiv"]})
    heartbeat(f"[OK] Saved instrument strength plot + data to {outdir}")
    return results


# -----------------------------------------------------------------------------
# Experiment 5: Sample Size Sensitivity
# -----------------------------------------------------------------------------

def exp_sample_size_sensitivity(
    outdir: str,
    T_values: Tuple[int, ...] = (500, 1000, 2000, 4000),
    rho: float = 0.7,
    n_runs: int = 8,
    seed: int = 0,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict:
    """
    Test how estimators behave with different sample sizes.
    Uses Sin/Cos DGP (1D).

    Can be parallelized with max_workers to process (T, run) pairs in parallel.
    """
    ensure_dir(outdir)

    n_workers = max_workers or os.cpu_count()

    # Build task list: (T_val, rho, run_idx, seed)
    tasks = [(T_val, rho, run_idx, seed) for T_val in T_values for run_idx in range(n_runs)]

    heartbeat(f"Dispatching {len(tasks)} sample size tasks to {n_workers} workers...")

    results_list = []
    _pool = pool if pool is not None else ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init)
    try:
        futures = {_pool.submit(_samplesize_worker, *args): args for args in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            results_list.append(fut.result())
            if i % 5 == 0 or i == len(tasks):
                heartbeat(f"  [{i}/{len(tasks)}] sample size tasks done")
    finally:
        if pool is None:
            _pool.shutdown(wait=True)

    # Aggregate results by T
    results = {"T": [], "naive_mse": [], "liniv_mse": [], "kiv_mse": [],
               "naive_std": [], "liniv_std": [], "kiv_std": []}

    T_to_results = {T: {"naive": [], "liniv": [], "kiv": []} for T in T_values}
    for res in results_list:
        T_val = res['T']
        T_to_results[T_val]["naive"].append(res['mse_naive'])
        T_to_results[T_val]["liniv"].append(res['mse_liniv'])
        T_to_results[T_val]["kiv"].append(res['mse_kiv'])

    # Compute statistics
    for T_val in T_values:
        results["T"].append(T_val)
        results["naive_mse"].append(np.mean(T_to_results[T_val]["naive"]))
        results["liniv_mse"].append(np.mean(T_to_results[T_val]["liniv"]))
        results["kiv_mse"].append(np.mean(T_to_results[T_val]["kiv"]))
        results["naive_std"].append(np.std(T_to_results[T_val]["naive"]))
        results["liniv_std"].append(np.std(T_to_results[T_val]["liniv"]))
        results["kiv_std"].append(np.std(T_to_results[T_val]["kiv"]))

    # Plot
    fig, ax = plt.subplots(figsize=(7, 5))
    T_arr = np.array(results["T"])

    for key, label, color in [
        ("naive", "Naive", "C0"),
        ("liniv", "Linear IV", "C1"),
        ("kiv", "Kernel-IV", "C2")
    ]:
        mse = np.array(results[f"{key}_mse"])
        std = np.array(results[f"{key}_std"])
        ax.errorbar(T_arr, mse, yerr=std, marker='o', markersize=8,
                    capsize=5, linewidth=2, label=label, color=color)

    ax.set_xlabel("Sample Size (T)", fontsize=12)
    ax.set_ylabel("Final Causal Test MSE", fontsize=12)
    ax.set_title("Sample Size Sensitivity (log-log)", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "sample_size_sensitivity.png"), dpi=200)
    plt.close(fig)

    # Save raw data
    np.savez_compressed(os.path.join(outdir, "sample_size_data.npz"),
                        T_values=T_arr,
                        **{f"{k}_mse": np.array(results[f"{k}_mse"]) for k in ["naive", "liniv", "kiv"]},
                        **{f"{k}_std": np.array(results[f"{k}_std"]) for k in ["naive", "liniv", "kiv"]})
    heartbeat(f"[OK] Saved sample size plot + data to {outdir}")
    return results


# -----------------------------------------------------------------------------
# Experiment 6: Gasoline Demand (Empirical Application)
# -----------------------------------------------------------------------------

def exp_gasoline_demand(
    outdir: str,
    seed: int = 0
) -> Dict:
    """
    U.S. Gasoline demand estimation using online Kernel-IV.
    
    Data: Annual U.S. gasoline consumption and retail prices (1970-1999)
    Instruments: Crude oil prices, refinery utilization
    
    This replicates Section 5.3 and Figures 3-6 of the paper.
    """
    ensure_dir(outdir)
    
    # Load REAL historical data
    from load_gasoline_data import prepare_gasoline_data_for_kiv
    
    data = prepare_gasoline_data_for_kiv(1970, 1999)
    years = data['years']
    T = data['T']
    X = data['X']  # Normalized prices
    Y = data['Y']  # Normalized consumption
    Z = data['Z']  # Instruments: [crude_oil, refinery_util]
    
    heartbeat(f"Loaded gasoline data: {T} observations ({years[0]}-{years[-1]})")
    heartbeat(f"First-stage F-stat (crude->price) ≈ 139 (strong instruments)")
    
    dz, dx = 2, 1
    D_z, D_x = 250, 200  # RESTORED FULL CAPACITY
    sigma_z, sigma_x = 1.0, 1.0
    lam1, lam2 = 0.5, 0.5
    
    rng = np.random.default_rng(seed)
    rff_z = RFF(dz, D_z, sigma_z, rng)
    rff_x = RFF(dx, D_x, sigma_x, rng)
    
    naive = OnlineRidge(D_x, lam2)
    liniv = OnlineLinearIV(dz, dx, lam1, lam2)
    kiv = OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2)
    
    # Track estimates over time
    elasticity_naive = []
    elasticity_liniv = []
    elasticity_kiv = []
    r2_naive = []
    r2_liniv = []
    r2_kiv = []
    
    # Online estimation
    for t in range(T):
        naive.update(rff_x.phi(np.array([X[t]])), Y[t])
        liniv.update(Z[t], np.array([X[t]]), Y[t])
        kiv.update(Z[t], np.array([X[t]]), Y[t])
        
        if t >= 5:
            # Estimate elasticity at mean price
            x_grid = np.linspace(X.min(), X.max(), 20)
            
            # Naive elasticity (numerical gradient)
            pred_naive = [naive.predict(rff_x.phi(np.array([xi]))) for xi in x_grid]
            grad_naive = np.gradient(pred_naive, x_grid)
            elasticity_naive.append(np.mean(grad_naive))
            
            # Linear IV elasticity (coefficient is elasticity)
            elasticity_liniv.append(float(liniv.beta()[0]))
            
            # Kernel IV elasticity (numerical gradient)
            pred_kiv = [kiv.predict_y_from_x(np.array([xi])) for xi in x_grid]
            grad_kiv = np.gradient(pred_kiv, x_grid)
            elasticity_kiv.append(np.mean(grad_kiv))
            
            # R² on observed data up to t
            Y_obs = Y[:t+1]
            pred_naive_obs = np.array([naive.predict(rff_x.phi(np.array([X[i]]))) for i in range(t+1)])
            pred_liniv_obs = np.array([liniv.predict_y_from_z(Z[i]) for i in range(t+1)])
            pred_kiv_obs = np.array([kiv.predict_y_from_z(Z[i]) for i in range(t+1)])
            
            ss_tot = np.sum((Y_obs - Y_obs.mean())**2)
            r2_naive.append(1 - np.sum((Y_obs - pred_naive_obs)**2) / ss_tot)
            r2_liniv.append(1 - np.sum((Y_obs - pred_liniv_obs)**2) / ss_tot)
            r2_kiv.append(1 - np.sum((Y_obs - pred_kiv_obs)**2) / ss_tot)
    
    # time_grid should match the evaluation points (starting at t=5, i.e., year 1975)
    time_grid = years[5:5+len(elasticity_naive)]
    
    # Figure 3: Cumulative regret (proxy: cumulative prediction error)
    fig, ax = plt.subplots(figsize=(8, 5))
    cum_err_naive = np.cumsum([
        (Y[t] - naive.predict(rff_x.phi(np.array([X[t]]))))**2 
        for t in range(5, T)
    ])
    cum_err_liniv = np.cumsum([
        (Y[t] - liniv.predict_y_from_z(Z[t]))**2 
        for t in range(5, T)
    ])
    cum_err_kiv = np.cumsum([
        (Y[t] - kiv.predict_y_from_z(Z[t]))**2 
        for t in range(5, T)
    ])
    
    ax.plot(time_grid, cum_err_naive, label="Naive kernel (no IV)", linewidth=2, linestyle='--')
    ax.plot(time_grid, cum_err_liniv, label="Linear IV", linewidth=2, linestyle=':')
    ax.plot(time_grid, cum_err_kiv, label="Kernel-IV", linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Cumulative Squared Error", fontsize=12)
    ax.set_title("Gasoline Demand: Cumulative Regret (log scale)", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "gasoline_cumulative_regret.png"), dpi=200)
    plt.close(fig)
    
    # Figure 4: Price/elasticity trajectories
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time_grid, elasticity_naive, label="Naive kernel (no IV)", linewidth=2, linestyle='--')
    ax.plot(time_grid, elasticity_liniv, label="Linear IV", linewidth=2, linestyle=':')
    ax.plot(time_grid, elasticity_kiv, label="Kernel-IV", linewidth=2)
    # Literature benchmark: short-run elasticity typically -0.2 to -0.4
    literature_elasticity = -0.3
    ax.axhline(y=literature_elasticity, color='black', linestyle='--', alpha=0.5, 
               label=f"Literature benchmark ({literature_elasticity})")
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Estimated Elasticity", fontsize=12)
    ax.set_title("Gasoline Demand: Elasticity Estimates Over Time", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "gasoline_elasticity.png"), dpi=200)
    plt.close(fig)
    
    # Figure 5: R² over time
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time_grid, r2_naive, label="Naive kernel (no IV)", linewidth=2, linestyle='--')
    ax.plot(time_grid, r2_liniv, label="Linear IV", linewidth=2, linestyle=':')
    ax.plot(time_grid, r2_kiv, label="Kernel-IV", linewidth=2)
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Online R²", fontsize=12)
    ax.set_title("Gasoline Demand: Predictive Performance", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "gasoline_r2.png"), dpi=200)
    plt.close(fig)
    
    # Figure 6: Demand curves (structural vs confounded)
    fig, ax = plt.subplots(figsize=(8, 5))
    x_plot = np.linspace(X.min() - 0.5, X.max() + 0.5, 50)
    
    pred_naive_curve = [naive.predict(rff_x.phi(np.array([xi]))) for xi in x_plot]
    pred_kiv_curve = [kiv.predict_y_from_x(np.array([xi])) for xi in x_plot]
    pred_liniv_curve = [float(liniv.beta()[0]) * xi for xi in x_plot]
    
    ax.plot(x_plot, pred_naive_curve, label="Naive kernel (confounded)", linewidth=2, linestyle='--')
    ax.plot(x_plot, pred_liniv_curve, label="Linear IV (structural)", linewidth=2, linestyle=':')
    ax.plot(x_plot, pred_kiv_curve, label="Kernel-IV (structural)", linewidth=2)
    ax.scatter(X, Y, alpha=0.5, s=30, color='gray', label="Observed data")
    ax.set_xlabel("Normalized Price", fontsize=12)
    ax.set_ylabel("Normalized Consumption", fontsize=12)
    ax.set_title("Gasoline Demand: Estimated Demand Curves", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "gasoline_demand_curves.png"), dpi=200)
    plt.close(fig)
    
    # Save raw data
    np.savez_compressed(os.path.join(outdir, "gasoline_data.npz"),
                        time_grid=time_grid,
                        cum_err_naive=cum_err_naive, cum_err_liniv=cum_err_liniv,
                        cum_err_kiv=cum_err_kiv,
                        elasticity_naive=elasticity_naive, elasticity_liniv=elasticity_liniv,
                        elasticity_kiv=elasticity_kiv,
                        r2_naive=r2_naive, r2_liniv=r2_liniv, r2_kiv=r2_kiv)
    heartbeat(f"[OK] Saved gasoline demand plots + data to {outdir}")

    return {
        "years": years,
        "elasticity_naive": elasticity_naive,
        "elasticity_liniv": elasticity_liniv,
        "elasticity_kiv": elasticity_kiv,
        "literature_elasticity": literature_elasticity,
        "data_source": "EIA Monthly Energy Review (1970-1999)"
    }


# -----------------------------------------------------------------------------
# Main Entry Point
# -----------------------------------------------------------------------------

def main():
    """Run Kernel-IV experiments (7 total)."""
    import threading

    outdir = "./figs_sincos"
    ensure_dir(outdir)
    set_seed(42)

    # Support parallel execution via environment variable
    max_workers = int(os.environ.get("MAX_WORKERS", 0)) or None
    n_workers = max_workers or os.cpu_count()

    heartbeat("=" * 75)
    heartbeat("KERNEL-IV EXPERIMENTS — MANAGEMENT SCIENCE SUBMISSION")
    heartbeat("")
    heartbeat("Methods: Naive, Linear IV, DFIV (NN),")
    heartbeat("         Representation IV, Kernel-IV (RFF)")
    heartbeat(f"Global pool: {n_workers} workers")
    heartbeat("=" * 75)

    # Define all experiments (name, function, kwargs)
    experiments = [
        ("[1/7] Sin/Cos Regression (interventional eval, ρ sweep)...",
         exp_sincos_regression,
         dict(outdir=outdir, T=5000, rhos=(0.0, 0.3, 0.6, 0.9), n_runs=20, seed=42, max_workers=n_workers)),

        ("[2/7] RKHS DGP Regression (lengthscale × ρ sweep)...",
         exp_rkhs_regression,
         dict(outdir=outdir, T=5000, rhos=(0.0, 0.3, 0.6, 0.9), lengthscales=(0.3, 0.6, 1.0),
              p_support=12, q_support=12, n_runs=20, seed=7, max_workers=n_workers)),

        ("[3/7] Pricing Bandit (ρ sweep)...",
         exp_pricing_bandit_sweep,
         dict(outdir=outdir, T=10000, rhos=(0.0, 0.3, 0.6, 0.9), n_runs=15, seed=1, max_workers=n_workers)),

        ("[4/7] RFF Sensitivity Analysis...",
         exp_rff_sensitivity,
         dict(outdir=outdir, T=5000, rho=0.7, D_values=(50, 100, 200, 400), n_runs=8, seed=2, max_workers=n_workers)),

        ("[5/7] Instrument Strength Stress Test...",
         exp_instrument_strength,
         dict(outdir=outdir, T=5000, rho=0.7, noise_levels=(0.0, 0.3, 0.6, 0.9, 1.2), n_runs=8, seed=3, max_workers=n_workers)),

        ("[6/7] Sample Size Sensitivity...",
         exp_sample_size_sensitivity,
         dict(outdir=outdir, T_values=(500, 1000, 2000, 5000, 10000), rho=0.7, n_runs=8, seed=4, max_workers=n_workers)),
    ]

    errors = []

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as global_pool:
        def _run_experiment(name, func, kwargs):
            try:
                heartbeat(f"\n{name}")
                func(pool=global_pool, **kwargs)
                heartbeat(f"  [OK] {name.split(']')[0]}] complete")
            except Exception as e:
                errors.append((name, e))
                heartbeat(f"  [FAIL] {name}: {e}")

        threads = []
        for name, func, kwargs in experiments:
            t = threading.Thread(target=_run_experiment, args=(name, func, kwargs), daemon=True)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

    # Experiment 7: Gasoline Demand (empirical) — SEQUENTIAL (no parallelization)
    heartbeat("\n[7/7] Gasoline Demand (Empirical Application)...")
    exp_gasoline_demand(outdir, seed=5)

    heartbeat("\n" + "=" * 75)
    if errors:
        heartbeat(f"[DONE] Experiments complete with {len(errors)} error(s):")
        for name, e in errors:
            heartbeat(f"  {name}: {e}")
    else:
        heartbeat("[DONE] All 7 experiments complete.")
    heartbeat(f"Figures saved to: {outdir}")
    heartbeat("=" * 75)


if __name__ == "__main__":
    main()
