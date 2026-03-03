#!/usr/bin/env python3
"""
Weak-Instrument Robust Kernel-IV — Synthetic Experiments (SinCos + RKHS)
========================================================================

Shows that standard Kernel-IV degrades under weak instruments, and that
the spectrally-truncated / adaptively-regularized variant compensates.

Instrument weakness is controlled by:
    - iv_strength ∈ (0, 1]:  scales g(z) → iv_strength * g(z),
      shrinking the range of X_clean and reducing first-stage variation.
    - noise_scale:  additive noise on Z (Z_obs = Z + noise_scale * ε_z),
      diluting relevance.

Both knobs reduce the first-stage F-statistic (relevance condition).

We sweep iv_strength at fixed ρ=0.7 and show:
    1. Standard KIV's structural MSE blows up under weak IV.
    2. Weak-IV Robust KIV degrades gracefully (spectral truncation +
       adaptive regularization + inflated confidence).
    3. The identified rank drops, honestly reflecting what's learnable.

Authors: Apurv Shukla, Debabrota Basu
"""

from __future__ import annotations
import os
import sys
import math
import time
from typing import Dict, Tuple, Optional, Callable, List
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.stats
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_ms_revised import (
    RFF, OnlineRidge, OnlineLinearIV, OnlineKIV_RFF,
    mean_ci95, heartbeat, ensure_dir, set_seed, _worker_init,
    make_sincos_f, make_sincos_g,
    make_rkhs_f, make_rkhs_g,
)
from experiment_data import save_experiment


# =============================================================================
# Weak-IV Data Generators
# =============================================================================

def generate_weak_iv_sincos(
    T: int,
    iv_strength: float = 1.0,
    rho: float = 0.7,
    sigma_eps: float = 0.3,
    sigma_eta: float = 0.5,
    seed: int = 0,
):
    """
    SinCos DGP with controllable instrument strength.

    iv_strength scales g(z): X_clean = iv_strength * g(Z).
    At iv_strength → 0, Z becomes irrelevant for X.

    Returns Z (T,1), X_obs (T,1), Y (T,), X_clean (T,1).
    """
    rng = np.random.default_rng(seed)
    h = make_sincos_f()
    g = make_sincos_g()

    Z = rng.normal(size=(T, 1))
    u = rng.normal(size=T)
    v = rng.normal(size=T)
    eps = sigma_eps * u
    eta = sigma_eta * (rho * u + math.sqrt(max(1 - rho**2, 0.0)) * v)

    # Vectorized: apply g and h element-wise
    g_vec = np.vectorize(g)
    h_vec = np.vectorize(h)
    X_clean = (iv_strength * g_vec(Z[:, 0])).reshape(-1, 1)
    X_obs = X_clean + eps.reshape(-1, 1)
    Y = h_vec(X_clean[:, 0]) + eta

    return Z, X_obs, Y, X_clean


def generate_weak_iv_rkhs(
    T: int,
    h_func: Callable,
    g_func: Callable,
    iv_strength: float = 1.0,
    rho: float = 0.7,
    sigma_eps: float = 0.3,
    sigma_eta: float = 0.5,
    seed: int = 0,
):
    """
    RKHS DGP with controllable instrument strength.

    iv_strength scales g(z): X_clean = iv_strength * g(Z).
    """
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(T, 1))
    u = rng.normal(size=T)
    v = rng.normal(size=T)
    eps = sigma_eps * u
    eta = sigma_eta * (rho * u + math.sqrt(max(1 - rho**2, 0.0)) * v)

    # Vectorized: apply g and h element-wise
    g_vec = np.vectorize(g_func)
    h_vec = np.vectorize(h_func)
    X_clean = (iv_strength * g_vec(Z[:, 0])).reshape(-1, 1)
    X_obs = X_clean + eps.reshape(-1, 1)
    Y = h_vec(X_clean[:, 0]) + eta

    return Z, X_obs, Y, X_clean


# =============================================================================
# Weak-IV Robust OnlineKIV_RFF (for 1D synthetic setting)
# =============================================================================

class WeakIV_OnlineKIV_RFF:
    """
    Online Kernel-IV with weak-instrument robustness (1D synthetic version).

    Modifications over OnlineKIV_RFF:
        1. Spectral truncation of the projected Gram Ĥ_t
        2. Adaptive second-stage regularization
        3. Diagnostics: identified rank, λ_min, energy captured

    For the 1D setting (dz=1, dx=1), the first stage is an array of
    Dx separate ridge regressors (same as OnlineKIV_RFF). We assemble
    Ĥ_t from their weight vectors.

    Optimisation: caches the weight matrix W = (Dz, Dx) and updates it
    incrementally. Prediction uses `phi_z @ W` instead of Dx separate calls.
    """

    def __init__(
        self,
        dz: int,
        rff_z: RFF,
        rff_x: RFF,
        lam1: float = 1.0,
        lam2: float = 1.0,
        energy_threshold: float = 0.95,
        tau_floor: float = 1e-4,
        s_min: float = 1e-3,
        eigen_interval: int = 50,
    ):
        self.dz = dz
        self.rff_z = rff_z
        self.rff_x = rff_x
        self.Dz = rff_z.n_features
        self.Dx = rff_x.n_features

        # First stage: same as OnlineKIV_RFF (per-coordinate ridge)
        self.stage1 = [OnlineRidge(self.Dz, lam1) for _ in range(self.Dx)]

        # Second stage: ridge on projected features
        self.lam2_base = lam2
        self.stage2 = OnlineRidge(self.Dx, lam2)

        # Weak-IV parameters
        self.energy_threshold = energy_threshold
        self.tau_floor = tau_floor
        self.s_min = s_min
        self.eigen_interval = eigen_interval

        # Cached spectral quantities
        self._P = np.eye(self.Dx)
        self._lam_min_H = 1.0
        self._identified_rank = self.Dx
        self._energy_captured = 1.0
        self._eigenvalues = None
        self._last_eigen_n = 0
        self._n_updates = 0

        # Cached weight matrix W = (Dz, Dx): column k = stage1[k].w()
        # Updated every time spectral is recomputed; stale between recomps.
        self._W_cache = None
        self._W_cache_n = -1  # n_updates when cache was last built

    def _build_W(self) -> np.ndarray:
        """Build or return cached (Dz, Dx) weight matrix."""
        if self._W_cache is None or self._W_cache_n != self._n_updates:
            self._W_cache = np.column_stack([m.w() for m in self.stage1])
            self._W_cache_n = self._n_updates
        return self._W_cache

    def _recompute_spectral(self) -> None:
        """
        Build Ĥ_t = W^T A W from per-coordinate first-stage regressors,
        eigendecompose, build projector.
        """
        W = self._build_W()  # (Dz, Dx) — uses cache

        # Shared design matrix A (all regressors see the same φ_z)
        A = self.stage1[0].A  # (Dz, Dz)

        # Ĥ_t = W^T A W   (Dx × Dx)
        AW = A @ W
        H = W.T @ AW
        H = 0.5 * (H + H.T)  # symmetrize

        eigvals, eigvecs = np.linalg.eigh(H)
        eigvals = eigvals[::-1]
        eigvecs = eigvecs[:, ::-1]
        self._eigenvalues = eigvals.copy()

        # Rank selection via energy threshold
        total_energy = max(np.sum(np.maximum(eigvals, 0)), 1e-12)
        cumulative = np.cumsum(np.maximum(eigvals, 0)) / total_energy

        rank = int(np.searchsorted(cumulative, self.energy_threshold)) + 1
        rank = max(1, min(rank, self.Dx))

        above_floor = eigvals >= self.tau_floor
        if np.any(above_floor):
            floor_rank = max(int(np.sum(above_floor)), 1)
            rank = min(rank, floor_rank)

        self._identified_rank = rank
        self._energy_captured = float(cumulative[rank - 1])

        # Build projector
        U_r = eigvecs[:, :rank]
        self._P = U_r @ U_r.T

        # Instrument strength diagnostic
        self._lam_min_H = float(eigvals[rank - 1])

        # Adaptive regularization
        s_t = max(self._lam_min_H, self.s_min)
        new_lam2 = self.lam2_base / s_t
        new_lam2 = max(min(new_lam2, 1e4), self.lam2_base)
        self.stage2.lam = new_lam2

    def _predict_phi_x_hat(self, phi_z: np.ndarray) -> np.ndarray:
        """Predict φ̂_x from φ_z using first stage — vectorized via W cache."""
        W = self._build_W()  # (Dz, Dx)
        return phi_z @ W     # (Dx,)

    def _predict_phi_x_hat_batch(self, Phi_z: np.ndarray) -> np.ndarray:
        """Batch predict: Phi_z is (N, Dz) → returns (N, Dx)."""
        W = self._build_W()  # (Dz, Dx)
        return Phi_z @ W     # (N, Dx)

    def update(self, z: np.ndarray, x: np.ndarray, y: float) -> None:
        """Update both stages with spectral truncation."""
        z = np.asarray(z).reshape(self.dz)
        x = np.asarray(x).reshape(-1)

        phi_z = self.rff_z.phi(z)
        phi_x = self.rff_x.phi(x)

        # First stage: per-coordinate ridge (unchanged)
        for k in range(self.Dx):
            self.stage1[k].update(phi_z, float(phi_x[k]))

        self._n_updates += 1
        self._W_cache = None  # invalidate weight cache after update

        # Recompute spectral decomposition periodically
        if (self._n_updates - self._last_eigen_n >= self.eigen_interval
                and self._n_updates >= 10):
            self._recompute_spectral()
            self._last_eigen_n = self._n_updates

        # Second stage: project φ̂_x through P_t
        phi_x_hat = self._predict_phi_x_hat(phi_z)
        phi_x_hat_proj = self._P @ phi_x_hat
        self.stage2.update(phi_x_hat_proj, float(y))

    def predict_y_from_x(self, x: np.ndarray) -> float:
        """Structural prediction (projected)."""
        x = np.asarray(x).reshape(-1)
        phi_x = self.rff_x.phi(x)
        phi_x_proj = self._P @ phi_x
        return self.stage2.predict(phi_x_proj)

    def predict_y_from_x_batch(self, X: np.ndarray) -> np.ndarray:
        """Batch structural prediction: X is (N, dx) → returns (N,)."""
        Phi_x = np.array([self.rff_x.phi(X[i]) for i in range(X.shape[0])])
        Phi_x_proj = Phi_x @ self._P.T  # (N, Dx)
        w = self.stage2.w()              # (Dx,)
        return Phi_x_proj @ w            # (N,)

    def predict_y_from_z(self, z: np.ndarray) -> float:
        """Predict from instruments (projected)."""
        phi_z = self.rff_z.phi(np.asarray(z).reshape(self.dz))
        phi_x_hat = self._predict_phi_x_hat(phi_z)
        phi_x_hat_proj = self._P @ phi_x_hat
        return self.stage2.predict(phi_x_hat_proj)

    @property
    def identified_rank(self) -> int:
        return self._identified_rank

    @property
    def lam_min_H(self) -> float:
        return self._lam_min_H

    @property
    def energy_captured(self) -> float:
        return self._energy_captured


# =============================================================================
# Workers
# =============================================================================

def _batch_predict_kiv(kiv, x_eval_2d, rff_x):
    """Batch predict for standard OnlineKIV_RFF: x_eval_2d is (N, dx)."""
    Phi_x = np.array([rff_x.phi(x_eval_2d[i]) for i in range(x_eval_2d.shape[0])])
    w = kiv.stage2.w()
    return Phi_x @ w  # (N,)


def _batch_predict_naive_mc(naive, rff_xz, x_eval, z_mc):
    """
    Vectorized naive MC prediction.

    For each x in x_eval (N,), average predictions over z_mc (M,).
    Total: N*M feature vectors, but we batch them into one matrix multiply.

    naive.predict(phi) = phi @ w, so we do:
        Phi = rff_xz.phi for all (x_i, z_j) pairs  →  (N*M, D)
        preds = Phi @ w  →  (N*M,)
        reshape to (N, M) and mean over axis=1
    """
    N = len(x_eval)
    M = len(z_mc)
    # Build (N*M, 2) input array: each x paired with each z
    xz_pairs = np.empty((N * M, 2))
    for i in range(N):
        xz_pairs[i * M:(i + 1) * M, 0] = x_eval[i]
        xz_pairs[i * M:(i + 1) * M, 1] = z_mc
    # Compute all RFF features at once
    Phi = np.array([rff_xz.phi(xz_pairs[k]) for k in range(N * M)])  # (N*M, D)
    w = naive.w()  # (D,)
    preds = Phi @ w  # (N*M,)
    return preds.reshape(N, M).mean(axis=1)  # (N,)


def _sincos_weak_iv_worker(iv_strength, T, rho, run_idx, seed):
    """Worker: single (iv_strength, run) for sincos weak-IV experiment."""
    _worker_init()

    h_true = make_sincos_f()
    dz, dx = 1, 1
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.4
    lam1, lam2 = 0.5, 0.5

    # Evaluation grid
    x_eval = np.linspace(-1.0, 1.0, 200)
    h_vec = np.vectorize(h_true)
    y_true_grid = h_vec(x_eval)
    x_eval_2d = x_eval.reshape(-1, 1)  # (200, 1) for batch predict

    # Generate data with attenuated instrument
    Z, X_obs, Y, X_clean = generate_weak_iv_sincos(
        T, iv_strength=iv_strength, rho=rho, sigma_eps=0.3,
        sigma_eta=0.5, seed=seed + 1000 * run_idx,
    )

    # Deterministic seeds (offset-based, no collision risk)
    base_seed = seed * 1000 + run_idx * 7
    rff_z_std = RFF(dz, D_z, sigma_z, np.random.default_rng(base_seed + 1))
    rff_x_std = RFF(dx, D_x, sigma_x, np.random.default_rng(base_seed + 2))
    kiv_std = OnlineKIV_RFF(dz, rff_z_std, rff_x_std, lam1, lam2)

    rff_z_wiv = RFF(dz, D_z, sigma_z, np.random.default_rng(base_seed + 3))
    rff_x_wiv = RFF(dx, D_x, sigma_x, np.random.default_rng(base_seed + 4))
    kiv_wiv = WeakIV_OnlineKIV_RFF(
        dz, rff_z_wiv, rff_x_wiv, lam1, lam2,
        energy_threshold=0.95, tau_floor=1e-4, s_min=1e-3,
        eigen_interval=max(50, T // 40),
    )

    rff_xz = RFF(dx + dz, D_x, sigma_x, np.random.default_rng(base_seed + 5))
    naive = OnlineRidge(D_x, lam2)
    liniv = OnlineLinearIV(dz, dx, lam1, lam2)

    # Pre-generate MC z samples for naive evaluation (fixed across checkpoints)
    z_mc = np.random.default_rng(777).normal(size=50)

    # --- Training ---
    eval_every = max(50, T // 50)
    eval_steps = list(range(0, T, eval_every))
    if eval_steps[-1] != T - 1:
        eval_steps.append(T - 1)

    method_names = ["naive", "liniv", "kiv", "wiv"]
    smse = {k: np.full(len(eval_steps), np.nan) for k in method_names}

    # Track diagnostics over time
    diag_rank = np.full(len(eval_steps), np.nan)
    diag_lam_min = np.full(len(eval_steps), np.nan)

    eval_idx = 0
    for t in range(T):
        z_t = Z[t]
        x_t = X_obs[t]
        y_t = float(Y[t])

        xz_t = np.concatenate([x_t, z_t])
        naive.update(rff_xz.phi(xz_t), y_t)
        liniv.update(z_t, x_t, y_t)
        kiv_std.update(z_t, x_t, y_t)
        kiv_wiv.update(z_t, x_t, y_t)

        # Evaluate at checkpoints
        if eval_idx < len(eval_steps) and t == eval_steps[eval_idx]:
            # Standard KIV — batch predict
            pred_kiv = _batch_predict_kiv(kiv_std, x_eval_2d, rff_x_std)
            smse["kiv"][eval_idx] = np.mean((pred_kiv - y_true_grid) ** 2)

            # Weak-IV Robust — batch predict
            pred_wiv = kiv_wiv.predict_y_from_x_batch(x_eval_2d)
            smse["wiv"][eval_idx] = np.mean((pred_wiv - y_true_grid) ** 2)

            # Linear IV
            pred_lin = np.array([liniv.predict_y_from_x(np.array([xi]))
                                 for xi in x_eval])
            smse["liniv"][eval_idx] = np.mean((pred_lin - y_true_grid) ** 2)

            # Naive — vectorized MC average
            pred_naive = _batch_predict_naive_mc(naive, rff_xz, x_eval, z_mc)
            smse["naive"][eval_idx] = np.mean((pred_naive - y_true_grid) ** 2)

            # Diagnostics
            diag_rank[eval_idx] = kiv_wiv.identified_rank
            diag_lam_min[eval_idx] = kiv_wiv.lam_min_H

            eval_idx += 1

    # Final predictions for curve plots — batch
    final_preds = {}
    final_preds["kiv"] = _batch_predict_kiv(kiv_std, x_eval_2d, rff_x_std)
    final_preds["wiv"] = kiv_wiv.predict_y_from_x_batch(x_eval_2d)
    final_preds["liniv"] = np.array([liniv.predict_y_from_x(np.array([xi]))
                                      for xi in x_eval])

    # First-stage F-statistic (relevance diagnostic)
    n_fstat = min(T, 500)
    x_hat = np.array([kiv_std.predict_phi_x_hat_from_z(Z[t])
                       for t in range(n_fstat)])
    phi_x_all = np.array([kiv_std.rff_x.phi(X_obs[t].reshape(-1))
                           for t in range(n_fstat)])
    residual = phi_x_all - x_hat
    ss_hat = np.sum(x_hat ** 2)
    ss_resid = max(np.sum(residual ** 2), 1e-12)
    f_stat = (ss_hat / max(D_z, 1)) / (ss_resid / max(n_fstat - D_z, 1))

    return {
        'iv_strength': iv_strength,
        'run': run_idx,
        'smse': {k: v.copy() for k, v in smse.items()},
        'eval_steps': eval_steps,
        'final_preds': {k: v.copy() for k, v in final_preds.items()},
        'y_true_grid': y_true_grid.copy(),
        'x_eval': x_eval.copy(),
        'identified_rank': diag_rank.copy(),
        'lam_min': diag_lam_min.copy(),
        'f_stat': f_stat,
        'final_mse_kiv': smse["kiv"][-1],
        'final_mse_wiv': smse["wiv"][-1],
        'final_mse_naive': smse["naive"][-1],
        'final_mse_liniv': smse["liniv"][-1],
    }


def _rkhs_weak_iv_worker(iv_strength, T, rho, run_idx, seed,
                          p_support=12, q_support=12, lengthscale=0.6):
    """Worker: single (iv_strength, run) for RKHS weak-IV experiment."""
    _worker_init()

    func_seed = seed + int(lengthscale * 1000) + int(rho * 100)
    h_func, h_norm, _ = make_rkhs_f(
        p=p_support, lengthscale=lengthscale, domain=(-2.0, 2.0), seed=func_seed)
    g_func, _ = make_rkhs_g(
        q=q_support, lengthscale=lengthscale * 1.2, domain=(-3.0, 3.0),
        seed=func_seed + 1)

    dz, dx = 1, 1
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.4
    lam1, lam2 = 0.5, 0.5

    x_eval = np.linspace(-1.5, 1.5, 200)
    h_vec = np.vectorize(h_func)
    y_true_grid = h_vec(x_eval)
    x_eval_2d = x_eval.reshape(-1, 1)

    Z, X_obs, Y, X_clean = generate_weak_iv_rkhs(
        T, h_func, g_func, iv_strength=iv_strength, rho=rho,
        sigma_eps=0.3, sigma_eta=0.5, seed=seed + 1000 * run_idx,
    )

    # Deterministic seeds
    base_seed = seed * 1000 + run_idx * 7 + 500
    rff_z_std = RFF(dz, D_z, sigma_z, np.random.default_rng(base_seed + 1))
    rff_x_std = RFF(dx, D_x, sigma_x, np.random.default_rng(base_seed + 2))
    kiv_std = OnlineKIV_RFF(dz, rff_z_std, rff_x_std, lam1, lam2)

    rff_z_wiv = RFF(dz, D_z, sigma_z, np.random.default_rng(base_seed + 3))
    rff_x_wiv = RFF(dx, D_x, sigma_x, np.random.default_rng(base_seed + 4))
    kiv_wiv = WeakIV_OnlineKIV_RFF(
        dz, rff_z_wiv, rff_x_wiv, lam1, lam2,
        energy_threshold=0.95, tau_floor=1e-4, s_min=1e-3,
        eigen_interval=max(50, T // 40),
    )

    rff_xz = RFF(dx + dz, D_x, sigma_x, np.random.default_rng(base_seed + 5))
    naive = OnlineRidge(D_x, lam2)
    liniv = OnlineLinearIV(dz, dx, lam1, lam2)

    # Pre-generate MC z samples
    z_mc = np.random.default_rng(777).normal(size=50)

    eval_every = max(50, T // 50)
    eval_steps = list(range(0, T, eval_every))
    if eval_steps[-1] != T - 1:
        eval_steps.append(T - 1)

    method_names = ["naive", "liniv", "kiv", "wiv"]
    smse = {k: np.full(len(eval_steps), np.nan) for k in method_names}
    diag_rank = np.full(len(eval_steps), np.nan)

    eval_idx = 0
    for t in range(T):
        z_t, x_t, y_t = Z[t], X_obs[t], float(Y[t])
        xz_t = np.concatenate([x_t, z_t])
        naive.update(rff_xz.phi(xz_t), y_t)
        liniv.update(z_t, x_t, y_t)
        kiv_std.update(z_t, x_t, y_t)
        kiv_wiv.update(z_t, x_t, y_t)

        if eval_idx < len(eval_steps) and t == eval_steps[eval_idx]:
            # Batch predictions
            pred_kiv = _batch_predict_kiv(kiv_std, x_eval_2d, rff_x_std)
            smse["kiv"][eval_idx] = np.mean((pred_kiv - y_true_grid) ** 2)

            pred_wiv = kiv_wiv.predict_y_from_x_batch(x_eval_2d)
            smse["wiv"][eval_idx] = np.mean((pred_wiv - y_true_grid) ** 2)

            pred_lin = np.array([liniv.predict_y_from_x(np.array([xi]))
                                 for xi in x_eval])
            smse["liniv"][eval_idx] = np.mean((pred_lin - y_true_grid) ** 2)

            # Vectorized naive MC
            pred_naive = _batch_predict_naive_mc(naive, rff_xz, x_eval, z_mc)
            smse["naive"][eval_idx] = np.mean((pred_naive - y_true_grid) ** 2)

            diag_rank[eval_idx] = kiv_wiv.identified_rank
            eval_idx += 1

    return {
        'iv_strength': iv_strength,
        'run': run_idx,
        'smse': {k: v.copy() for k, v in smse.items()},
        'eval_steps': eval_steps,
        'identified_rank': diag_rank.copy(),
        'final_mse_kiv': smse["kiv"][-1],
        'final_mse_wiv': smse["wiv"][-1],
        'final_mse_naive': smse["naive"][-1],
        'final_mse_liniv': smse["liniv"][-1],
    }


# =============================================================================
# Experiment Runner + Plotting
# =============================================================================

def exp_weak_iv_synthetic(
    outdir: str,
    T: int = 2000,
    iv_strengths: Tuple[float, ...] = (0.05, 0.1, 0.3, 0.5, 1.0),
    rho: float = 0.7,
    n_runs: int = 8,
    seed: int = 0,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict:
    """
    Synthetic weak-IV experiment: sweep instrument strength on SinCos + RKHS.
    """
    ensure_dir(outdir)
    n_workers = max_workers or os.cpu_count()

    # ══════════════════════════════════════════════════════════════════════
    # Part A: SinCos DGP
    # ══════════════════════════════════════════════════════════════════════
    heartbeat("=" * 50)
    heartbeat("Part A: SinCos Weak-IV Experiment")
    heartbeat("=" * 50)

    tasks_sc = [
        (ivs, T, rho, r, seed)
        for ivs in iv_strengths for r in range(n_runs)
    ]
    heartbeat(f"  Dispatching {len(tasks_sc)} sincos tasks...")

    sc_results = []
    _pool = (pool if pool is not None
             else ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init))
    try:
        futures = {_pool.submit(_sincos_weak_iv_worker, *args): args
                   for args in tasks_sc}
        for i, fut in enumerate(as_completed(futures), 1):
            sc_results.append(fut.result())
            if i % 5 == 0 or i == len(tasks_sc):
                heartbeat(f"  [{i}/{len(tasks_sc)}] sincos done")
    finally:
        if pool is None:
            _pool.shutdown(wait=True)

    # ══════════════════════════════════════════════════════════════════════
    # Part B: RKHS DGP
    # ══════════════════════════════════════════════════════════════════════
    heartbeat("=" * 50)
    heartbeat("Part B: RKHS Weak-IV Experiment")
    heartbeat("=" * 50)

    tasks_rkhs = [
        (ivs, T, rho, r, seed)
        for ivs in iv_strengths for r in range(n_runs)
    ]
    heartbeat(f"  Dispatching {len(tasks_rkhs)} RKHS tasks...")

    rkhs_results = []
    _pool2 = (pool if pool is not None
              else ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init))
    try:
        futures = {_pool2.submit(_rkhs_weak_iv_worker, *args): args
                   for args in tasks_rkhs}
        for i, fut in enumerate(as_completed(futures), 1):
            rkhs_results.append(fut.result())
            if i % 5 == 0 or i == len(tasks_rkhs):
                heartbeat(f"  [{i}/{len(tasks_rkhs)}] RKHS done")
    finally:
        if pool is None:
            _pool2.shutdown(wait=True)

    # ══════════════════════════════════════════════════════════════════════
    # Aggregate
    # ══════════════════════════════════════════════════════════════════════

    def _aggregate(results, iv_strengths):
        agg = {}
        for ivs in iv_strengths:
            runs = sorted(
                [r for r in results if abs(r['iv_strength'] - ivs) < 1e-6],
                key=lambda r: r['run'],
            )
            agg[ivs] = {
                'mse_kiv': [r['final_mse_kiv'] for r in runs],
                'mse_wiv': [r['final_mse_wiv'] for r in runs],
                'mse_naive': [r['final_mse_naive'] for r in runs],
                'mse_liniv': [r['final_mse_liniv'] for r in runs],
                'smse': runs,  # keep full for trajectory plots
                'identified_rank': [r['identified_rank'][-1] for r in runs
                                    if not np.isnan(r['identified_rank'][-1])],
            }
            if 'f_stat' in runs[0]:
                agg[ivs]['f_stat'] = [r['f_stat'] for r in runs]
        return agg

    sc_agg = _aggregate(sc_results, iv_strengths)
    rkhs_agg = _aggregate(rkhs_results, iv_strengths)

    # ══════════════════════════════════════════════════════════════════════
    # PLOTS
    # ══════════════════════════════════════════════════════════════════════

    method_labels = {
        "naive": "Naive (no IV)",
        "liniv": "Linear IV",
        "kiv": "Standard Kernel-IV",
        "wiv": "Weak-IV Robust KIV",
    }
    method_colors = {
        "naive": "C0", "liniv": "C1", "kiv": "C2", "wiv": "C3",
    }

    # ── Plot 1: Final Structural MSE vs. IV Strength (SinCos + RKHS) ────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    for ax, agg, title in [
        (axes[0], sc_agg, "SinCos DGP"),
        (axes[1], rkhs_agg, "RKHS DGP"),
    ]:
        for mk in ["naive", "liniv", "kiv", "wiv"]:
            means, los, his = [], [], []
            for ivs in iv_strengths:
                vals = np.array(agg[ivs][f'mse_{mk}'])
                m = np.mean(vals)
                if len(vals) > 1:
                    lo, hi = mean_ci95(vals)
                else:
                    lo = hi = m
                means.append(m)
                los.append(max(m - lo, 0))
                his.append(max(hi - m, 0))
            ax.errorbar(iv_strengths, means, yerr=[los, his],
                        fmt='o-', capsize=4, label=method_labels[mk],
                        color=method_colors[mk], markersize=6)
        ax.set_xlabel("IV Strength (g(z) scaling)")
        ax.set_ylabel("Structural MSE")
        ax.set_title(title)
        ax.set_yscale('log')
        ax.legend(fontsize=8)
        ax.axvline(1.0, color='gray', linestyle='--', alpha=0.3,
                    label='Full strength')
    fig.suptitle(f"Structural MSE vs. Instrument Strength (ρ = {rho})", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weakiv_synth_1_mse_vs_strength.pdf"), dpi=150)
    plt.close(fig)
    heartbeat("  Plot 1: MSE vs strength ✓")

    # ── Plot 2: KIV Improvement Ratio ─────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, agg, title in [
        (axes[0], sc_agg, "SinCos DGP"),
        (axes[1], rkhs_agg, "RKHS DGP"),
    ]:
        ratios = []
        ratio_cis_lo = []
        ratio_cis_hi = []
        for ivs in iv_strengths:
            kiv_vals = np.array(agg[ivs]['mse_kiv'])
            wiv_vals = np.array(agg[ivs]['mse_wiv'])
            # Ratio: MSE_kiv / MSE_wiv — > 1 means weak-IV robust wins
            ratio_vals = kiv_vals / np.maximum(wiv_vals, 1e-12)
            m = np.mean(ratio_vals)
            if len(ratio_vals) > 1:
                lo, hi = mean_ci95(ratio_vals)
                ratio_cis_lo.append(max(m - lo, 0))
                ratio_cis_hi.append(max(hi - m, 0))
            else:
                ratio_cis_lo.append(0)
                ratio_cis_hi.append(0)
            ratios.append(m)

        ax.errorbar(iv_strengths, ratios, yerr=[ratio_cis_lo, ratio_cis_hi],
                     fmt='s-', capsize=4, color='C3', markersize=8)
        ax.axhline(1.0, color='gray', linestyle='--', alpha=0.5,
                    label='Parity (std KIV = robust)')
        ax.set_xlabel("IV Strength")
        ax.set_ylabel("MSE Ratio (Std KIV / Robust KIV)")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.set_yscale('log')
    fig.suptitle("When Does Weak-IV Robustness Help?\n(Ratio > 1 = robust wins)",
                 y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weakiv_synth_2_improvement_ratio.pdf"), dpi=150)
    plt.close(fig)
    heartbeat("  Plot 2: Improvement ratio ✓")

    # ── Plot 3: Identified Rank vs. IV Strength ──────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, agg, title in [
        (axes[0], sc_agg, "SinCos DGP"),
        (axes[1], rkhs_agg, "RKHS DGP"),
    ]:
        rank_means, rank_los, rank_his = [], [], []
        for ivs in iv_strengths:
            vals = np.array(agg[ivs]['identified_rank'])
            if len(vals) == 0:
                rank_means.append(np.nan)
                rank_los.append(0)
                rank_his.append(0)
                continue
            m = np.mean(vals)
            if len(vals) > 1:
                lo, hi = mean_ci95(vals)
                rank_los.append(max(m - lo, 0))
                rank_his.append(max(hi - m, 0))
            else:
                rank_los.append(0)
                rank_his.append(0)
            rank_means.append(m)

        ax.errorbar(iv_strengths, rank_means, yerr=[rank_los, rank_his],
                     fmt='D-', capsize=4, color='C4', markersize=8)
        ax.axhline(200, color='gray', linestyle='--', alpha=0.3,
                    label='Full rank (D_x=200)')
        ax.set_xlabel("IV Strength")
        ax.set_ylabel("Identified Rank")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("What Can We Learn? Identified Dimensions Drop Under Weak IV",
                 y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weakiv_synth_3_identified_rank.pdf"), dpi=150)
    plt.close(fig)
    heartbeat("  Plot 3: Identified rank ✓")

    # ── Plot 4: First-Stage F-statistic (sincos only) ────────────────────
    if 'f_stat' in sc_agg[iv_strengths[0]]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        f_means, f_los, f_his = [], [], []
        for ivs in iv_strengths:
            vals = np.array(sc_agg[ivs]['f_stat'])
            m = np.mean(vals)
            if len(vals) > 1:
                lo, hi = mean_ci95(vals)
                f_los.append(max(m - lo, 0))
                f_his.append(max(hi - m, 0))
            else:
                f_los.append(0)
                f_his.append(0)
            f_means.append(m)
        ax.errorbar(iv_strengths, f_means, yerr=[f_los, f_his],
                     fmt='o-', capsize=4, color='C5', markersize=8)
        ax.axhline(10.0, color='red', linestyle='--', alpha=0.5,
                    label='Stock & Yogo threshold (F=10)')
        ax.set_xlabel("IV Strength")
        ax.set_ylabel("First-Stage F-Statistic")
        ax.set_title("Instrument Relevance Diagnostic")
        ax.set_yscale('log')
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "weakiv_synth_4_f_statistic.pdf"), dpi=150)
        plt.close(fig)
        heartbeat("  Plot 4: F-statistic ✓")

    # ── Plot 5: Structural Fit Curves at Selected IV Strengths ───────────
    # Show actual function fits at weak (0.1) vs strong (1.0)
    fit_strengths = [s for s in [0.05, 0.1, 1.0] if s in sc_agg]
    if fit_strengths and sc_agg[fit_strengths[0]]['smse']:
        fig, axes = plt.subplots(1, len(fit_strengths),
                                  figsize=(5 * len(fit_strengths), 4.5),
                                  sharey=True)
        if len(fit_strengths) == 1:
            axes = [axes]
        for ax, ivs in zip(axes, fit_strengths):
            # Take first run's final predictions
            run0 = sc_agg[ivs]['smse'][0]
            x_eval = run0['x_eval']
            y_true = run0['y_true_grid']
            ax.plot(x_eval, y_true, 'k-', linewidth=2, label='True h(x)')
            for mk in ["kiv", "wiv"]:
                if mk in run0['final_preds']:
                    ax.plot(x_eval, run0['final_preds'][mk],
                            color=method_colors[mk], linestyle='--',
                            label=method_labels[mk])
            ax.set_xlabel("x")
            ax.set_title(f"IV Strength = {ivs}")
            ax.legend(fontsize=7)
        axes[0].set_ylabel("h(x)")
        fig.suptitle("Structural Function Estimates: Weak vs. Strong Instruments",
                     y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "weakiv_synth_5_fit_curves.pdf"), dpi=150)
        plt.close(fig)
        heartbeat("  Plot 5: Fit curves ✓")

    # ── Plot 6: MSE Learning Trajectories at Selected Strengths ──────────
    traj_strengths = [s for s in [0.1, 0.5, 1.0] if s in sc_agg]
    if traj_strengths:
        fig, axes = plt.subplots(1, len(traj_strengths),
                                  figsize=(5 * len(traj_strengths), 4.5),
                                  sharey=True)
        if len(traj_strengths) == 1:
            axes = [axes]
        for ax, ivs in zip(axes, traj_strengths):
            runs = sc_agg[ivs]['smse']
            eval_steps = runs[0]['eval_steps']
            for mk in ["kiv", "wiv", "naive"]:
                all_traj = np.array([r['smse'][mk] for r in runs])
                mean_t = np.nanmean(all_traj, axis=0)
                ax.plot(eval_steps, mean_t,
                        color=method_colors[mk], label=method_labels[mk])
                if all_traj.shape[0] > 1:
                    lo_t = np.nanpercentile(all_traj, 10, axis=0)
                    hi_t = np.nanpercentile(all_traj, 90, axis=0)
                    ax.fill_between(eval_steps, lo_t, hi_t,
                                    alpha=0.15, color=method_colors[mk])
            ax.set_xlabel("Sample t")
            ax.set_title(f"IV Strength = {ivs}")
            ax.set_yscale('log')
        axes[0].set_ylabel("Structural MSE")
        axes[0].legend(fontsize=7)
        fig.suptitle("SinCos: MSE Learning Trajectories", y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "weakiv_synth_6_trajectories.pdf"), dpi=150)
        plt.close(fig)
        heartbeat("  Plot 6: Trajectories ✓")

    heartbeat(f"  All synthetic weak-IV plots saved to {outdir}")

    # ── Persist results to experiment store ──────────────────────────────
    for dgp_name, agg in [("sincos", sc_agg), ("rkhs", rkhs_agg)]:
        for ivs in iv_strengths:
            if ivs not in agg:
                continue
            entry = agg[ivs]
            save_data = {
                "mse_kiv": np.array(entry["mse_kiv"]),
                "mse_wiv": np.array(entry["mse_wiv"]),
                "mse_naive": np.array(entry["mse_naive"]),
                "mse_liniv": np.array(entry["mse_liniv"]),
                "identified_rank": np.array(entry["identified_rank"]),
            }
            if "f_stat" in entry:
                save_data["f_stat"] = np.array(entry["f_stat"])
            # Save per-run MSE trajectories (eval_steps + smse dicts)
            if entry["smse"]:
                save_data["eval_steps"] = np.array(entry["smse"][0]["eval_steps"])
                for mk in ["naive", "liniv", "kiv", "wiv"]:
                    traj = [r["smse"][mk] for r in entry["smse"]]
                    save_data[f"smse_{mk}"] = np.array(traj)
            save_experiment(
                experiment=f"weak_iv_synthetic_{dgp_name}",
                config={"iv_strength": ivs, "rho": rho, "T": T, "n_runs": n_runs,
                        "seed": seed},
                data=save_data,
                metadata={"outdir": outdir},
            )

    return {'sincos': sc_agg, 'rkhs': rkhs_agg}


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Synthetic Weak-IV Experiment")
    parser.add_argument("--outdir", default="results_weak_iv_synth")
    parser.add_argument("--T", type=int, default=2000)
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--rho", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--strengths", type=str, default="0.05,0.1,0.3,0.5,1.0",
                        help="Comma-separated IV strengths")
    args = parser.parse_args()

    strengths = tuple(float(s) for s in args.strengths.split(","))

    heartbeat("=" * 60)
    heartbeat("Synthetic Weak-IV Robust Kernel-IV Experiment")
    heartbeat("=" * 60)
    t0 = time.time()

    exp_weak_iv_synthetic(
        outdir=args.outdir,
        T=args.T,
        iv_strengths=strengths,
        rho=args.rho,
        n_runs=args.runs,
        seed=args.seed,
        max_workers=args.workers,
    )

    heartbeat(f"Done in {time.time() - t0:.1f}s")
