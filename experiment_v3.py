#!/usr/bin/env python3
"""
Experiment v3 — FIXED evaluation protocol
==========================================

ROOT CAUSE of Naive outperforming (2 bugs):

BUG 1: sigma_eta=0 in original DGP  →  NO confounding in Y at all!
BUG 2: Evaluating Naive at (X_clean, Z) where X_clean = g(Z)
       The confounding bias = (σ_η·ρ/σ_ε)·(X_obs - g(Z))
       At X_clean = g(Z), this is identically ZERO!

FIX:
  - sigma_eta > 0 always (structural confounding)
  - Evaluate Naive on NOISY test set (X_obs_test, Z_test)
    while IV methods predict from Z_test only
  - Also evaluate ALL methods on interventional grid:
    h_true(x) vs h_hat(x) for x ∈ grid (structural MSE)

Also adds: DFIV (online), Sieve IV, d_eff, log-scale, p-values, R².
"""

from __future__ import annotations
import os, sys, math, time, warnings
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings('ignore')

# ── Progress ─────────────────────────────────────────────────────
def make_progress():
    try:
        from tqdm.auto import tqdm as _tqdm
    except ImportError:
        try:
            from tqdm import tqdm as _tqdm
        except ImportError:
            _tqdm = None
    if _tqdm is None:
        return (lambda it, **kw: it), (lambda msg: print(msg, flush=True))
    def pbar(it, **kw):
        kw.setdefault("dynamic_ncols", True); kw.setdefault("leave", True)
        kw.setdefault("file", sys.stderr); kw["disable"] = False
        return _tqdm(it, **kw)
    def hb(msg):
        try: _tqdm.write(msg)
        except: print(msg, flush=True)
    return pbar, hb

pbar, heartbeat = make_progress()
def set_seed(s): np.random.seed(s)
def ensure_dir(p): os.makedirs(p, exist_ok=True)


# ══════════════════════════════════════════════════════════════════
# Random Fourier Features
# ══════════════════════════════════════════════════════════════════
@dataclass
class RFF:
    input_dim: int; n_features: int; sigma: float; rng: np.random.Generator
    def __post_init__(self):
        self.W = self.rng.normal(0., 1./self.sigma, (self.n_features, self.input_dim))
        self.b = self.rng.uniform(0., 2*np.pi, (self.n_features,))
    def phi(self, x):
        return np.sqrt(2./self.n_features) * np.cos(self.W @ np.asarray(x).reshape(-1) + self.b)


# ══════════════════════════════════════════════════════════════════
# Online Ridge
# ══════════════════════════════════════════════════════════════════
class OnlineRidge:
    def __init__(self, d, lam=1.0):
        self.d = d; self.lam = lam
        self.A = lam * np.eye(d); self.b_vec = np.zeros(d); self._w = None
    def update(self, phi, y):
        phi = np.asarray(phi).reshape(self.d)
        self.A += np.outer(phi, phi)
        self.b_vec += phi * float(y)
        self._w = None
    def w(self):
        if self._w is None: self._w = np.linalg.solve(self.A, self.b_vec)
        return self._w
    def predict(self, phi): return float(self.w() @ np.asarray(phi).reshape(self.d))
    def var_proxy(self, phi):
        phi = np.asarray(phi).reshape(self.d)
        return float(phi @ np.linalg.solve(self.A, phi))


# ══════════════════════════════════════════════════════════════════
# Online Linear IV (2SLS)
# ══════════════════════════════════════════════════════════════════
class OnlineLinearIV:
    def __init__(self, dz, dx, lam1=1., lam2=1.):
        self.dz, self.dx = dz, dx
        self.Szz = lam1*np.eye(dz); self.Szx = np.zeros((dz, dx))
        self.Sxx = lam2*np.eye(dx); self.Sxy = np.zeros(dx)
        self._Pi = self._beta = None
    def update(self, z, x, y):
        z = np.asarray(z).reshape(self.dz); x = np.asarray(x).reshape(self.dx)
        self.Szz += np.outer(z,z); self.Szx += np.outer(z,x)
        self.Sxx += np.outer(x,x); self.Sxy += x*float(y)
        self._Pi = self._beta = None
    def Pi(self):
        if self._Pi is None: self._Pi = np.linalg.solve(self.Szz, self.Szx)
        return self._Pi
    def beta(self):
        if self._beta is None: self._beta = np.linalg.solve(self.Sxx, self.Sxy)
        return self._beta
    def predict_y_from_z(self, z):
        return float(self.beta() @ (np.asarray(z).reshape(self.dz) @ self.Pi()))
    def predict_y_from_x(self, x):
        return float(self.beta() @ np.asarray(x).reshape(self.dx))
    def var_proxy_from_x(self, x):
        x = np.asarray(x).reshape(self.dx)
        return float(x @ np.linalg.solve(self.Sxx, x))


# ══════════════════════════════════════════════════════════════════
# Online Kernel-IV (RFF-2SLS)
# ══════════════════════════════════════════════════════════════════
class OnlineKIV_RFF:
    def __init__(self, dz, rff_z, rff_x, lam1=1., lam2=1.):
        self.dz = dz; self.rff_z = rff_z; self.rff_x = rff_x
        self.Dz = rff_z.n_features; self.Dx = rff_x.n_features
        self.stage1 = [OnlineRidge(self.Dz, lam1) for _ in range(self.Dx)]
        self.stage2 = OnlineRidge(self.Dx, lam2)

    def update(self, z, x, y):
        z = np.asarray(z).reshape(self.dz); x = np.asarray(x).reshape(-1)
        phi_z = self.rff_z.phi(z); phi_x = self.rff_x.phi(x)
        for k in range(self.Dx):
            self.stage1[k].update(phi_z, float(phi_x[k]))
        phi_x_hat = self._phi_hat(z)
        self.stage2.update(phi_x_hat, float(y))

    def _phi_hat(self, z):
        phi_z = self.rff_z.phi(np.asarray(z).reshape(self.dz))
        return np.array([m.predict(phi_z) for m in self.stage1])

    def predict_y_from_z(self, z):
        return self.stage2.predict(self._phi_hat(z))

    def predict_y_from_x(self, x):
        """Structural prediction at hypothetical x (bypasses first stage)."""
        return self.stage2.predict(self.rff_x.phi(np.asarray(x).reshape(-1)))

    def ucb_from_x(self, x, beta):
        phi = self.rff_x.phi(np.asarray(x).reshape(-1))
        mu = self.stage2.predict(phi)
        s2 = self.stage2.var_proxy(phi)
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

    def ucb_from_x(self, x, beta):
        px = self.phi_x(x)
        mu = self.stage2.predict(px)
        s2 = self.stage2.var_proxy(px)
        return float(mu + beta * math.sqrt(max(s2, 1e-12)))

    def d_eff(self, lam=None):
        """Effective dimension: d_eff = tr(A(A+λI)^{-1})."""
        A = self.stage2.A.copy()
        if lam is None: lam = self.stage2.lam
        # A already includes λI from init, so data part is A - λI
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
    Key difference from KIV: DFIV learns a *linear map* between feature spaces
    rather than per-component regressions.
    """
    def __init__(self, dz, dx, D_z=200, D_x=200, sigma_z=1., sigma_x=0.5,
                 lam1=1., lam2=1., rng=None):
        if rng is None: rng = np.random.default_rng(0)
        self.dz = dz; self.dx = dx
        self.rff_z = RFF(dz, D_z, sigma_z, rng)
        self.rff_x = RFF(dx, D_x, sigma_x, rng)
        self.Dz = D_z; self.Dx = D_x
        # Stage 1: learn Π s.t. φ_x ≈ Π^T φ_z
        self.Szz = lam1 * np.eye(D_z)
        self.Szx = np.zeros((D_z, D_x))
        # Stage 2: learn β s.t. Y ≈ β^T φ̂_x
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

    def ucb_from_x(self, x, beta):
        phi_x = self.rff_x.phi(np.asarray(x).reshape(self.dx))
        mu = self.stage2.predict(phi_x)
        s2 = self.stage2.var_proxy(phi_x)
        return float(mu + beta * math.sqrt(max(s2, 1e-12)))


# ══════════════════════════════════════════════════════════════════
# Online Representation IV (simplified CBRL.CIV idea)
# ══════════════════════════════════════════════════════════════════
class OnlineReprIV:
    """
    Representation learning IV (inspired by CBRL.CIV, Wu et al. 2022).
    Learns a lower-dim representation of Z, then does 2SLS in that space.
    Online version: use random projection as representation, then ridge 2SLS.
    """
    def __init__(self, dz, dx, repr_dim=32, lam1=1., lam2=1., rng=None):
        if rng is None: rng = np.random.default_rng(0)
        self.dz = dz; self.dx = dx; self.repr_dim = repr_dim
        # Random projection for Z representation
        self.W_repr = rng.normal(0, 1./np.sqrt(repr_dim), (repr_dim, dz))
        self.b_repr = rng.uniform(0, 2*np.pi, repr_dim)
        # 2SLS in representation space
        self.stage1 = OnlineRidge(repr_dim, lam1)  # Z_repr -> X
        self.stage2 = OnlineRidge(repr_dim, lam2)  # X_hat_repr -> Y

    def _repr_z(self, z):
        z = np.asarray(z).reshape(self.dz)
        return np.tanh(self.W_repr @ z + self.b_repr)

    def update(self, z, x, y):
        z_r = self._repr_z(z)
        x_val = float(np.asarray(x).reshape(-1)[0])
        self.stage1.update(z_r, x_val)
        x_hat = self.stage1.predict(z_r)
        # Use z_repr as features in stage 2 (x_hat as scaling)
        self.stage2.update(z_r * x_hat, float(y))

    def predict_y_from_z(self, z):
        z_r = self._repr_z(z)
        x_hat = self.stage1.predict(z_r)
        return self.stage2.predict(z_r * x_hat)

    def predict_y_from_x(self, x):
        # Cannot cleanly predict from x alone — use as proxy
        return 0.0  # placeholder


# ══════════════════════════════════════════════════════════════════
# DGP: Sin/Cos mixture — KERNEL >> SIEVE
# ══════════════════════════════════════════════════════════════════
def make_sincos_f():
    """h(x) = sum of sin/cos at two frequency levels."""
    def f(x):
        x = float(np.asarray(x).reshape(-1)[0])
        return (0.5*x
                + 0.8*np.sin(2*np.pi*x) + 0.4*np.cos(4*np.pi*x)
                + 0.3*np.sin(8*np.pi*x) + 0.2*np.cos(12*np.pi*x))
    return f

def make_sincos_g():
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


# ══════════════════════════════════════════════════════════════════
# EVALUATION PROTOCOL (FIXED)
# ══════════════════════════════════════════════════════════════════

def eval_structural_mse(methods, h_true, x_grid):
    """
    CORRECT evaluation: structural MSE on interventional grid.
    For each x in x_grid, compute |h_true(x) - h_hat(x)|^2.
    This exposes confounding bias because x is NOT tied to any Z.
    """
    y_true = np.array([h_true(xi) for xi in x_grid])
    results = {}
    for name, (model, predict_fn) in methods.items():
        y_pred = np.array([predict_fn(model, xi) for xi in x_grid])
        results[name] = {
            'mse': float(np.mean((y_true - y_pred)**2)),
            'r2': float(1 - np.sum((y_true - y_pred)**2) / max(np.sum((y_true - np.mean(y_true))**2), 1e-12)),
            'y_pred': y_pred,
        }
    return results, y_true


def eval_observational_mse(methods, Z_test, X_obs_test, Y_clean_test):
    """
    Observational evaluation: methods predict from what they naturally use.
    IV methods: predict from Z_test
    Naive: predicts from (X_obs_test, Z_test) — the confounding bias shows up here.
    """
    results = {}
    for name, (model, predict_fn) in methods.items():
        y_pred = np.array([predict_fn(model, Z_test[i], X_obs_test[i])
                           for i in range(len(Z_test))])
        results[name] = float(np.mean((Y_clean_test - y_pred)**2))
    return results


# ══════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════

def paired_pvalue(a, b):
    if len(a) < 3: return 1.0
    _, p = stats.ttest_rel(a, b)
    return float(p)

def annotate_p(ax, p, x, y, fs=9):
    s = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else "†" if p<0.1 else ""
    ax.annotate(f"p={p:.3f}{s}", xy=(x,y), fontsize=fs, color='darkred',
                ha='center', va='bottom', fontweight='bold')

def compute_r2(yt, yp):
    ss_res = np.sum((yt-yp)**2); ss_tot = np.sum((yt-np.mean(yt))**2)
    return 1 - ss_res/max(ss_tot, 1e-12)


# ══════════════════════════════════════════════════════════════════
# EXPERIMENT: Sin/Cos regression with CORRECT evaluation
# ══════════════════════════════════════════════════════════════════

def exp_sincos(outdir, T=2000, rho=0.7, n_runs=8, seed=42):
    ensure_dir(outdir)
    h_true = make_sincos_f()
    g_true = make_sincos_g()
    dz, dx = 1, 1

    # Interventional evaluation grid (NOT tied to any Z)
    x_eval = np.linspace(-1.0, 1.0, 200)

    # Also generate a noisy test set for observational eval
    rng_test = np.random.default_rng(777)
    n_test = 500
    Z_test = rng_test.normal(size=(n_test, 1))
    X_clean_test = np.array([g_true(Z_test[i, 0]) for i in range(n_test)]).reshape(-1, 1)
    u_test = rng_test.normal(size=n_test)
    X_obs_test = X_clean_test + 0.3 * u_test.reshape(-1, 1)   # noisy!
    Y_clean_test = np.array([h_true(X_clean_test[i, 0]) for i in range(n_test)])

    # RFF params
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.4
    lam1, lam2 = 0.5, 0.5

    method_names = ["naive", "liniv", "kiv", "sieve", "dfiv"]
    colors = {"naive":"#d62728", "liniv":"#ff7f0e", "kiv":"#2ca02c",
              "sieve":"#9467bd", "dfiv":"#8c564b"}
    labels = {"naive":"Naive (X,Z)", "liniv":"Linear IV", "kiv":"Kernel-IV (RFF)",
              "sieve":"Sieve IV (poly-4)", "dfiv":"DFIV (RFF)"}

    eval_every = max(50, T // 50)
    steps = sorted(set(list(range(0, T, eval_every)) + [T - 1]))

    # Storage
    structural_mse_ts = {k: [] for k in method_names}   # interventional MSE over time
    observ_mse_ts = {k: [] for k in method_names}       # observational MSE over time
    final_struct_mse = {k: [] for k in method_names}
    final_r2 = {k: [] for k in method_names}
    final_preds = {k: [] for k in method_names}          # on x_eval grid
    sieve_deff_vals = []

    for r in pbar(range(n_runs), desc=f"SinCos ρ={rho:.1f}"):
        Z, X_obs, Y, X_clean = generate_sincos(T, rho=rho, sigma_eta=0.5, seed=seed+1000*r)
        rng = np.random.default_rng(seed + 999 + r)

        rff_z = RFF(dz, D_z, sigma_z, rng)
        rff_x = RFF(dx, D_x, sigma_x, rng)
        rff_xz = RFF(dx + dz, D_x, sigma_x, rng)  # for naive

        naive = OnlineRidge(D_x, lam2)
        liniv = OnlineLinearIV(dz, dx, lam1, lam2)
        kiv   = OnlineKIV_RFF(dz, rff_z, rff_x, lam1, lam2)
        sieve = OnlineSieveIV(dz, dx, degree=4, lam1=lam1, lam2=lam2)
        dfiv  = OnlineDFIV(dz, dx, D_z, D_x, sigma_z, sigma_x, lam1, lam2, rng)

        smse = {k: np.zeros(len(steps)) for k in method_names}
        omse = {k: np.zeros(len(steps)) for k in method_names}
        si = 0

        for t in range(T):
            # Train all methods
            xz = np.concatenate([X_obs[t], Z[t]])
            naive.update(rff_xz.phi(xz), Y[t])
            liniv.update(Z[t], X_obs[t], Y[t])
            kiv.update(Z[t], X_obs[t], Y[t])
            sieve.update(Z[t], X_obs[t], Y[t])
            dfiv.update(Z[t], X_obs[t], Y[t])

            if t in steps:
                # === STRUCTURAL MSE (interventional, on x_grid) ===
                y_true_grid = np.array([h_true(xi) for xi in x_eval])

                # Naive: predict_y_from_x requires feeding (x, z)
                # But for interventional eval, there is NO z.
                # We average over Z_test to marginalize:
                # h_naive(x) = E_z[ naive.predict(φ(x, z)) ]
                pred_naive_struct = np.zeros(len(x_eval))
                n_mc = 50  # Monte Carlo samples
                z_mc = rng_test.normal(size=n_mc)
                for ix, xi in enumerate(x_eval):
                    vals = [naive.predict(rff_xz.phi(np.array([xi, z_mc[j]])))
                            for j in range(n_mc)]
                    pred_naive_struct[ix] = np.mean(vals)

                pred_liniv_struct = np.array([liniv.predict_y_from_x(np.array([xi]))
                                              for xi in x_eval])
                pred_kiv_struct = np.array([kiv.predict_y_from_x(np.array([xi]))
                                            for xi in x_eval])
                pred_sieve_struct = np.array([sieve.predict_y_from_x(np.array([xi]))
                                              for xi in x_eval])
                pred_dfiv_struct = np.array([dfiv.predict_y_from_x(np.array([xi]))
                                             for xi in x_eval])

                for key, pred in [("naive", pred_naive_struct),
                                  ("liniv", pred_liniv_struct),
                                  ("kiv", pred_kiv_struct),
                                  ("sieve", pred_sieve_struct),
                                  ("dfiv", pred_dfiv_struct)]:
                    smse[key][si] = np.mean((y_true_grid - pred)**2)

                # === OBSERVATIONAL MSE (with noisy test set) ===
                for key, pred_fn in [
                    ("naive", lambda i: naive.predict(
                        rff_xz.phi(np.concatenate([X_obs_test[i].ravel(), Z_test[i].ravel()])))),
                    ("liniv", lambda i: liniv.predict_y_from_z(Z_test[i])),
                    ("kiv",   lambda i: kiv.predict_y_from_z(Z_test[i])),
                    ("sieve", lambda i: sieve.predict_y_from_z(Z_test[i])),
                    ("dfiv",  lambda i: dfiv.predict_y_from_z(Z_test[i])),
                ]:
                    preds = np.array([pred_fn(i) for i in range(n_test)])
                    omse[key][si] = np.mean((Y_clean_test - preds)**2)

                si += 1

        for k in method_names:
            structural_mse_ts[k].append(smse[k])
            observ_mse_ts[k].append(omse[k])
            final_struct_mse[k].append(smse[k][-1])

        # Final structural predictions on x_eval
        y_true_grid = np.array([h_true(xi) for xi in x_eval])
        # KIV structural
        pred_k = np.array([kiv.predict_y_from_x(np.array([xi])) for xi in x_eval])
        # Sieve structural
        pred_s = np.array([sieve.predict_y_from_x(np.array([xi])) for xi in x_eval])
        # LinIV structural
        pred_l = np.array([liniv.predict_y_from_x(np.array([xi])) for xi in x_eval])
        # DFIV structural
        pred_d = np.array([dfiv.predict_y_from_x(np.array([xi])) for xi in x_eval])
        # Naive: MC marginalization
        pred_n = np.zeros(len(x_eval))
        z_mc = rng_test.normal(size=50)
        for ix, xi in enumerate(x_eval):
            pred_n[ix] = np.mean([naive.predict(rff_xz.phi(np.array([xi, z_mc[j]])))
                                  for j in range(50)])

        for key, pred in [("naive", pred_n), ("liniv", pred_l),
                          ("kiv", pred_k), ("sieve", pred_s), ("dfiv", pred_d)]:
            final_r2[key].append(compute_r2(y_true_grid, pred))
            final_preds[key].append(pred)

        sieve_deff_vals.append(sieve.d_eff())

        if (r+1) % 2 == 0:
            heartbeat(f"  Run {r+1}: struct MSE  naive={smse['naive'][-1]:.4f}  "
                      f"kiv={smse['kiv'][-1]:.4f}  sieve={smse['sieve'][-1]:.4f}")

    # ──────────────────────────────────────────────────────────────
    # PLOTS
    # ──────────────────────────────────────────────────────────────

    x_steps = np.array([s + 1 for s in steps])

    def ms(curves):
        A = np.stack(curves); return A.mean(0), A.std(0)

    # ─── 1. Structural MSE over time (LOG) ───────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    for k in method_names:
        m, s = ms(structural_mse_ts[k])
        ax.semilogy(x_steps, m, label=labels[k], color=colors[k], lw=2)
        ax.fill_between(x_steps, np.maximum(m-s, 1e-6), m+s, alpha=0.12, color=colors[k])
    ax.set_xlabel("t (samples)", fontsize=12)
    ax.set_ylabel("Structural MSE (log)", fontsize=12)
    ax.set_title(f"Sin/Cos DGP — Interventional Eval — ρ={rho:.1f}, σ_η=0.5", fontsize=13)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3, which='both')
    # p-values
    pv_txt = []
    for other in ["naive", "sieve", "liniv", "dfiv"]:
        p = paired_pvalue(final_struct_mse["kiv"], final_struct_mse[other])
        s = "***" if p<0.01 else "**" if p<0.05 else "*" if p<0.1 else ""
        pv_txt.append(f"KIV vs {labels[other]}: p={p:.4f}{s}")
    ax.text(0.02, 0.02, "\n".join(pv_txt), transform=ax.transAxes, fontsize=8,
            va='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"sincos_structural_mse_rho{rho:.1f}.png"), dpi=200)
    plt.close(fig)

    # ─── 2. Observational MSE over time (LOG) ───────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    for k in method_names:
        m, s = ms(observ_mse_ts[k])
        ax.semilogy(x_steps, m, label=labels[k], color=colors[k], lw=2)
        ax.fill_between(x_steps, np.maximum(m-s, 1e-6), m+s, alpha=0.12, color=colors[k])
    ax.set_xlabel("t"); ax.set_ylabel("Observational MSE (log)")
    ax.set_title(f"Observational Eval (Naive uses X_obs) — ρ={rho:.1f}", fontsize=13)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"sincos_obs_mse_rho{rho:.1f}.png"), dpi=200)
    plt.close(fig)

    # ─── 3. R² bar chart ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    r2m = [np.mean(final_r2[k]) for k in method_names]
    r2s = [np.std(final_r2[k]) for k in method_names]
    xp = np.arange(len(method_names))
    bars = ax.bar(xp, r2m, yerr=r2s, capsize=5,
                  color=[colors[k] for k in method_names], alpha=0.8)
    for i, (m, s) in enumerate(zip(r2m, r2s)):
        ax.text(i, max(m + s + 0.02, m + 0.02), f"{m:.3f}", ha='center', fontsize=10, fontweight='bold')
    ax.set_xticks(xp); ax.set_xticklabels([labels[k] for k in method_names], rotation=15)
    ax.set_ylabel("R² (structural)", fontsize=12)
    ax.set_title(f"Structural R² — Sin/Cos DGP — ρ={rho:.1f}", fontsize=13)
    ax.set_ylim([min(-0.5, min(r2m) - 0.2), 1.05])
    ax.axhline(y=0, color='gray', ls='--', alpha=0.5)
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"sincos_r2_rho{rho:.1f}.png"), dpi=200)
    plt.close(fig)

    # ─── 4. True vs estimated curves ────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    y_true_grid = np.array([h_true(xi) for xi in x_eval])
    ax.plot(x_eval, y_true_grid, 'k-', lw=2.5, label='True h(x)', zorder=5)
    for k in method_names:
        P = np.stack(final_preds[k])
        mean_pred = P.mean(0)
        ax.plot(x_eval, mean_pred, '--', color=colors[k], lw=1.5, label=labels[k], alpha=0.8)
    ax.set_xlabel("x (interventional)", fontsize=12)
    ax.set_ylabel("h(x)", fontsize=12)
    ax.set_title("True vs Estimated Structural Function (mean over runs)", fontsize=13)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"sincos_curves_rho{rho:.1f}.png"), dpi=200)
    plt.close(fig)

    # ─── 5. Bias-Variance (LOG) ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    bias2_vals, var_vals = [], []
    y_true_grid = np.array([h_true(xi) for xi in x_eval])
    for k in method_names:
        P = np.stack(final_preds[k])  # (n_runs, n_grid)
        mu = P.mean(0)
        bias2_vals.append(np.mean((mu - y_true_grid)**2))
        var_vals.append(np.mean(P.var(0)))
    xp = np.arange(len(method_names))
    ax.bar(xp - 0.15, np.maximum(bias2_vals, 1e-8), 0.3, label='Bias²', color='steelblue')
    ax.bar(xp + 0.15, np.maximum(var_vals, 1e-8), 0.3, label='Variance', color='coral')
    ax.set_yscale('log')
    ax.set_xticks(xp); ax.set_xticklabels([labels[k] for k in method_names], rotation=15)
    ax.set_ylabel("Decomposition (log)")
    ax.set_title(f"Bias²–Variance (structural, ρ={rho:.1f})", fontsize=13)
    ax.legend(); ax.grid(True, alpha=0.3, which='both', axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"sincos_biasvar_rho{rho:.1f}.png"), dpi=200)
    plt.close(fig)

    # ─── 6. Final MSE bar (LOG) with p-values ───────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    fm = [np.mean(final_struct_mse[k]) for k in method_names]
    fs = [np.std(final_struct_mse[k]) for k in method_names]
    bars = ax.bar(xp, fm, yerr=fs, capsize=5,
                  color=[colors[k] for k in method_names], alpha=0.8)
    ax.set_yscale('log')
    for i, k in enumerate(method_names):
        if k != "kiv":
            p = paired_pvalue(final_struct_mse["kiv"], final_struct_mse[k])
            annotate_p(ax, p, i, fm[i] + fs[i])
    ax.set_xticks(xp); ax.set_xticklabels([labels[k] for k in method_names], rotation=15)
    ax.set_ylabel("Structural MSE (log)"); ax.set_title(f"Final MSE (ρ={rho:.1f})")
    ax.grid(True, alpha=0.3, which='both', axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"sincos_final_mse_bar_rho{rho:.1f}.png"), dpi=200)
    plt.close(fig)

    # ─── Print summary ──────────────────────────────────────────
    heartbeat(f"\n{'='*75}")
    heartbeat(f"SIN/COS RESULTS  ρ={rho}, T={T}, n_runs={n_runs}, σ_η=0.5")
    heartbeat(f"{'='*75}")
    heartbeat(f"{'Method':<22} {'Struct MSE':<18} {'R²':<12} {'p vs KIV':<14}")
    heartbeat(f"{'-'*66}")
    for k in method_names:
        mm = np.mean(final_struct_mse[k]); ss = np.std(final_struct_mse[k])
        r2 = np.mean(final_r2[k])
        if k == "kiv": ps = "—"
        else:
            p = paired_pvalue(final_struct_mse["kiv"], final_struct_mse[k])
            ps = f"{p:.4f}" + ("***" if p<0.01 else "**" if p<0.05 else "*" if p<0.1 else "")
        heartbeat(f"{labels[k]:<22} {mm:.4f} ± {ss:.4f}   {r2:+.3f}      {ps}")
    heartbeat(f"\nSieve d_eff = {np.mean(sieve_deff_vals):.2f} ± {np.std(sieve_deff_vals):.2f}")
    heartbeat(f"{'='*75}\n")

    return {
        'structural_mse': final_struct_mse,
        'r2': final_r2,
        'sieve_deff': sieve_deff_vals,
    }


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    outdir = "./figs_v3"
    ensure_dir(outdir)
    set_seed(0)

    heartbeat("=" * 75)
    heartbeat("EXPERIMENT v3 — FIXED EVALUATION PROTOCOL")
    heartbeat("")
    heartbeat("BUG 1 FIX: sigma_eta=0.5 (was 0!)")
    heartbeat("BUG 2 FIX: Interventional eval on x-grid (not X_clean=g(Z))")
    heartbeat("           Naive marginalized over Z via Monte Carlo")
    heartbeat("")
    heartbeat("Methods: Naive, Linear IV, Kernel-IV, Sieve IV, DFIV")
    heartbeat("=" * 75)

    results = exp_sincos(outdir, T=2000, rho=0.7, n_runs=8, seed=42)

    heartbeat("\n[DONE] All plots saved to " + outdir)


if __name__ == "__main__":
    main()
