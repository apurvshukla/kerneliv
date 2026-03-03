#!/usr/bin/env python3
"""
Kernel-IV Q-Learning on Sepsis MDP — Management Science Experiment 8
=====================================================================

Adapts the Oberst & Sontag (ICML 2019) sepsis simulator for online
Kernel-IV estimation under endogeneity caused by an unobserved confounder
(diabetes status).

Model:
    - State s_t: 4 vital signs + 3 treatment flags (7-dim continuous vector)
    - Action a_t: 8 discrete treatments (antibiotics × ventilation × vasopressors)
    - Hidden U: diabetes status (binary) — affects transitions AND behavior policy
    - Instrument Z_t: physician prescribing tendency (shifts action probs, no
      direct effect on patient physiology)
    - Endogeneity: behavior policy conditions on U → a_t correlated with
      unobserved factors → biased Q-estimates

Algorithm: Kernel-IV Q-learning
    - 8 Kernel-IV models (one per action), mapping state → Q-value
    - UCB exploration over 8 actions
    - Bellman target: y_t = r_t + γ max_a Q̂(s_{t+1}, a)
    - IV correction debiases Q-estimates from diabetes confounding

References:
    [1] Oberst & Sontag, "Counterfactual Off-Policy Evaluation with
        Gumbel-Max Structural Causal Models", ICML 2019
    [2] Kausik et al., "Offline Policy Evaluation and Optimization
        under Confounding", NeurIPS 2022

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

# Import shared components from main experiment module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_ms_revised import (
    RFF, MultiScaleRFF, OnlineRidge, OnlineLinearIV, OnlineKIV_RFF,
    OnlineSieveIV, mean_ci95, heartbeat, ensure_dir, set_seed, _worker_init,
)
from baselines_iv import RepresentationIV, ControlFunctionIV
from dfiv_proper import ProperDFIV

import gc
import torch


# =============================================================================
# Paper-quality style constants
# =============================================================================
_PAPER_STYLE = {
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'figure.titlesize': 13,
    'lines.linewidth': 1.5,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
}

# Unified color palette across ALL sepsis figures
METHOD_COLORS = {
    "behavior": "#7f7f7f",    # gray
    "random":   "#bcbd22",    # olive
    "naive":    "#1f77b4",    # blue
    "liniv":    "#ff7f0e",    # orange
    "kiv":      "#2ca02c",    # green
    "cfiv":     "#d62728",    # red
    "repriv":   "#9467bd",    # purple
    "dfiv":     "#8c564b",    # brown
}

METHOD_LABELS = {
    "behavior": "Behavior (confounded)",
    "random":   "Random",
    "naive":    "Naive Q-learning",
    "liniv":    "Linear IV",
    "kiv":      "Kernel-IV",
    "cfiv":     "Control Function",
    "repriv":   "Repr. IV",
    "dfiv":     "Deep Feature IV",
}

# Line styles for B&W printing compatibility
METHOD_LINESTYLES = {
    "behavior": (0, (3, 1, 1, 1)),  # dash-dot-dot
    "random":   (0, (1, 2)),         # dotted
    "naive":    "solid",
    "liniv":    (0, (5, 2)),         # dashed
    "kiv":      "solid",
    "cfiv":     (0, (3, 2)),         # dashed (different)
    "repriv":   (0, (1, 1)),         # fine dots
    "dfiv":     (0, (5, 1, 1, 1)),   # dash-dot
}

METHOD_LINEWIDTHS = {
    "behavior": 1.8,
    "random":   1.2,
    "naive":    1.5,
    "liniv":    1.5,
    "kiv":      2.2,   # thickest — our method
    "cfiv":     1.5,
    "repriv":   1.3,
    "dfiv":     1.3,
}


def _apply_paper_style():
    """Apply publication-quality matplotlib defaults."""
    plt.rcParams.update(_PAPER_STYLE)


# =============================================================================
# Sepsis MDP Simulator (Oberst & Sontag 2019)
# =============================================================================

# --- State variable indices and levels ---
# Heart Rate:       3 levels (0=low, 1=normal, 2=high)
# Systolic BP:      3 levels (0=low, 1=normal, 2=high)
# Percent O2:       2 levels (0=low, 1=normal)
# Glucose:          5 levels (0=very_low, 1=low, 2=normal, 3=high, 4=very_high)
# Antibiotic on:    2 levels (0=off, 1=on)
# Vasopressor on:   2 levels (0=off, 1=on)
# Ventilation on:   2 levels (0=off, 1=on)
#
# Total observed states: 3 * 3 * 2 * 5 * 2 * 2 * 2 = 720
# With hidden diabetes:  720 * 2 = 1440
#
# Actions: 8 = 2^3 (each treatment toggled on/off independently)

N_HR = 3
N_SBP = 3
N_O2 = 2
N_GLUCOSE = 5
N_ANTIBIOTIC = 2
N_VASO = 2
N_VENT = 2

N_STATES_OBS = N_HR * N_SBP * N_O2 * N_GLUCOSE * N_ANTIBIOTIC * N_VASO * N_VENT  # 720
N_ACTIONS = 8  # 2^3

# State variable sizes for encoding/decoding
_STATE_SIZES = [N_HR, N_SBP, N_O2, N_GLUCOSE, N_ANTIBIOTIC, N_VASO, N_VENT]
_STATE_DIM = len(_STATE_SIZES)  # 7

# ── Precomputed lookup tables (avoid per-call computation) ──────────────────
_STATE_NORM = np.array([max(s - 1, 1) for s in _STATE_SIZES], dtype=np.float64)

# Action decode table: _ACTION_DECODE[a] = (antibiotic, vasopressor, ventilation)
_ACTION_DECODE = np.array(
    [((a >> 2) & 1, (a >> 1) & 1, a & 1) for a in range(N_ACTIONS)],
    dtype=np.int8
)

# Boolean masks for action properties (used in vectorized _confounded_action)
_AB_MASK = _ACTION_DECODE[:, 0].astype(bool)   # actions with antibiotic=1
_VA_MASK = _ACTION_DECODE[:, 1].astype(bool)   # actions with vasopressor=1
_VN_MASK = _ACTION_DECODE[:, 2].astype(bool)   # actions with ventilation=1


# =============================================================================
# Vectorized Online KIV (BatchFirstStage — ~10x faster than per-coordinate)
# =============================================================================

class BatchFirstStage:
    """
    Batched first-stage regression for OnlineKIV.

    Key insight: all D_x first-stage regressors share the SAME design matrix
    A = λI + Σ φ_z φ_z^T (because they all regress on the same φ_z features).
    Only the right-hand sides differ: b_k = Σ φ_z · φ_x[k].

    Instead of D_x separate (D_z × D_z) solves, we do ONE (D_z × D_z) matrix
    factorization and solve for all D_x right-hand sides simultaneously:
        W = A^{-1} B   where B = (D_z × D_x) matrix of stacked b-vectors

    This gives ~10-15x speedup for D_x=150 over separate OnlineRidge objects.
    """

    def __init__(self, D_z: int, D_x: int, lam: float = 1.0):
        self.D_z = D_z
        self.D_x = D_x
        self.lam = lam
        self.A = lam * np.eye(D_z)         # Shared design matrix (D_z × D_z)
        self.B = np.zeros((D_z, D_x))       # Stacked RHS (D_z × D_x)
        self._W = None                       # Cached weights (D_z × D_x)
        self._n_updates = 0

    def update(self, phi_z: np.ndarray, phi_x: np.ndarray) -> None:
        """Update with one observation: phi_z (D_z,), phi_x (D_x,)."""
        self.A += np.outer(phi_z, phi_z)     # One outer product (not D_x)
        self.B += np.outer(phi_z, phi_x)     # One outer product for all targets
        self._W = None                        # Invalidate cache
        self._n_updates += 1

    def W(self) -> np.ndarray:
        """Get weight matrix (D_z × D_x). Cached between updates."""
        if self._W is None:
            self._W = np.linalg.solve(self.A, self.B)  # ONE solve for all D_x
        return self._W

    def predict(self, phi_z: np.ndarray) -> np.ndarray:
        """Predict all D_x targets at once: returns (D_x,) vector."""
        return self.W().T @ phi_z  # (D_x, D_z) @ (D_z,) = (D_x,)


class FastOnlineKIV_RFF:
    """
    Optimized Online Kernel Instrumental Variables using BatchFirstStage.

    Same algorithm as OnlineKIV_RFF but ~10x faster for update() because
    the first stage uses a single shared A matrix instead of D_x separate ones.
    """

    def __init__(self, dz: int, rff_z, rff_s, lam1: float = 1.0, lam2: float = 1.0):
        self.dz = dz
        self.rff_z = rff_z
        self.rff_x = rff_s  # named rff_x for compatibility with OnlineKIV_RFF
        self.Dz = rff_z.n_features
        self.Dx = rff_s.n_features

        # Batched first stage (ONE matrix instead of Dx separate OnlineRidge)
        self.stage1 = BatchFirstStage(self.Dz, self.Dx, lam1)

        # Second stage: ridge regression on predicted φ̂_s
        self.stage2 = OnlineRidge(self.Dx, lam2)

    def update(self, z: np.ndarray, x: np.ndarray, y: float) -> None:
        """Update both stages with new observation."""
        phi_z = self.rff_z.phi(np.asarray(z).reshape(-1))
        phi_x = self.rff_x.phi(np.asarray(x).reshape(-1))

        # First stage: ONE batched update (not Dx separate updates)
        self.stage1.update(phi_z, phi_x)

        # Second stage: regress Y on predicted φ̂_x
        phi_x_hat = self.stage1.predict(phi_z)
        self.stage2.update(phi_x_hat, float(y))

    def predict_y_from_x(self, x: np.ndarray) -> float:
        """Structural prediction at any hypothetical x."""
        phi_x = self.rff_x.phi(np.asarray(x).reshape(-1))
        return self.stage2.predict(phi_x)

    def predict_phi_x_hat_from_z(self, z: np.ndarray) -> np.ndarray:
        """Predict φ̂_x from raw instruments z."""
        phi_z = self.rff_z.phi(np.asarray(z).reshape(self.dz))
        return self.stage1.predict(phi_z)

    def d_eff(self, cache_interval: int = 50) -> float:
        """Effective dimension (cached)."""
        n = self.stage2._n_updates
        if (not hasattr(self, '_d_eff_cache') or
                n - getattr(self, '_d_eff_last_n', 0) >= cache_interval):
            eigs = np.linalg.eigvalsh(self.stage2.A)
            lam = self.stage2.lam
            self._d_eff_cache = max(
                float(np.sum(1.0 - lam / np.maximum(eigs, lam + 1e-12))), 1.0)
            self._d_eff_last_n = n
        return self._d_eff_cache

    def beta_t(self, t: int, delta: float = 0.1, sigma_eta: float = 1.0,
               L_phi: float = 1.0) -> float:
        """UCB confidence width."""
        d = self.d_eff()
        lam = self.stage2.lam
        log_arg = (1.0 + t * L_phi**2 / (lam * d)) / delta
        b_t = d * sigma_eta**2 * math.log(max(log_arg, 1.0))
        return math.sqrt(max(b_t, 1e-12))


def _encode_state(hr, sbp, o2, glucose, antibiotic, vaso, vent):
    """Encode state tuple → integer index."""
    vals = [hr, sbp, o2, glucose, antibiotic, vaso, vent]
    idx = 0
    for v, sz in zip(vals, _STATE_SIZES):
        idx = idx * sz + v
    return idx


def _decode_state(idx):
    """Decode integer index → state tuple."""
    vals = []
    for sz in reversed(_STATE_SIZES):
        vals.append(idx % sz)
        idx //= sz
    return tuple(reversed(vals))


def _state_to_vector(state_tuple):
    """Convert state tuple to normalized continuous vector in [0, 1]^7."""
    return np.array(state_tuple, dtype=np.float64) / _STATE_NORM


def _decode_action(a):
    """Decode action index (0-7) → (antibiotic, vasopressor, ventilation) each 0/1."""
    return int(_ACTION_DECODE[a, 0]), int(_ACTION_DECODE[a, 1]), int(_ACTION_DECODE[a, 2])


def _count_abnormal(hr, sbp, o2, glucose):
    """Count number of abnormal vital signs."""
    abnormal = 0
    if hr != 1:       # HR not normal
        abnormal += 1
    if sbp != 1:      # SBP not normal
        abnormal += 1
    if o2 != 1:       # O2 not normal
        abnormal += 1
    if glucose != 2:  # glucose not normal
        abnormal += 1
    return abnormal


class SepsisMDP:
    """
    Sepsis MDP simulator following Oberst & Sontag (2019).

    Simulates ICU treatment decisions for sepsis patients. The state captures
    4 vital signs and 3 treatment flags. Diabetes status is a hidden confounder
    affecting transition dynamics (especially glucose and vasopressor response).

    Key dynamics:
        - Antibiotics: stabilize HR and SBP (50% if abnormal while on)
        - Ventilation: stabilize O2 (70% if low while on)
        - Vasopressors: increase SBP (70% non-diabetic, 40-90% diabetic),
          but also elevate glucose in diabetics (50%)
        - Baseline fluctuations: 10% for most vitals, 30% glucose in diabetics
        - Reward: -1 (≥3 abnormal), +1 (all normal + off treatment), 0 else
    """

    def __init__(self, diabetic: bool = False, seed: int = 0):
        self.diabetic = diabetic
        self.rng = np.random.default_rng(seed)
        self.state = None  # (hr, sbp, o2, glucose, antibiotic, vaso, vent)
        self._done = False

    def reset(self):
        """Reset to a random initial state (not terminal)."""
        # Sample initial vitals
        if self.diabetic:
            glucose_probs = [0.01, 0.05, 0.15, 0.60, 0.19]
        else:
            glucose_probs = [0.05, 0.15, 0.60, 0.15, 0.05]

        # Start with all treatments off
        for _ in range(100):  # rejection sampling to avoid starting terminal
            hr = self.rng.choice(N_HR, p=[0.15, 0.70, 0.15])
            sbp = self.rng.choice(N_SBP, p=[0.15, 0.70, 0.15])
            o2 = self.rng.choice(N_O2, p=[0.20, 0.80])
            glucose = self.rng.choice(N_GLUCOSE, p=glucose_probs)
            if _count_abnormal(hr, sbp, o2, glucose) < 3:
                break

        self.state = (hr, sbp, o2, glucose, 0, 0, 0)
        self._done = False
        return self.state

    def step(self, action: int):
        """
        Take action, return (next_state, reward, done).

        Actions are 3-bit: (antibiotic, vasopressor, ventilation).
        """
        if self._done:
            raise RuntimeError("Episode is done, call reset().")

        hr, sbp, o2, glucose, ab_on, va_on, vn_on = self.state
        act_ab, act_va, act_vn = _decode_action(action)

        # --- Apply treatment effects ---

        # Antibiotics → HR and SBP
        if act_ab:
            if hr == 2 and self.rng.random() < 0.50:   # high HR → normal
                hr = 1
            if hr == 0 and self.rng.random() < 0.50:   # low HR → normal
                hr = 1
            if sbp == 2 and self.rng.random() < 0.50:  # high SBP → normal
                sbp = 1
            if sbp == 0 and self.rng.random() < 0.50:  # low SBP → normal
                sbp = 1
        else:
            # Rebound effects on withdrawal
            if ab_on == 1:  # was on, now off
                if hr == 1 and self.rng.random() < 0.10:
                    hr = self.rng.choice([0, 2])
                if sbp == 1 and self.rng.random() < 0.10:
                    sbp = self.rng.choice([0, 2])

        # Ventilation → O2
        if act_vn:
            if o2 == 0 and self.rng.random() < 0.70:  # low O2 → normal
                o2 = 1
        else:
            if vn_on == 1:  # was on, now off
                if o2 == 1 and self.rng.random() < 0.10:
                    o2 = 0

        # Vasopressors → SBP (and glucose in diabetics)
        if act_va:
            if self.diabetic:
                # Diabetic: differential response by baseline
                if sbp == 0 and self.rng.random() < 0.90:
                    sbp = 1
                elif sbp == 1 and self.rng.random() < 0.50:
                    sbp = 2
                elif sbp == 2 and self.rng.random() < 0.40:
                    sbp = 2  # stays high
                # Vasopressors elevate glucose in diabetics
                if glucose < 4 and self.rng.random() < 0.50:
                    glucose = min(glucose + 1, 4)
            else:
                # Non-diabetic: stronger BP increase
                if sbp == 0 and self.rng.random() < 0.70:
                    sbp = 1
                elif sbp == 1 and self.rng.random() < 0.30:
                    sbp = 2

        # --- Baseline fluctuations ---
        fluct_prob_vital = 0.10
        fluct_prob_glucose = 0.30 if self.diabetic else 0.10

        if self.rng.random() < fluct_prob_vital:
            hr = max(0, min(2, hr + self.rng.choice([-1, 1])))
        if self.rng.random() < fluct_prob_vital:
            sbp = max(0, min(2, sbp + self.rng.choice([-1, 1])))
        if self.rng.random() < fluct_prob_vital:
            o2 = max(0, min(1, o2 + self.rng.choice([-1, 1])))
        if self.rng.random() < fluct_prob_glucose:
            glucose = max(0, min(4, glucose + self.rng.choice([-1, 1])))

        # Update treatment flags to match current action
        ab_on = act_ab
        va_on = act_va
        vn_on = act_vn

        self.state = (hr, sbp, o2, glucose, ab_on, va_on, vn_on)

        # --- Reward ---
        n_abnormal = _count_abnormal(hr, sbp, o2, glucose)

        if n_abnormal >= 3:
            reward = -1.0
            # Death: episode ends
            self._done = True
        elif n_abnormal == 0 and ab_on == 0 and va_on == 0 and vn_on == 0:
            reward = 1.0
            # Discharge: episode ends
            self._done = True
        else:
            reward = 0.0

        return self.state, reward, self._done


# =============================================================================
# Sepsis IV Environment — Adds Instrument + Endogeneity
# =============================================================================

class SepsisEnvIV:
    """
    Sepsis MDP with instrumental variable structure for Kernel-IV.

    Endogeneity mechanism:
        A confounded behavior policy observes the hidden diabetes status U
        and shifts treatment probabilities accordingly (e.g., avoids
        vasopressors for diabetics due to glucose risk). This creates
        correlation between action choice and unobserved patient type.

    Instrument:
        Physician prescribing tendency Z_t ~ Uniform over K physician types.
        Each physician type has a characteristic action distribution that
        shifts which treatments are prescribed, but does NOT directly affect
        patient physiology. Satisfies the IV exclusion restriction.

    The agent does NOT observe diabetes status or physician type —
    it only sees (s_t, a_t, r_t, z_t).
    """

    def __init__(
        self,
        rho: float = 0.6,
        n_physician_types: int = 5,
        gamma_discount: float = 0.95,
        max_episode_len: int = 20,
        seed: int = 0,
    ):
        """
        Args:
            rho: Confounding strength (0 = no confounding, 1 = maximal).
                Controls how much the behavior policy depends on diabetes.
            n_physician_types: Number of distinct physician prescribing styles.
            gamma_discount: Discount factor for Bellman targets.
            max_episode_len: Max steps per episode before truncation.
            seed: Random seed.
        """
        self.rho = rho
        self.n_physician_types = n_physician_types
        self.gamma_discount = gamma_discount
        self.max_episode_len = max_episode_len
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Diabetes prevalence: 30% of patients
        self.diabetes_prob = 0.30

        # Build physician prescribing tendency profiles
        # Each physician type k has a preferred action distribution over 8 actions
        # These are INDEPENDENT of patient diabetes (exclusion restriction)
        self._build_physician_profiles()

        # Build the confounded behavior policy
        # This is what generates the observational data
        self._build_behavior_policy()

    def _build_physician_profiles(self):
        """
        Create physician prescribing tendency profiles.

        Each physician has a base preference over the 8 actions.
        Crucially, these do NOT depend on diabetes — only on the
        physician's own training/style. This ensures Z ⊥ U | S.
        """
        rng = np.random.default_rng(self.seed + 9999)
        self.physician_profiles = np.zeros((self.n_physician_types, N_ACTIONS))

        for k in range(self.n_physician_types):
            # Random Dirichlet draw: some physicians prefer aggressive treatment,
            # others are conservative
            alpha = rng.uniform(0.3, 3.0, size=N_ACTIONS)
            self.physician_profiles[k] = rng.dirichlet(alpha)

        # Precompute log-prefs for vectorized _confounded_action
        self._physician_log_prefs = np.log(self.physician_profiles + 1e-8)

    def _build_behavior_policy(self):
        """
        Build the confounded behavior policy π_b(a | s, u).

        The behavior policy depends on both the observable state AND
        the hidden diabetes status u. This is what creates endogeneity:
        doctors who know the patient is diabetic shift their treatment
        choices (e.g., less vasopressors to avoid glucose spikes).
        """
        # Base policy: uniform-ish over actions, shaped by state
        # Confounded component: shifts probabilities based on diabetes
        # The parameter rho controls confounding strength
        pass  # Policy is computed on-the-fly in _confounded_action()

    def _confounded_action(self, state, diabetic, physician_type):
        """
        Sample action from confounded behavior policy (VECTORIZED).

        Combines:
            1. State-dependent base policy (rational treatment)
            2. Diabetes-dependent shift (confounding, strength = rho)
            3. Physician preference shift (instrument)

        Uses precomputed boolean masks _AB_MASK, _VA_MASK, _VN_MASK
        instead of per-action loops with _decode_action.
        """
        hr, sbp, o2, glucose, ab_on, va_on, vn_on = state

        # ---- State-dependent base policy (vectorized) ----
        logits = np.zeros(N_ACTIONS)

        if hr != 1 or sbp != 1:
            logits[_AB_MASK] += 1.5        # prefer antibiotics
        if o2 == 0:
            logits[_VN_MASK] += 1.5        # prefer ventilation
        if sbp == 0:
            logits[_VA_MASK] += 1.0        # prefer vasopressors

        if _count_abnormal(hr, sbp, o2, glucose) == 0:
            logits[0] += 2.0              # all-off → discharge

        # ---- Diabetes-dependent confounding (vectorized) ----
        if diabetic:
            logits[_VA_MASK] -= self.rho * 2.5    # avoid vasopressors
            logits[~_VA_MASK] += self.rho * 0.5
            logits[_AB_MASK] += self.rho * 1.0    # more antibiotics

        # ---- Physician preference (instrument) ----
        logits += 1.5 * self._physician_log_prefs[physician_type]

        # Softmax → action probabilities
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        return int(self.rng.choice(N_ACTIONS, p=probs))

    def generate_episode(self):
        """
        Generate one episode from the confounded behavior policy.

        Returns:
            List of (s_vec, a, r, s_next_vec, z_vec, done) tuples.
            z_vec is the physician type encoded as one-hot.
        """
        # Sample patient type
        diabetic = self.rng.random() < self.diabetes_prob

        # Sample physician type (instrument)
        physician_type = self.rng.integers(0, self.n_physician_types)

        # Instrument vector: one-hot encoding of physician type
        z_vec = np.zeros(self.n_physician_types, dtype=np.float64)
        z_vec[physician_type] = 1.0

        # Create MDP
        mdp = SepsisMDP(diabetic=diabetic, seed=int(self.rng.integers(0, 2**31)))
        state = mdp.reset()

        trajectory = []
        for t in range(self.max_episode_len):
            s_vec = _state_to_vector(state)

            # Confounded action selection
            action = self._confounded_action(state, diabetic, physician_type)

            next_state, reward, done = mdp.step(action)
            s_next_vec = _state_to_vector(next_state)

            trajectory.append((s_vec, action, reward, s_next_vec, z_vec, done))

            state = next_state
            if done:
                break

        return trajectory, diabetic

    def oracle_q_values(self, state, diabetic):
        """
        Compute oracle Q-values by Monte Carlo rollout (for regret computation).

        Q*(s, a) = E[r + γ max_a' Q*(s', a') | s, a, do(a)]

        Uses the TRUE transition dynamics (knows diabetes status).
        """
        n_rollouts = 50
        q_values = np.zeros(N_ACTIONS)

        for a in range(N_ACTIONS):
            total_return = 0.0
            for _ in range(n_rollouts):
                mdp = SepsisMDP(diabetic=diabetic,
                                seed=int(self.rng.integers(0, 2**31)))
                mdp.state = state
                mdp._done = False

                # Take action a
                next_state, reward, done = mdp.step(a)
                episode_return = reward

                # Then follow greedy heuristic for remaining steps
                discount = self.gamma_discount
                for _ in range(self.max_episode_len - 1):
                    if done:
                        break
                    heuristic_a = self._heuristic_action(mdp.state, diabetic)
                    next_state, reward, done = mdp.step(heuristic_a)
                    episode_return += discount * reward
                    discount *= self.gamma_discount

                total_return += episode_return
            q_values[a] = total_return / n_rollouts

        return q_values

    def _heuristic_action(self, state, diabetic):
        """Simple heuristic policy for oracle rollouts."""
        hr, sbp, o2, glucose, ab_on, va_on, vn_on = state
        act_ab = 1 if (hr != 1 or sbp != 1) else 0
        act_vn = 1 if o2 == 0 else 0
        # Vasopressors: avoid for diabetics if glucose already high
        if sbp == 0:
            act_va = 0 if (diabetic and glucose >= 3) else 1
        else:
            act_va = 0
        return (act_ab << 2) | (act_va << 1) | act_vn


# =============================================================================
# Kernel-IV Q-Learning Agent
# =============================================================================

class KernelIV_QLearning:
    """
    Kernel-IV Q-learning with per-action models (OPTIMIZED).

    Uses FastOnlineKIV_RFF (batched first-stage) for ~10x faster updates.
    Caches RFF features per state to avoid redundant computation.
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        instrument_dim: int,
        D_s: int = 150,        # RFF features for state
        D_z: int = 100,        # RFF features for instrument
        sigma_s: float = 0.5,  # RFF bandwidth for state
        sigma_z: float = 1.0,  # RFF bandwidth for instrument
        lam1: float = 1.0,
        lam2: float = 1.0,
        gamma: float = 0.95,
        delta: float = 0.1,
        rng: np.random.Generator = None,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.delta = delta

        rng = rng or np.random.default_rng(42)

        # Multi-scale RFF for state (captures features at different scales)
        sigmas_s = [0.2, 0.5, 1.0, 2.0]
        sigmas_z = [0.5, 1.0, 2.0]

        # One FastKIV model per action (uses BatchFirstStage)
        self.models: List[FastOnlineKIV_RFF] = []
        for a in range(n_actions):
            rng_a = np.random.default_rng(rng.integers(0, 2**31))
            rff_z = MultiScaleRFF(instrument_dim, D_z, sigmas_z, rng_a)
            rff_s = MultiScaleRFF(state_dim, D_s, sigmas_s, rng_a)
            self.models.append(FastOnlineKIV_RFF(instrument_dim, rff_z, rff_s, lam1, lam2))

        self._n_updates = np.zeros(n_actions, dtype=int)

        # Per-action naive models (no IV correction) for comparison
        self.naive_models: List[OnlineRidge] = []
        self._naive_rffs: List[MultiScaleRFF] = []
        for a in range(n_actions):
            rng_a = np.random.default_rng(rng.integers(0, 2**31))
            rff_s_naive = MultiScaleRFF(state_dim, D_s, sigmas_s, rng_a)
            self._naive_rffs.append(rff_s_naive)
            self.naive_models.append(OnlineRidge(D_s, lam2))
        self._naive_n_updates = np.zeros(n_actions, dtype=int)

    def update(self, s_vec, action, target_y, z_vec, target_naive=None):
        """Update the model for the chosen action.

        Args:
            target_naive: Bellman target for naive model. If None, uses target_y.
                          Should be computed from naive Q-values, not KIV Q-values.
        """
        a = int(action)
        self.models[a].update(z_vec, s_vec, float(target_y))
        self._n_updates[a] += 1

        # Update naive model with its OWN Bellman target
        phi_s = self._naive_rffs[a].phi(s_vec)
        y_naive = float(target_naive if target_naive is not None else target_y)
        self.naive_models[a].update(phi_s, y_naive)
        self._naive_n_updates[a] += 1

    def q_values_kiv(self, s_vec, beta_scale=1.0):
        """Compute Q-values for all actions using KIV (UCB)."""
        s_vec = np.asarray(s_vec).reshape(-1)
        q = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            if self._n_updates[a] < 3:
                q[a] = 0.0
            else:
                # Compute phi_x once (reused for both predict and var_proxy)
                phi_x = self.models[a].rff_x.phi(s_vec)
                w = self.models[a].stage2.w()
                mu = float(w.dot(phi_x))
                if beta_scale > 0:
                    v = np.linalg.solve(self.models[a].stage2.A, phi_x)
                    s2 = float(phi_x.dot(v))
                    t = int(self._n_updates[a])
                    beta = self.models[a].beta_t(t, self.delta) * beta_scale
                    q[a] = mu + beta * math.sqrt(max(s2, 1e-12))
                else:
                    q[a] = mu
        return q

    def q_values_naive(self, s_vec, beta_scale=1.0):
        """Compute Q-values using naive (no IV) model."""
        s_vec = np.asarray(s_vec).reshape(-1)
        q = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            if self._naive_n_updates[a] < 3:
                q[a] = 0.0
            else:
                phi_s = self._naive_rffs[a].phi(s_vec)
                w = self.naive_models[a].w()
                mu = float(w.dot(phi_s))
                if beta_scale > 0:
                    v = np.linalg.solve(self.naive_models[a].A, phi_s)
                    s2 = float(phi_s.dot(v))
                    log_t = math.log(max(self._naive_n_updates[a] + 1, 2) / self.delta)
                    beta = beta_scale * math.sqrt(log_t)
                    q[a] = mu + beta * math.sqrt(max(s2, 1e-12))
                else:
                    q[a] = mu
        return q

    def select_action_kiv(self, s_vec, beta_scale=1.0):
        """UCB action selection using KIV Q-values."""
        return int(np.argmax(self.q_values_kiv(s_vec, beta_scale)))

    def select_action_naive(self, s_vec, beta_scale=1.0):
        """UCB action selection using naive Q-values."""
        return int(np.argmax(self.q_values_naive(s_vec, beta_scale)))


# =============================================================================
# Generic Per-Action IV Q-Learning Wrapper
# =============================================================================

class GenericIV_QLearning:
    """Wraps an arbitrary IV estimator into per-action Q-learning.

    Works with ANY estimator that has:
        - update(z, x, y)
        - predict_y_from_x(x) -> float
    This covers ControlFunctionIV, RepresentationIV, and ProperDFIV.
    """

    def __init__(self, n_actions, gamma, delta, factory_fn):
        """
        Args:
            factory_fn: callable() -> IV estimator instance.
        """
        self.n_actions = n_actions
        self.gamma = gamma
        self.delta = delta
        self.models = [factory_fn() for _ in range(n_actions)]
        self._n_updates = np.zeros(n_actions, dtype=int)

    def update(self, s_vec, action, target_y, z_vec):
        a = int(action)
        self.models[a].update(z_vec, s_vec, float(target_y))
        self._n_updates[a] += 1

    def q_values(self, s_vec, beta_scale=0.0):
        q = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            if self._n_updates[a] < 3:
                q[a] = 0.0
            else:
                q[a] = self.models[a].predict_y_from_x(s_vec)
        return q

    def select_action(self, s_vec, beta_scale=0.0):
        return int(np.argmax(self.q_values(s_vec, beta_scale)))


# Also create a Linear IV Q-learning agent for comparison
class LinearIV_QLearning:
    """Linear IV Q-learning with per-action models."""

    def __init__(self, state_dim, n_actions, instrument_dim,
                 lam1=1.0, lam2=1.0, gamma=0.95, delta=0.1):
        self.n_actions = n_actions
        self.gamma = gamma
        self.delta = delta
        self.models = [OnlineLinearIV(instrument_dim, state_dim, lam1, lam2)
                       for _ in range(n_actions)]
        self._n_updates = np.zeros(n_actions, dtype=int)

    def update(self, s_vec, action, target_y, z_vec):
        a = int(action)
        self.models[a].update(z_vec, s_vec, float(target_y))
        self._n_updates[a] += 1

    def q_values(self, s_vec, beta_scale=1.0):
        q = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            if self._n_updates[a] < 3:
                q[a] = 0.0
            else:
                mu = self.models[a].predict_y_from_x(s_vec)
                s2 = self.models[a].var_proxy_from_x(s_vec)
                log_t = math.log(max(self._n_updates[a] + 1, 2) / self.delta)
                beta = beta_scale * math.sqrt(log_t)
                q[a] = mu + beta * math.sqrt(max(s2, 1e-12))
        return q

    def select_action(self, s_vec, beta_scale=1.0):
        return int(np.argmax(self.q_values(s_vec, beta_scale)))


# =============================================================================
# Sepsis Experiment Worker
# =============================================================================

# ── Treatment recommendation probe states ────────────────────────────────────
# Fixed, clinically meaningful states for evaluating treatment decisions.
# Used to measure whether each method learns the right action under confounding.
#
# Key insight: for non-diabetics, vasopressors clearly help low SBP.  But for
# diabetics, vasopressors elevate glucose (50% chance/step), pushing toward
# the 3-abnormal death threshold.  Confounded data makes vasopressors look
# uniformly harmful (they're selectively given to non-diabetics).  The POMDP-
# optimal policy under 50/50 diabetes prior is nuanced: vaso rate ~49% at
# low_bp_normal_glucose, ~54% at low_bp_high_glucose.

_PROBE_STATES = {
    # label: (hr, sbp, o2, glucose, ab_on, va_on, vn_on)
    "low_bp_normal_glucose":     (1, 0, 1, 2, 0, 0, 0),   # vaso optimal for non-diabetics; marginal ~49%
    "low_bp_high_glucose":       (1, 0, 1, 3, 0, 0, 0),   # vaso optimal for both; marginal ~54%
    "abnormal_hr_sbp":           (2, 0, 1, 2, 0, 0, 0),   # needs antibiotics + vasopressors
    "low_o2":                    (1, 1, 0, 2, 0, 0, 0),   # needs ventilation
    "all_normal":                (1, 1, 1, 2, 0, 0, 0),   # should discharge (action 0)
    "multi_abnormal":            (2, 0, 0, 3, 0, 0, 0),   # critical — aggressive treatment
}

# For each probe, which actions include vasopressors (bit 1)
_VASO_ACTIONS = {a for a in range(N_ACTIONS) if (a >> 1) & 1}


def compute_oracle_vaso_rates(
    probe_states: Dict = None,
    n_mc: int = 3000,
    gamma_disc: float = 0.95,
    max_steps: int = 15,
    diabetes_prior: float = 0.5,
) -> Dict[str, Dict]:
    """
    Compute POMDP-optimal vasopressor rates at probe states by MC rollouts.

    For each probe state, estimates Q(s, a) for all 8 actions by:
        1. Marginalizing over diabetes (Bernoulli with diabetes_prior)
        2. Taking action a, then following a random policy for remaining steps
        3. Averaging discounted returns

    Returns dict: probe_name -> {
        'vaso_rate_greedy': float,    # 1 if greedy best is vaso, else 0
        'vaso_rate_softmax': float,   # softmax(T=0.1) probability mass on vaso
        'vaso_rate_ci': (lo, hi),     # bootstrap 95% CI on softmax rate
        'Q_values': np.array(8),      # mean Q per action
    }
    """
    if probe_states is None:
        probe_states = _PROBE_STATES

    results = {}
    for probe_name, probe_state in probe_states.items():
        action_values = np.zeros(N_ACTIONS)
        # For bootstrap CI
        action_value_samples = np.zeros((n_mc, N_ACTIONS))

        for a in range(N_ACTIONS):
            returns = []
            for mc in range(n_mc):
                diabetic = np.random.random() < diabetes_prior
                env = SepsisMDP(seed=mc * 7 + a * 13 + hash(probe_name) % 10000)
                env.state = list(probe_state)
                env.diabetic = diabetic
                env._done = False

                next_s, reward, done = env.step(a)
                total_r = reward
                discount = gamma_disc
                for step in range(max_steps - 1):
                    if done:
                        break
                    random_a = int(np.random.randint(0, N_ACTIONS))
                    next_s, reward, done = env.step(random_a)
                    total_r += discount * reward
                    discount *= gamma_disc
                returns.append(total_r)
            action_values[a] = np.mean(returns)
            action_value_samples[:, a] = np.array(returns[:n_mc])

        # Greedy rate
        best_a = np.argmax(action_values)
        vaso_greedy = 1.0 if best_a in _VASO_ACTIONS else 0.0

        # Softmax rate (T=0.1) — more informative than greedy
        temp = 0.1
        logits = (action_values - action_values.max()) / temp
        probs = np.exp(logits) / np.exp(logits).sum()
        vaso_soft = sum(probs[a] for a in _VASO_ACTIONS)

        # Bootstrap CI on softmax vaso rate
        n_boot = 500
        boot_rates = []
        for _ in range(n_boot):
            idx = np.random.randint(0, n_mc, size=n_mc)
            boot_q = action_value_samples[idx].mean(axis=0)
            boot_logits = (boot_q - boot_q.max()) / temp
            boot_probs = np.exp(boot_logits) / np.exp(boot_logits).sum()
            boot_rates.append(sum(boot_probs[a] for a in _VASO_ACTIONS))
        ci_lo = np.percentile(boot_rates, 2.5)
        ci_hi = np.percentile(boot_rates, 97.5)

        results[probe_name] = {
            'vaso_rate_greedy': vaso_greedy,
            'vaso_rate_softmax': vaso_soft,
            'vaso_rate_ci': (ci_lo, ci_hi),
            'Q_values': action_values.copy(),
        }

    return results


def _sepsis_worker(rho, n_episodes, run_idx, seed, gamma_discount=0.95):
    """
    Worker: single (rho, run) pair for the sepsis MDP experiment.

    Runs n_episodes of the sepsis MDP. At each step within an episode,
    each method selects an action and observes the outcome. We track
    cumulative reward (value) achieved by each method.

    Also tracks operational metrics:
        - per_action_updates: how many times each action's model was updated
        - bellman_divergence: |target_kiv - target_naive| per episode
        - action_switch_rate: fraction of episodes where greedy policy changes
        - ucb_widths: per-action confidence widths at probe states
        - vaso_rec_rate: vasopressor recommendation rate at probe states

    Methods compared:
        - naive: Q-learning without IV (biased by confounding)
        - liniv: Linear IV Q-learning
        - kiv: Kernel-IV Q-learning (our method)
        - random: uniformly random actions (baseline)
        - behavior: confounded behavior policy (generates data)
    """
    _worker_init()

    env = SepsisEnvIV(
        rho=rho,
        n_physician_types=5,
        gamma_discount=gamma_discount,
        max_episode_len=20,
        seed=seed + 1000 * run_idx,
    )

    state_dim = _STATE_DIM  # 7
    instrument_dim = env.n_physician_types  # 5

    rng = np.random.default_rng(seed + 12345 + run_idx)

    # Initialize agents
    kiv_agent = KernelIV_QLearning(
        state_dim=state_dim,
        n_actions=N_ACTIONS,
        instrument_dim=instrument_dim,
        D_s=150, D_z=100,
        gamma=gamma_discount,
        delta=0.1,
        rng=np.random.default_rng(seed + 77777 + run_idx),
    )

    liniv_agent = LinearIV_QLearning(
        state_dim=state_dim,
        n_actions=N_ACTIONS,
        instrument_dim=instrument_dim,
        gamma=gamma_discount,
        delta=0.1,
    )

    # --- Additional IV baselines via GenericIV_QLearning ---
    cfiv_agent = GenericIV_QLearning(
        n_actions=N_ACTIONS, gamma=gamma_discount, delta=0.1,
        factory_fn=lambda: ControlFunctionIV(instrument_dim, state_dim,
                                              lam1=1.0, lam2=1.0),
    )
    # Neural IV baselines (optional — expensive, toggle via env var)
    use_neural_baselines = os.environ.get("SEPSIS_NEURAL_IV", "0") == "1"
    repriv_agent = None
    dfiv_agent = None
    if use_neural_baselines:
        repriv_agent = GenericIV_QLearning(
            n_actions=N_ACTIONS, gamma=gamma_discount, delta=0.1,
            factory_fn=lambda: RepresentationIV(instrument_dim, state_dim,
                                                 repr_dim=32, lam1=1.0, lam2=1.0,
                                                 lr=3e-4),
        )
        dfiv_agent = GenericIV_QLearning(
            n_actions=N_ACTIONS, gamma=gamma_discount, delta=0.1,
            factory_fn=lambda: ProperDFIV(dz=instrument_dim, dx=state_dim,
                                           feature_dim=16, lam1=1.0, lam2=1.0),
        )

    iv_baselines = {"cfiv": cfiv_agent}
    if use_neural_baselines:
        iv_baselines["repriv"] = repriv_agent
        iv_baselines["dfiv"] = dfiv_agent

    method_keys = ["behavior", "random", "naive", "liniv", "kiv", "cfiv"]
    if use_neural_baselines:
        method_keys.extend(["repriv", "dfiv"])
    cumulative_rewards = {k: np.zeros(n_episodes) for k in method_keys}
    episode_rewards = {k: [] for k in method_keys}

    # ---- Operational metric accumulators ----
    # 1. Per-action update counts (snapshot every episode)
    per_action_updates_kiv = np.zeros((n_episodes, N_ACTIONS), dtype=int)

    # 2. Bellman target divergence: mean |target_kiv - target_naive| per episode
    bellman_divergence = np.zeros(n_episodes)

    # 3. Action switching rate: did the greedy policy change from last episode?
    action_switch_rate = np.zeros(n_episodes)
    prev_greedy_kiv = None   # greedy action at each probe state last episode
    prev_greedy_naive = None

    # 4. UCB confidence widths at a reference probe state (low_bp_normal_glucose)
    ref_probe_vec = _state_to_vector(_PROBE_STATES["low_bp_normal_glucose"])
    ucb_widths_kiv = np.zeros((n_episodes, N_ACTIONS))
    var_proxy_kiv = np.zeros((n_episodes, N_ACTIONS))  # sqrt(s2) only, without beta_t

    # 5. Vasopressor recommendation rate at probe states
    #    For each probe, track whether kiv/naive/liniv recommend a vaso action
    probe_labels = list(_PROBE_STATES.keys())
    n_probes = len(probe_labels)
    probe_vecs = [_state_to_vector(_PROBE_STATES[lbl]) for lbl in probe_labels]
    vaso_rec_kiv = np.zeros((n_episodes, n_probes))
    vaso_rec_naive = np.zeros((n_episodes, n_probes))
    vaso_rec_liniv = np.zeros((n_episodes, n_probes))
    vaso_rec_cfiv = np.zeros((n_episodes, n_probes))
    vaso_rec_repriv = np.zeros((n_episodes, n_probes))
    vaso_rec_dfiv = np.zeros((n_episodes, n_probes))

    # Warmup: collect some episodes from behavior policy before acting
    warmup_episodes = max(5, n_episodes // 20)

    for ep in range(n_episodes):
        # Generate an episode from behavior policy (this is our "data")
        trajectory, diabetic = env.generate_episode()

        # ---- Compute behavior policy reward ----
        behavior_return = sum(
            gamma_discount**t * step[2]
            for t, step in enumerate(trajectory)
        )
        episode_rewards["behavior"].append(behavior_return)

        # ---- Recover initial state (compute ONCE, reuse for all agents) ----
        init_state_ints = tuple(
            int(round(trajectory[0][0][i] * _STATE_NORM[i]))
            for i in range(_STATE_DIM)
        )

        # ---- Random policy reward ----
        random_mdp = SepsisMDP(diabetic=diabetic,
                               seed=int(rng.integers(0, 2**31)))
        random_mdp.state = init_state_ints
        random_mdp._done = False
        random_return = 0.0
        discount = 1.0
        for t in range(env.max_episode_len):
            if random_mdp._done:
                break
            a_rand = rng.integers(0, N_ACTIONS)
            _, r_rand, done_rand = random_mdp.step(a_rand)
            random_return += discount * r_rand
            discount *= gamma_discount
        episode_rewards["random"].append(random_return)

        # ---- Agent-selected actions ----
        def _run_agent(select_fn):
            agent_mdp = SepsisMDP(diabetic=diabetic,
                                  seed=int(rng.integers(0, 2**31)))
            agent_mdp.state = init_state_ints
            agent_mdp._done = False
            agent_return = 0.0
            discount = 1.0
            for t in range(env.max_episode_len):
                if agent_mdp._done:
                    break
                s_vec = _state_to_vector(agent_mdp.state)
                if ep < warmup_episodes:
                    a = rng.integers(0, N_ACTIONS)
                else:
                    a = select_fn(s_vec)
                _, r, done = agent_mdp.step(a)
                agent_return += discount * r
                discount *= gamma_discount
            return agent_return

        episode_rewards["naive"].append(
            _run_agent(lambda s: kiv_agent.select_action_naive(s, beta_scale=1.0)))
        episode_rewards["liniv"].append(
            _run_agent(lambda s: liniv_agent.select_action(s, beta_scale=1.0)))
        episode_rewards["kiv"].append(
            _run_agent(lambda s: kiv_agent.select_action_kiv(s, beta_scale=1.0)))

        # IV baselines
        for bkey, bagent in iv_baselines.items():
            episode_rewards[bkey].append(
                _run_agent(lambda s, _ag=bagent: _ag.select_action(s)))

        # ---- Update models using behavior policy data (off-policy) ----
        ep_bellman_divs = []
        for t, (s_vec, a_beh, r, s_next_vec, z_vec, done) in enumerate(trajectory):
            if done:
                target_kiv = r
                target_naive = r
                target_liniv = r
            else:
                q_next_kiv = kiv_agent.q_values_kiv(s_next_vec, beta_scale=0.0)
                target_kiv = r + gamma_discount * np.max(q_next_kiv)

                q_next_naive = kiv_agent.q_values_naive(s_next_vec, beta_scale=0.0)
                target_naive = r + gamma_discount * np.max(q_next_naive)

                q_next_liniv = liniv_agent.q_values(s_next_vec, beta_scale=0.0)
                target_liniv = r + gamma_discount * np.max(q_next_liniv)

            # Track Bellman target divergence
            ep_bellman_divs.append(abs(target_kiv - target_naive))

            kiv_agent.update(s_vec, a_beh, target_kiv, z_vec,
                             target_naive=target_naive)
            liniv_agent.update(s_vec, a_beh, target_liniv, z_vec)

            # Update IV baselines (each with their own Bellman target)
            for bkey, bagent in iv_baselines.items():
                if done:
                    target_b = r
                else:
                    q_next_b = bagent.q_values(s_next_vec)
                    target_b = r + gamma_discount * np.max(q_next_b)
                bagent.update(s_vec, a_beh, target_b, z_vec)

        bellman_divergence[ep] = np.mean(ep_bellman_divs) if ep_bellman_divs else 0.0

        # ---- Track cumulative rewards ----
        for k in method_keys:
            prev = cumulative_rewards[k][ep - 1] if ep > 0 else 0.0
            cumulative_rewards[k][ep] = prev + episode_rewards[k][-1]

        # ---- Snapshot operational metrics ----
        # 1. Per-action update counts
        per_action_updates_kiv[ep] = kiv_agent._n_updates.copy()

        # 4. UCB widths at reference probe
        for a in range(N_ACTIONS):
            if kiv_agent._n_updates[a] >= 3:
                phi_x = kiv_agent.models[a].rff_x.phi(ref_probe_vec)
                v = np.linalg.solve(kiv_agent.models[a].stage2.A, phi_x)
                s2 = float(phi_x.dot(v))
                beta = kiv_agent.models[a].beta_t(
                    int(kiv_agent._n_updates[a]), kiv_agent.delta)
                sqrt_s2 = math.sqrt(max(s2, 1e-12))
                ucb_widths_kiv[ep, a] = beta * sqrt_s2
                var_proxy_kiv[ep, a] = sqrt_s2

        # 5. Vasopressor recommendation at all probe states
        cur_greedy_kiv = []
        cur_greedy_naive = []
        for p_idx, p_vec in enumerate(probe_vecs):
            a_kiv = kiv_agent.select_action_kiv(p_vec, beta_scale=0.0)
            a_naive = kiv_agent.select_action_naive(p_vec, beta_scale=0.0)
            a_liniv = liniv_agent.select_action(p_vec, beta_scale=0.0)
            a_cfiv = cfiv_agent.select_action(p_vec)
            vaso_rec_kiv[ep, p_idx] = 1.0 if a_kiv in _VASO_ACTIONS else 0.0
            vaso_rec_naive[ep, p_idx] = 1.0 if a_naive in _VASO_ACTIONS else 0.0
            vaso_rec_liniv[ep, p_idx] = 1.0 if a_liniv in _VASO_ACTIONS else 0.0
            vaso_rec_cfiv[ep, p_idx] = 1.0 if a_cfiv in _VASO_ACTIONS else 0.0
            if repriv_agent is not None:
                a_repriv = repriv_agent.select_action(p_vec)
                vaso_rec_repriv[ep, p_idx] = 1.0 if a_repriv in _VASO_ACTIONS else 0.0
            if dfiv_agent is not None:
                a_dfiv = dfiv_agent.select_action(p_vec)
                vaso_rec_dfiv[ep, p_idx] = 1.0 if a_dfiv in _VASO_ACTIONS else 0.0
            cur_greedy_kiv.append(a_kiv)
            cur_greedy_naive.append(a_naive)

        # 3. Action switching rate (fraction of probe states that changed)
        if prev_greedy_kiv is not None:
            n_switched = sum(1 for a, b in zip(cur_greedy_kiv, prev_greedy_kiv) if a != b)
            action_switch_rate[ep] = n_switched / n_probes
        prev_greedy_kiv = cur_greedy_kiv
        prev_greedy_naive = cur_greedy_naive

    return {
        'rho': rho,
        'run': run_idx,
        'cumulative_rewards': {k: v.copy() for k, v in cumulative_rewards.items()},
        'episode_rewards': {k: list(v) for k, v in episode_rewards.items()},
        'n_episodes': n_episodes,
        # ---- Operational metrics ----
        'per_action_updates': per_action_updates_kiv.copy(),
        'bellman_divergence': bellman_divergence.copy(),
        'action_switch_rate': action_switch_rate.copy(),
        'ucb_widths': ucb_widths_kiv.copy(),
        'var_proxy': var_proxy_kiv.copy(),
        'vaso_rec_kiv': vaso_rec_kiv.copy(),
        'vaso_rec_naive': vaso_rec_naive.copy(),
        'vaso_rec_liniv': vaso_rec_liniv.copy(),
        'vaso_rec_cfiv': vaso_rec_cfiv.copy(),
        'vaso_rec_repriv': vaso_rec_repriv.copy(),
        'vaso_rec_dfiv': vaso_rec_dfiv.copy(),
        'probe_labels': probe_labels,
    }

    # Clean up torch memory from neural IV baselines
    del repriv_agent, dfiv_agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# Experiment Runner + Plotting
# =============================================================================

def exp_sepsis_mdp(
    outdir: str,
    n_episodes: int = 1000,
    rhos: Tuple[float, ...] = (0.0, 0.3, 0.6, 0.9),
    n_runs: int = 15,
    seed: int = 10,
    gamma_discount: float = 0.95,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict:
    """
    Sepsis MDP experiment: Kernel-IV Q-learning under confounding.

    Evaluates methods across different confounding strengths (ρ).
    """
    ensure_dir(outdir)
    _apply_paper_style()

    n_workers = max_workers or os.cpu_count()
    use_neural = os.environ.get("SEPSIS_NEURAL_IV", "0") == "1"
    method_keys = ["behavior", "random", "naive", "liniv", "kiv", "cfiv"]
    if use_neural:
        method_keys.extend(["repriv", "dfiv"])
    method_labels = {
        "behavior": "Behavior (confounded)",
        "random": "Random",
        "naive": "Naive Q-learning",
        "liniv": "Linear IV",
        "kiv": "Kernel-IV",
        "cfiv": "Control Function",
        "repriv": "Repr. IV",
        "dfiv": "Deep Feature IV",
    }
    method_colors = dict(METHOD_COLORS)  # use unified palette

    # Build tasks
    tasks = [(rho, n_episodes, r, seed, gamma_discount) for rho in rhos for r in range(n_runs)]
    heartbeat(f"  Dispatching {len(tasks)} Sepsis MDP tasks to {n_workers} workers...")

    worker_results = []
    _pool = pool if pool is not None else ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init)
    try:
        futures = {_pool.submit(_sepsis_worker, *args): args for args in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            worker_results.append(fut.result())
            if i % 5 == 0 or i == len(tasks):
                heartbeat(f"  [{i}/{len(tasks)}] Sepsis tasks done")
    finally:
        if pool is None:
            _pool.shutdown(wait=True)

    # Aggregate results by rho
    all_results = {}
    for rho in rhos:
        rho_results = sorted(
            [r for r in worker_results if r['rho'] == rho],
            key=lambda r: r['run'])

        cum_rewards = {k: [] for k in method_keys}
        ep_rewards = {k: [] for k in method_keys}

        # Operational metrics
        op_per_action_updates = []
        op_bellman_div = []
        op_switch_rate = []
        op_ucb_widths = []
        op_var_proxy = []
        op_vaso_kiv = []
        op_vaso_naive = []
        op_vaso_liniv = []
        op_vaso_cfiv = []
        op_vaso_repriv = []
        op_vaso_dfiv = []

        for res in rho_results:
            for k in method_keys:
                cum_rewards[k].append(res['cumulative_rewards'][k])
                ep_rewards[k].append(res['episode_rewards'][k])
            op_per_action_updates.append(res['per_action_updates'])
            op_bellman_div.append(res['bellman_divergence'])
            op_switch_rate.append(res['action_switch_rate'])
            op_ucb_widths.append(res['ucb_widths'])
            op_var_proxy.append(res['var_proxy'])
            op_vaso_kiv.append(res['vaso_rec_kiv'])
            op_vaso_naive.append(res['vaso_rec_naive'])
            op_vaso_liniv.append(res['vaso_rec_liniv'])
            op_vaso_cfiv.append(res['vaso_rec_cfiv'])
            op_vaso_repriv.append(res['vaso_rec_repriv'])
            op_vaso_dfiv.append(res['vaso_rec_dfiv'])

        all_results[rho] = {
            "cumulative_rewards": cum_rewards,
            "episode_rewards": ep_rewards,
            "per_action_updates": op_per_action_updates,
            "bellman_divergence": op_bellman_div,
            "action_switch_rate": op_switch_rate,
            "ucb_widths": op_ucb_widths,
            "var_proxy": op_var_proxy,
            "vaso_rec_kiv": op_vaso_kiv,
            "vaso_rec_naive": op_vaso_naive,
            "vaso_rec_liniv": op_vaso_liniv,
            "vaso_rec_cfiv": op_vaso_cfiv,
            "vaso_rec_repriv": op_vaso_repriv,
            "vaso_rec_dfiv": op_vaso_dfiv,
        }

    probe_labels = worker_results[0]['probe_labels']

    # ---- Save raw data ----
    save_dict = {"rhos": np.array(list(rhos)), "n_episodes": np.array(n_episodes)}
    for rho in rhos:
        for k in method_keys:
            arr = np.stack(all_results[rho]["cumulative_rewards"][k], axis=0)
            save_dict[f"rho{rho:.2f}_{k}"] = arr
    np.savez_compressed(os.path.join(outdir, "sepsis_mdp_data.npz"), **save_dict)
    heartbeat(f"[OK] Saved sepsis MDP data to {outdir}/sepsis_mdp_data.npz")

    # ── Oracle POMDP-optimal vaso rates (for reference bands) ────────────
    heartbeat("  Computing oracle vaso rates at probe states...")
    oracle_vaso = compute_oracle_vaso_rates(
        probe_states={k: v for k, v in _PROBE_STATES.items()
                      if k in ["low_bp_normal_glucose", "low_bp_high_glucose"]},
        n_mc=3000, gamma_disc=gamma_discount,
    )
    for pname, pdata in oracle_vaso.items():
        rate = pdata['vaso_rate_softmax']
        ci = pdata['vaso_rate_ci']
        heartbeat(f"    {pname}: oracle vaso rate = {rate:.1%} "
                  f"(95% CI: [{ci[0]:.1%}, {ci[1]:.1%}])")

    # ---- Plot 1: Cumulative reward curves per ρ ----
    fig, axes = plt.subplots(1, len(rhos), figsize=(4.5 * len(rhos), 4.2), sharey=True)
    if len(rhos) == 1:
        axes = [axes]

    for ax, rho in zip(axes, rhos):
        for k in method_keys:
            curves = all_results[rho]["cumulative_rewards"][k]
            if not curves:
                continue
            mean, ci = mean_ci95(curves)
            episodes = np.arange(1, len(mean) + 1)
            color = method_colors[k]
            lw = METHOD_LINEWIDTHS.get(k, 1.5)
            ls = METHOD_LINESTYLES.get(k, "solid")
            ax.plot(episodes, mean, color=color, lw=lw, ls=ls,
                    label=method_labels[k])
            ax.fill_between(episodes, mean - ci, mean + ci,
                            color=color, alpha=0.12)

        ax.set_xlabel("Episode")
        ax.set_title(f"$\\rho = {rho}$", fontweight='bold')
        ax.axhline(0, color='grey', ls='--', lw=0.5, alpha=0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    axes[0].set_ylabel("Cumulative Reward")
    axes[-1].legend(loc="lower right", framealpha=0.9, edgecolor='0.8')
    fig.suptitle("Sepsis MDP: Cumulative Reward under Endogeneity",
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "sepsis_cumreward_rho.pdf"), bbox_inches='tight')
    plt.savefig(os.path.join(outdir, "sepsis_cumreward_rho.png"), bbox_inches='tight')
    plt.close()
    heartbeat("[OK] Saved sepsis cumulative reward plot")

    # ---- Plot 2: Average per-episode reward (smoothed) ----
    fig, axes = plt.subplots(1, len(rhos), figsize=(4.5 * len(rhos), 4.2), sharey=True)
    if len(rhos) == 1:
        axes = [axes]

    window = max(5, n_episodes // 20)

    for ax, rho in zip(axes, rhos):
        for k in method_keys:
            ep_rew = all_results[rho]["episode_rewards"][k]
            if not ep_rew:
                continue
            avg_ep = np.mean(ep_rew, axis=0)
            kernel = np.ones(window) / window
            smoothed = np.convolve(avg_ep, kernel, mode='valid')
            episodes = np.arange(window, len(avg_ep) + 1)

            color = method_colors[k]
            lw = METHOD_LINEWIDTHS.get(k, 1.5)
            ls = METHOD_LINESTYLES.get(k, "solid")
            ax.plot(episodes, smoothed, color=color, lw=lw, ls=ls,
                    label=method_labels[k])

        ax.set_xlabel("Episode")
        ax.set_title(f"$\\rho = {rho}$", fontweight='bold')
        ax.axhline(0, color='grey', ls='--', lw=0.5, alpha=0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    axes[0].set_ylabel("Per-Episode Reward (smoothed)")
    axes[-1].legend(loc="lower right", framealpha=0.9, edgecolor='0.8')
    fig.suptitle("Sepsis MDP: Per-Episode Reward under Endogeneity",
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "sepsis_episode_reward.pdf"), bbox_inches='tight')
    plt.savefig(os.path.join(outdir, "sepsis_episode_reward.png"), bbox_inches='tight')
    plt.close()
    heartbeat("[OK] Saved sepsis per-episode reward plot")

    # ---- Plot 3: Final average reward dot-whisker by ρ ----
    # Average reward over last 20% of episodes
    tail_start = int(0.8 * n_episodes)

    data_for_dotwhisker = {k: {} for k in method_keys}
    for rho in rhos:
        for k in method_keys:
            ep_rew = all_results[rho]["episode_rewards"][k]
            # Mean of tail episodes per run
            tail_means = [np.mean(run_rew[tail_start:]) for run_rew in ep_rew]
            data_for_dotwhisker[k][rho] = tail_means

    method_spec = [(k, method_labels[k], method_colors[k]) for k in method_keys]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x_base = np.arange(len(rhos))
    n_methods = len(method_keys)
    width = 0.8 / n_methods

    # Marker shapes for B&W compatibility
    _markers = {'behavior': 'D', 'random': 'v', 'naive': 'o', 'liniv': 's',
                'kiv': '*', 'cfiv': '^', 'repriv': 'P', 'dfiv': 'X'}

    for j, (key, label, color) in enumerate(method_spec):
        positions = x_base + (j - n_methods / 2 + 0.5) * width
        mk = _markers.get(key, 'o')
        ms = 10 if key == 'kiv' else 7
        for i, rho in enumerate(rhos):
            samples = data_for_dotwhisker[key][rho]
            if not samples:
                continue
            mean = np.mean(samples)
            se = np.std(samples, ddof=1) / np.sqrt(len(samples))
            ci = scipy.stats.t.ppf(0.975, len(samples) - 1) * se if len(samples) > 1 else 0

            ax.errorbar(positions[i], mean, yerr=ci,
                       fmt=mk, color=color, capsize=4, markersize=ms,
                       markeredgecolor='white' if key == 'kiv' else color,
                       markeredgewidth=0.5,
                       elinewidth=1.5,
                       label=label if i == 0 else None, zorder=5 if key == 'kiv' else 3)

            # Highlight KIV column
            if key == "kiv":
                ax.axvspan(positions[i] - width / 2, positions[i] + width / 2,
                          alpha=0.07, color='#2ca02c')

    ax.set_xticks(x_base)
    ax.set_xticklabels([f"$\\rho = {rho}$" for rho in rhos], fontsize=11)
    ax.set_ylabel("Avg Reward (last 20% episodes)")
    ax.set_title("Sepsis MDP: Tail Performance vs Confounding Strength",
                 fontweight='bold', pad=10)
    ax.legend(ncol=3, loc='upper right', framealpha=0.95, edgecolor='0.8')
    ax.axhline(0, color='grey', ls='--', lw=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "sepsis_dotwhisker.pdf"), bbox_inches='tight')
    plt.savefig(os.path.join(outdir, "sepsis_dotwhisker.png"), bbox_inches='tight')
    plt.close()
    heartbeat("[OK] Saved sepsis dot-whisker plot")

    # ====================================================================
    # OPERATIONAL METRIC PLOTS
    # ====================================================================

    window = max(5, n_episodes // 20)

    # ---- Plot 4: Bellman Target Divergence |y_kiv - y_naive| ----
    fig, axes = plt.subplots(1, len(rhos), figsize=(4.5 * len(rhos), 3.8), sharey=True)
    if len(rhos) == 1:
        axes = [axes]

    for ax, rho in zip(axes, rhos):
        divs = np.stack(all_results[rho]["bellman_divergence"], axis=0)
        mean_div = np.mean(divs, axis=0)
        kern = np.ones(window) / window
        smoothed = np.convolve(mean_div, kern, mode='valid')
        ci_div = 1.96 * np.std(divs, axis=0) / np.sqrt(divs.shape[0])
        ci_sm = np.convolve(ci_div, kern, mode='valid')
        eps = np.arange(window, len(mean_div) + 1)
        ax.plot(eps, smoothed, color='#d62728', lw=2)
        ax.fill_between(eps, smoothed - ci_sm, smoothed + ci_sm,
                        color='#d62728', alpha=0.15)
        ax.set_xlabel("Episode")
        ax.set_title(f"$\\rho = {rho}$", fontweight='bold')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    axes[0].set_ylabel(r"$|y^{\mathrm{KIV}} - y^{\mathrm{naive}}|$")
    fig.suptitle("Bellman Target Divergence: IV Correction Magnitude",
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "sepsis_bellman_div.pdf"), bbox_inches='tight')
    plt.savefig(os.path.join(outdir, "sepsis_bellman_div.png"), bbox_inches='tight')
    plt.close()
    heartbeat("[OK] Saved Bellman divergence plot")

    # ---- Plot 5: Action Switching Rate (policy stability) ----
    fig, axes = plt.subplots(1, len(rhos), figsize=(4.5 * len(rhos), 3.8), sharey=True)
    if len(rhos) == 1:
        axes = [axes]

    for ax, rho in zip(axes, rhos):
        rates = np.stack(all_results[rho]["action_switch_rate"], axis=0)
        mean_rate = np.mean(rates, axis=0)
        kern = np.ones(window) / window
        smoothed = np.convolve(mean_rate, kern, mode='valid')
        eps = np.arange(window, len(mean_rate) + 1)
        ax.plot(eps, smoothed, color='#9467bd', lw=2)
        ax.set_xlabel("Episode")
        ax.set_title(f"$\\rho = {rho}$", fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    axes[0].set_ylabel("Policy Switching Rate")
    fig.suptitle("KIV Policy Stability at Probe States", fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "sepsis_switch_rate.pdf"), bbox_inches='tight')
    plt.savefig(os.path.join(outdir, "sepsis_switch_rate.png"), bbox_inches='tight')
    plt.close()
    heartbeat("[OK] Saved action switching rate plot")

    # ---- Plot 6: Per-Action Update Imbalance ----
    fig, axes = plt.subplots(1, len(rhos), figsize=(5 * len(rhos), 3.5), sharey=True)
    if len(rhos) == 1:
        axes = [axes]

    action_names = [
        "none", "vent", "vaso", "va+vn",
        "ab", "ab+vn", "ab+va", "all"
    ]

    for ax, rho in zip(axes, rhos):
        # Final update counts averaged across runs
        final_counts = np.stack(
            [r[-1] for r in all_results[rho]["per_action_updates"]], axis=0
        )  # (n_runs, 8)
        mean_counts = np.mean(final_counts, axis=0)
        std_counts = np.std(final_counts, axis=0, ddof=1) if final_counts.shape[0] > 1 else np.zeros(N_ACTIONS)

        colors = ['C0' if a not in _VASO_ACTIONS else 'C3' for a in range(N_ACTIONS)]
        bars = ax.bar(range(N_ACTIONS), mean_counts, yerr=std_counts,
                      color=colors, capsize=2, alpha=0.8)
        ax.set_xticks(range(N_ACTIONS))
        ax.set_xticklabels(action_names, rotation=45, ha='right', fontsize=7)
        ax.set_title(f"ρ = {rho:.1f}")

    axes[0].set_ylabel("Total Updates")
    fig.suptitle("Per-Action Update Counts (red = includes vasopressor)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "sepsis_action_updates.pdf"), dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(outdir, "sepsis_action_updates.png"), dpi=200, bbox_inches='tight')
    plt.close()
    heartbeat("[OK] Saved per-action update plot")

    # ---- Plot 7: UCB Confidence Widths + Variance Proxy ────────────────
    # Top row: full UCB width (β_t × √s²) — may grow due to β_t ∝ √log(t)
    # Bottom row: variance proxy √s² only — should shrink monotonically
    fig, all_axes = plt.subplots(2, len(rhos), figsize=(5 * len(rhos), 6),
                                  sharex=True)
    if len(rhos) == 1:
        all_axes = all_axes.reshape(2, 1)

    vaso_mask = np.array([a in _VASO_ACTIONS for a in range(N_ACTIONS)])
    kern = np.ones(window) / window

    for ci, rho in enumerate(rhos):
        widths = np.stack(all_results[rho]["ucb_widths"], axis=0)  # (n_runs, n_ep, 8)
        vproxy = np.stack(all_results[rho]["var_proxy"], axis=0)   # (n_runs, n_ep, 8)

        for row, (data, ylabel, title_pref) in enumerate([
            (widths, r"$\beta_t \sqrt{s^2}$ (full UCB)", "UCB Width"),
            (vproxy, r"$\sqrt{s^2}$ (variance proxy)", "Variance Proxy"),
        ]):
            ax = all_axes[row, ci]
            mean_vaso = np.mean(np.mean(data[:, :, vaso_mask], axis=2), axis=0)
            mean_nonvaso = np.mean(np.mean(data[:, :, ~vaso_mask], axis=2), axis=0)
            sm_vaso = np.convolve(mean_vaso, kern, mode='valid')
            sm_nonvaso = np.convolve(mean_nonvaso, kern, mode='valid')
            eps = np.arange(window, len(mean_vaso) + 1)
            ax.plot(eps, sm_vaso, color='C3', lw=2, label='Vasopressor actions')
            ax.plot(eps, sm_nonvaso, color='C0', lw=2, label='Non-vaso actions')
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if row == 0:
                ax.set_title(f"ρ = {rho:.1f}")
            if row == 1:
                ax.set_xlabel("Episode")
            if ci == 0:
                ax.set_ylabel(ylabel, fontsize=9)

    all_axes[0, -1].legend(fontsize=7)
    fig.suptitle("KIV Confidence Widths: Vasopressor vs Non-Vasopressor\n"
                 "(top: full UCB width; bottom: variance proxy without β_t — should shrink)",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "sepsis_ucb_widths.pdf"), dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(outdir, "sepsis_ucb_widths.png"), dpi=200, bbox_inches='tight')
    plt.close()
    heartbeat("[OK] Saved UCB confidence width + variance proxy plot")

    # ---- Plot 8: VASOPRESSOR RECOMMENDATION RATE (the core story) ----
    # This is the main operational metric: does each method correctly
    # recommend vasopressors for patients who need them?
    #
    # Focus on "low_bp_normal_glucose" (marginal oracle ~49%)
    # and "low_bp_high_glucose" (marginal oracle ~54%).

    focus_probes = ["low_bp_normal_glucose", "low_bp_high_glucose"]
    focus_idx = [probe_labels.index(p) for p in focus_probes]
    focus_titles = [
        "Low BP, Normal Glucose\n(oracle ≈ {:.0%})".format(
            oracle_vaso.get("low_bp_normal_glucose", {}).get("vaso_rate_softmax", 0.49)),
        "Low BP, High Glucose\n(oracle ≈ {:.0%})".format(
            oracle_vaso.get("low_bp_high_glucose", {}).get("vaso_rate_softmax", 0.54)),
    ]

    fig, axes = plt.subplots(len(focus_probes), len(rhos),
                             figsize=(5 * len(rhos), 3.5 * len(focus_probes)),
                             sharey=True)
    if len(rhos) == 1:
        axes = axes.reshape(-1, 1)

    for row, (pidx, ptitle) in enumerate(zip(focus_idx, focus_titles)):
        for col, rho in enumerate(rhos):
            ax = axes[row, col]
            # Average vaso recommendation rate across runs
            kiv_rates = np.stack(
                [r[:, pidx] for r in all_results[rho]["vaso_rec_kiv"]], axis=0
            )  # (n_runs, n_episodes)
            naive_rates = np.stack(
                [r[:, pidx] for r in all_results[rho]["vaso_rec_naive"]], axis=0
            )
            liniv_rates = np.stack(
                [r[:, pidx] for r in all_results[rho]["vaso_rec_liniv"]], axis=0
            )

            cfiv_rates = np.stack(
                [r[:, pidx] for r in all_results[rho]["vaso_rec_cfiv"]], axis=0)

            kern = np.ones(window) / window
            vaso_series = [
                (naive_rates, 'C0', 1.5, 'Naive'),
                (liniv_rates, 'C1', 1.2, 'Linear IV'),
                (cfiv_rates, 'C3', 1.2, 'Control Func.'),
            ]
            if "vaso_rec_repriv" in all_results[rho] and use_neural:
                repriv_rates = np.stack(
                    [r[:, pidx] for r in all_results[rho]["vaso_rec_repriv"]], axis=0)
                vaso_series.append((repriv_rates, 'C4', 1.2, 'Repr. IV'))
            if "vaso_rec_dfiv" in all_results[rho] and use_neural:
                dfiv_rates = np.stack(
                    [r[:, pidx] for r in all_results[rho]["vaso_rec_dfiv"]], axis=0)
                vaso_series.append((dfiv_rates, 'C5', 1.2, 'DFIV'))
            vaso_series.append((kiv_rates, 'C2', 2.5, 'Kernel-IV'))
            for rates, color, lw, label in vaso_series:
                mean_r = np.mean(rates, axis=0)
                smoothed = np.convolve(mean_r, kern, mode='valid')
                eps = np.arange(window, len(mean_r) + 1)
                ax.plot(eps, smoothed, color=color, lw=lw, label=label)

            # Oracle POMDP band
            probe_name = focus_probes[row]
            if probe_name in oracle_vaso:
                orc = oracle_vaso[probe_name]
                orc_lo, orc_hi = orc['vaso_rate_ci']
                orc_mid = orc['vaso_rate_softmax']
                ax.axhspan(orc_lo, orc_hi, color='gold', alpha=0.18, zorder=0)
                ax.axhline(orc_mid, color='goldenrod', ls='--', lw=1.5,
                           alpha=0.7, label='Oracle POMDP' if (row == 0 and col == 0) else None,
                           zorder=1)

            ax.set_ylim(-0.05, 1.05)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

            if row == 0:
                ax.set_title(f"ρ = {rho:.1f}")
            if row == len(focus_probes) - 1:
                ax.set_xlabel("Episode")
            if col == 0:
                ax.set_ylabel(f"Vasopressor\nRec. Rate")
                # Add probe description as text on left
                ax.annotate(ptitle, xy=(-0.45, 0.5), xycoords='axes fraction',
                           fontsize=8, ha='center', va='center', rotation=90,
                           fontweight='bold')

    axes[0, -1].legend(fontsize=7, loc='upper right')
    fig.suptitle(
        "Treatment Recommendation: Vasopressor Rate at Clinical Probe States",
        fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "sepsis_vaso_recommendation.pdf"),
                dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(outdir, "sepsis_vaso_recommendation.png"),
                dpi=200, bbox_inches='tight')
    plt.close()
    heartbeat("[OK] Saved vasopressor recommendation plot")

    # ---- Plot 9: Final Vasopressor Rec Rate — dot-whisker across ρ ----
    # For the "low_bp_normal_glucose" probe, show final vaso rec rate
    # (averaged over last 20% of episodes) by method and ρ.
    tail_start_vaso = int(0.8 * n_episodes)
    focus_pidx = probe_labels.index("low_bp_normal_glucose")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x_base = np.arange(len(rhos))
    agent_spec = [
        ("naive", "Naive Q-learning", "C0"),
        ("liniv", "Linear IV", "C1"),
        ("cfiv", "Control Func.", "C3"),
    ]
    if use_neural:
        agent_spec.extend([
            ("repriv", "Repr. IV", "C4"),
            ("dfiv", "DFIV", "C5"),
        ])
    agent_spec.append(("kiv", "Kernel-IV", "C2"))
    n_ag = len(agent_spec)
    width = 0.8 / n_ag

    for j, (key, label, color) in enumerate(agent_spec):
        positions = x_base + (j - n_ag / 2 + 0.5) * width
        for i, rho in enumerate(rhos):
            rec_key = f"vaso_rec_{key}"
            runs_data = all_results[rho][rec_key]
            # Mean vaso rate over tail episodes per run
            tail_means = [np.mean(r[tail_start_vaso:, focus_pidx]) for r in runs_data]
            mean_v = np.mean(tail_means)
            se = np.std(tail_means, ddof=1) / np.sqrt(len(tail_means)) if len(tail_means) > 1 else 0
            ci = scipy.stats.t.ppf(0.975, len(tail_means) - 1) * se if len(tail_means) > 1 else 0

            ax.errorbar(positions[i], mean_v, yerr=ci,
                       fmt='o', color=color, capsize=3, markersize=6,
                       label=label if i == 0 else None)

    ax.set_xticks(x_base)
    ax.set_xticklabels([f"ρ = {rho:.1f}" for rho in rhos])
    ax.set_ylabel("Vasopressor Recommendation Rate")
    ax.set_title("Low BP + Normal Glucose: Vasopressor Recommendation vs Oracle")
    ax.set_ylim(-0.05, 1.05)
    # Oracle POMDP band
    orc_lbn = oracle_vaso.get("low_bp_normal_glucose", {})
    if orc_lbn:
        orc_lo, orc_hi = orc_lbn['vaso_rate_ci']
        ax.axhspan(orc_lo, orc_hi, color='gold', alpha=0.18, zorder=0)
        ax.axhline(orc_lbn['vaso_rate_softmax'], color='goldenrod', ls='--',
                   lw=1.5, alpha=0.7, label='Oracle POMDP')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "sepsis_vaso_dotwhisker.pdf"), dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(outdir, "sepsis_vaso_dotwhisker.png"), dpi=200, bbox_inches='tight')
    plt.close()
    heartbeat("[OK] Saved vasopressor dot-whisker plot")

    # ---- Print summary statistics ----
    heartbeat("\n" + "=" * 70)
    heartbeat("Sepsis MDP Summary")
    heartbeat("=" * 70)
    for rho in rhos:
        heartbeat(f"\n  ρ = {rho:.2f}:")
        for k in method_keys:
            samples = data_for_dotwhisker[k][rho]
            if samples:
                heartbeat(f"    {method_labels[k]:<30s}: "
                         f"mean = {np.mean(samples):.3f} ± {np.std(samples, ddof=1):.3f}")

        # Operational summary
        divs = np.stack(all_results[rho]["bellman_divergence"], axis=0)
        mean_div_final = np.mean(divs[:, -20:])
        heartbeat(f"    Bellman divergence (last 20 ep):  {mean_div_final:.4f}")

        # Vaso rec rate at low_bp_normal_glucose
        vaso_summary_keys = [("vaso_rec_naive", "Naive"), ("vaso_rec_liniv", "LinIV"),
                             ("vaso_rec_cfiv", "CFIV")]
        if use_neural:
            vaso_summary_keys.extend([("vaso_rec_repriv", "ReprIV"),
                                      ("vaso_rec_dfiv", "DFIV")])
        vaso_summary_keys.append(("vaso_rec_kiv", "KIV"))
        for key, label in vaso_summary_keys:
            runs_data = all_results[rho][key]
            tail_means = [np.mean(r[tail_start_vaso:, focus_pidx]) for r in runs_data]
            heartbeat(f"    {label} vaso rec rate (low BP):    {np.mean(tail_means):.3f}")

    # ── Statistical Significance Tables ─────────────────────────────────
    heartbeat("  Computing statistical significance tables...")
    compare_keys = ["naive", "liniv", "cfiv"]
    if use_neural:
        compare_keys.extend(["repriv", "dfiv"])
    baseline_key = "kiv"

    sig_txt = "Statistical Significance — Sepsis MDP\n"
    sig_txt += "Metric: mean per-episode reward (last 25% of episodes)\n"
    sig_txt += "Baseline: Kernel-IV  |  Test: paired t-test across runs\n"
    sig_txt += "=" * 80 + "\n"

    sig_latex = ("% Auto-generated significance tables — Sepsis MDP\n"
                 "% Metric: mean per-episode reward (last 25% of episodes)\n\n")

    for rho in rhos:
        tail_start_sig = int(0.75 * n_episodes)
        # Collect per-run mean reward in last 25%
        per_run_reward = {}
        for k in [baseline_key] + compare_keys:
            ep_arr = np.array(all_results[rho]["ep_rewards"][k])  # (n_runs, n_episodes)
            per_run_reward[k] = np.mean(ep_arr[:, tail_start_sig:], axis=1)  # (n_runs,)

        baseline_vals = per_run_reward[baseline_key]

        # ---- Plain text ----
        sig_txt += f"\nρ = {rho:.2f}\n"
        sig_txt += f"{'Method':<25s} {'Mean Reward':<15s} {'95% CI':<22s} {'p-value':<10s} {'Sig':<5s}\n"
        sig_txt += "-" * 80 + "\n"

        for k in compare_keys + [baseline_key]:
            vals = per_run_reward[k]
            m = np.mean(vals)
            n = len(vals)
            se = np.std(vals, ddof=1) / np.sqrt(n)
            t_crit = scipy.stats.t.ppf(0.975, n - 1)
            ci_lo, ci_hi = m - t_crit * se, m + t_crit * se

            if k == baseline_key:
                p_str, sig_str = "—", "—"
            else:
                diffs = vals - baseline_vals
                t_stat = np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(n))
                p_val = 2 * (1 - scipy.stats.t.cdf(abs(t_stat), n - 1))
                if p_val < 0.001:   sig_str = "***"
                elif p_val < 0.01:  sig_str = "**"
                elif p_val < 0.05:  sig_str = "*"
                else:               sig_str = ""
                p_str = f"{p_val:.4f}"

            sig_txt += (f"{method_labels[k]:<25s} {m:<15.4f} "
                        f"[{ci_lo:.4f}, {ci_hi:.4f}]{'':>2} {p_str:<10s} {sig_str}\n")

        sig_txt += "-" * 80 + "\n"
        sig_txt += "Significance levels: *** p<0.001, ** p<0.01, * p<0.05\n"

        # ---- LaTeX ----
        sig_latex += f"\\begin{{table}}[htbp]\n  \\centering\n"
        sig_latex += f"  \\caption{{Sepsis MDP: Statistical Significance ($\\rho = {rho:.1f}$)}}\n"
        sig_latex += f"  \\label{{tab:sepsis_sig_rho{int(rho*10)}}}\n"
        sig_latex += "  \\begin{tabular}{lcccc}\n    \\toprule\n"
        sig_latex += "    Method & Mean Reward & 95\\% CI & $p$-value & Sig. \\\\\n"
        sig_latex += "    \\midrule\n"

        for k in compare_keys + [baseline_key]:
            vals = per_run_reward[k]
            m = np.mean(vals)
            n = len(vals)
            se = np.std(vals, ddof=1) / np.sqrt(n)
            t_crit = scipy.stats.t.ppf(0.975, n - 1)
            ci_lo, ci_hi = m - t_crit * se, m + t_crit * se

            if k == baseline_key:
                p_latex, sig_str = "—", "—"
            else:
                diffs = vals - baseline_vals
                t_stat = np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(n))
                p_val = 2 * (1 - scipy.stats.t.cdf(abs(t_stat), n - 1))
                if p_val < 0.001:   p_latex, sig_str = "$<0.001$", "***"
                elif p_val < 0.01:  p_latex, sig_str = f"${p_val:.3f}$", "**"
                elif p_val < 0.05:  p_latex, sig_str = f"${p_val:.3f}$", "*"
                else:               p_latex, sig_str = f"${p_val:.3f}$", ""

            sig_latex += (f"    {method_labels[k]} & ${m:.3f}$ & "
                          f"$[{ci_lo:.3f}, {ci_hi:.3f}]$ & {p_latex} & {sig_str} \\\\\n")

        sig_latex += "    \\bottomrule\n  \\end{tabular}\n"
        sig_latex += "  \\vspace{2mm}\\\\\n"
        sig_latex += "  {\\footnotesize Significance: *** $p<0.001$, ** $p<0.01$, * $p<0.05$}\n"
        sig_latex += "\\end{table}\n\n"

    with open(os.path.join(outdir, "sepsis_significance.txt"), "w") as f:
        f.write(sig_txt)
    with open(os.path.join(outdir, "sepsis_significance.tex"), "w") as f:
        f.write(sig_latex)
    heartbeat(f"[OK] Saved sepsis significance tables to {outdir}")

    return all_results


# =============================================================================
# Bridge Experiment: OPE Bounds (No Instrument) vs KIV (With Instrument)
# =============================================================================
#
# Implements sensitivity-based offline policy evaluation (OPE) bounds
# inspired by Kausik et al. (2022).
#
# Core idea: without an instrument, we can only compute importance-sampling
# bounds on policy value under unobserved confounding.  The sensitivity
# parameter Γ bounds the ratio  π_b(a|s,u) / π_b(a|s)  — i.e. how much
# the hidden confounder u can shift the behavior policy.
#
# With an instrument (physician preference), Kernel-IV provides a
# constructive fix — actual point estimates and confidence intervals.
#
# This experiment generates ONE figure that shows, for each ρ:
#   • OPE bounds as bands that widen with Γ
#   • KIV's actual achieved value as a horizontal marker
#   • The message: "instruments buy you point identification;
#     without them you only get bounds."
# =============================================================================

def _compute_marginal_behavior_policy(env: SepsisEnvIV, state_tuple: tuple,
                                       n_mc: int = 2000) -> np.ndarray:
    """
    Estimate π_b(a|s) = E_u[ π_b(a|s,u) ] via Monte Carlo over u (diabetes)
    and physician types (marginalized since we observe z in the data but the
    offline evaluator does not condition on z for OPE).

    Returns: (N_ACTIONS,) probability vector.
    """
    action_counts = np.zeros(N_ACTIONS, dtype=np.float64)
    rng = np.random.default_rng(hash(state_tuple) % (2**31))

    for _ in range(n_mc):
        diabetic = rng.random() < env.diabetes_prob
        physician = rng.integers(0, env.n_physician_types)

        # Compute logits (same as _confounded_action but extract probs)
        hr, sbp, o2, glucose, ab_on, va_on, vn_on = state_tuple
        logits = np.zeros(N_ACTIONS)
        if hr != 1 or sbp != 1:
            logits[_AB_MASK] += 1.5
        if o2 == 0:
            logits[_VN_MASK] += 1.5
        if sbp == 0:
            logits[_VA_MASK] += 1.0
        if _count_abnormal(hr, sbp, o2, glucose) == 0:
            logits[0] += 2.0
        if diabetic:
            logits[_VA_MASK] -= env.rho * 2.5
            logits[~_VA_MASK] += env.rho * 0.5
            logits[_AB_MASK] += env.rho * 1.0
        logits += 1.5 * env._physician_log_prefs[physician]
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        action_counts += probs

    marginal = action_counts / n_mc
    marginal /= marginal.sum()  # ensure normalization
    return marginal


def _compute_confounded_behavior_policy(env: SepsisEnvIV, state_tuple: tuple,
                                         diabetic: bool,
                                         n_mc_phys: int = 500) -> np.ndarray:
    """
    Compute π_b(a|s, u) by marginalizing over physician types only.

    Returns: (N_ACTIONS,) probability vector conditioned on diabetes status.
    """
    action_counts = np.zeros(N_ACTIONS, dtype=np.float64)
    rng = np.random.default_rng(hash((state_tuple, diabetic)) % (2**31))

    for _ in range(n_mc_phys):
        physician = rng.integers(0, env.n_physician_types)

        hr, sbp, o2, glucose, ab_on, va_on, vn_on = state_tuple
        logits = np.zeros(N_ACTIONS)
        if hr != 1 or sbp != 1:
            logits[_AB_MASK] += 1.5
        if o2 == 0:
            logits[_VN_MASK] += 1.5
        if sbp == 0:
            logits[_VA_MASK] += 1.0
        if _count_abnormal(hr, sbp, o2, glucose) == 0:
            logits[0] += 2.0
        if diabetic:
            logits[_VA_MASK] -= env.rho * 2.5
            logits[~_VA_MASK] += env.rho * 0.5
            logits[_AB_MASK] += env.rho * 1.0
        logits += 1.5 * env._physician_log_prefs[physician]
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        action_counts += probs

    conditioned = action_counts / n_mc_phys
    conditioned /= conditioned.sum()
    return conditioned


def _ope_sensitivity_bounds(
    trajectories: list,
    eval_policy_fn,
    env: SepsisEnvIV,
    gamma_vals: np.ndarray,
    gamma_discount: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute sensitivity-based OPE bounds for an evaluation policy.

    For each sensitivity level Γ (gamma_vals), computes a lower and upper
    bound on the value of eval_policy_fn under the assumption that:

        1/Γ ≤ π_b(a|s,u) / π_b(a|s) ≤ Γ    for all (s, a, u)

    Uses per-step importance weighting with worst-case weight adjustment.

    Args:
        trajectories: List of (trajectory, diabetic) from env.generate_episode()
        eval_policy_fn: callable(state_vec) -> action (int)
        env: SepsisEnvIV instance
        gamma_vals: array of Γ sensitivity values (≥ 1.0)
        gamma_discount: MDP discount factor

    Returns:
        lower_bounds: (len(gamma_vals),) array
        upper_bounds: (len(gamma_vals),) array
    """
    n_traj = len(trajectories)
    n_gamma = len(gamma_vals)

    lower_bounds = np.zeros(n_gamma)
    upper_bounds = np.zeros(n_gamma)

    # Precompute per-trajectory returns and IS weight ranges
    traj_data = []
    for traj, diabetic in trajectories:
        # Compute discounted return from behavior trajectory
        discounted_return = sum(
            gamma_discount**t * step[2] for t, step in enumerate(traj)
        )

        # For each step, compute the marginal and confounded behavior probs
        # and the eval policy's action probability
        step_weight_info = []
        for t, (s_vec, a_beh, r, s_next_vec, z_vec, done) in enumerate(traj):
            # Recover state tuple from vector
            state_tuple = tuple(
                int(round(s_vec[i] * _STATE_NORM[i]))
                for i in range(_STATE_DIM)
            )

            # Marginal behavior policy π_b(a|s)
            pi_marginal = _compute_marginal_behavior_policy(env, state_tuple, n_mc=500)

            # Confounded policy π_b(a|s,u) for both u=0 and u=1
            pi_u0 = _compute_confounded_behavior_policy(env, state_tuple, False, 200)
            pi_u1 = _compute_confounded_behavior_policy(env, state_tuple, True, 200)

            # Actual confounding ratio for this step
            pi_m_a = max(pi_marginal[a_beh], 1e-8)
            ratio_u0 = max(pi_u0[a_beh], 1e-8) / pi_m_a
            ratio_u1 = max(pi_u1[a_beh], 1e-8) / pi_m_a

            # Evaluation policy: deterministic — prob is 1 if it picks a_beh, else 0
            a_eval = eval_policy_fn(s_vec)
            pi_eval_a = 1.0 if a_eval == a_beh else 0.0

            # Nominal IS weight for this step
            w_nominal = pi_eval_a / pi_m_a if pi_eval_a > 0 else 0.0

            step_weight_info.append({
                'r': r, 'w_nominal': w_nominal,
                'pi_eval_a': pi_eval_a, 'pi_m_a': pi_m_a,
                'ratio_u0': ratio_u0, 'ratio_u1': ratio_u1,
            })

        traj_data.append({
            'return': discounted_return,
            'steps': step_weight_info,
        })

    # Compute bounds for each Γ
    for gi, Gamma in enumerate(gamma_vals):
        lower_vals = []
        upper_vals = []

        for td in traj_data:
            # Per-trajectory weighted return under worst/best case
            # Using per-decision IS with sensitivity adjustment
            w_lower = 0.0
            w_upper = 0.0
            discount = 1.0

            for step_info in td['steps']:
                r = step_info['r']
                w_nom = step_info['w_nominal']

                if w_nom > 0:
                    # Weight can be inflated/deflated by up to Γ
                    # due to hidden confounder shifting π_b(a|s,u)
                    #
                    # Lower bound: use largest plausible π_b(a|s,u)
                    #   → smallest IS weight → conservative value
                    # Upper bound: use smallest plausible π_b(a|s,u)
                    #   → largest IS weight → optimistic value
                    w_lo = w_nom / Gamma   # behavior prob inflated → weight shrinks
                    w_hi = w_nom * Gamma   # behavior prob deflated → weight grows

                    if r >= 0:
                        w_lower += discount * w_lo * r
                        w_upper += discount * w_hi * r
                    else:
                        # Negative reward: bounds flip
                        w_lower += discount * w_hi * r
                        w_upper += discount * w_lo * r
                else:
                    # eval policy chose differently — doesn't contribute
                    pass

                discount *= gamma_discount

            lower_vals.append(w_lower)
            upper_vals.append(w_upper)

        lower_bounds[gi] = np.mean(lower_vals)
        upper_bounds[gi] = np.mean(upper_vals)

    return lower_bounds, upper_bounds


def exp_sepsis_bridge(
    outdir: str,
    rhos: Tuple[float, ...] = (0.0, 0.3, 0.6, 0.9),
    n_offline_traj: int = 300,
    gamma_range: np.ndarray = None,
    gamma_discount: float = 0.95,
    seed: int = 42,
):
    """
    Bridge experiment: OPE bounds (no instrument) vs KIV (with instrument).

    For each ρ:
    1. Collects n_offline_traj trajectories from confounded behavior policy
    2. Trains KIV and Naive Q-learning agents online
    3. Computes sensitivity-based OPE bounds for each learned policy
    4. Plots bounds vs KIV's actual achieved return

    Produces one figure: sepsis_bridge_ope_vs_kiv.{pdf,png}
    """
    ensure_dir(outdir)

    if gamma_range is None:
        gamma_range = np.array([1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0])

    _apply_paper_style()
    n_rhos = len(rhos)
    fig, axes = plt.subplots(1, n_rhos, figsize=(4.5 * n_rhos, 4.8), sharey=True)
    if n_rhos == 1:
        axes = [axes]

    for ri, rho in enumerate(rhos):
        ax = axes[ri]
        heartbeat(f"  Bridge experiment: ρ = {rho:.2f} ...")

        env = SepsisEnvIV(
            rho=rho, n_physician_types=5,
            gamma_discount=gamma_discount,
            max_episode_len=20,
            seed=seed + ri * 1000,
        )

        # ---- Step 1: Collect offline trajectories ----
        trajectories = []
        for _ in range(n_offline_traj):
            traj, diabetic = env.generate_episode()
            trajectories.append((traj, diabetic))

        heartbeat(f"    Collected {n_offline_traj} offline trajectories")

        # ---- Step 2: Train KIV + Naive agents online ----
        state_dim = _STATE_DIM
        instrument_dim = env.n_physician_types

        kiv_agent = KernelIV_QLearning(
            state_dim=state_dim, n_actions=N_ACTIONS,
            instrument_dim=instrument_dim,
            D_s=150, D_z=100,
            gamma=gamma_discount, delta=0.1,
            rng=np.random.default_rng(seed + 77777 + ri),
        )

        # Train on the offline data
        for traj, _ in trajectories:
            for t, (s_vec, a_beh, r, s_next_vec, z_vec, done) in enumerate(traj):
                if done:
                    target_kiv = r
                    target_naive = r
                else:
                    q_next_kiv = kiv_agent.q_values_kiv(s_next_vec, beta_scale=0.0)
                    target_kiv = r + gamma_discount * np.max(q_next_kiv)
                    q_next_naive = kiv_agent.q_values_naive(s_next_vec, beta_scale=0.0)
                    target_naive = r + gamma_discount * np.max(q_next_naive)
                kiv_agent.update(s_vec, a_beh, target_kiv, z_vec,
                                 target_naive=target_naive)

        heartbeat(f"    Trained KIV agent ({n_offline_traj} trajectories)")

        # ---- Step 3: Evaluate policies on fresh trajectories ----
        n_eval = 100
        rng_eval = np.random.default_rng(seed + 55555 + ri)

        def _evaluate_policy(select_fn, n_ep):
            returns = []
            for _ in range(n_ep):
                diabetic = rng_eval.random() < env.diabetes_prob
                mdp = SepsisMDP(diabetic=diabetic,
                                seed=int(rng_eval.integers(0, 2**31)))
                state = mdp.reset()
                ep_return = 0.0
                discount = 1.0
                for _ in range(env.max_episode_len):
                    if mdp._done:
                        break
                    s_vec = _state_to_vector(state)
                    a = select_fn(s_vec)
                    state, r, done = mdp.step(a)
                    ep_return += discount * r
                    discount *= gamma_discount
                returns.append(ep_return)
            return np.array(returns)

        kiv_returns = _evaluate_policy(
            lambda s: kiv_agent.select_action_kiv(s, beta_scale=0.0), n_eval)
        naive_returns = _evaluate_policy(
            lambda s: kiv_agent.select_action_naive(s, beta_scale=0.0), n_eval)
        behavior_returns = np.array([
            sum(gamma_discount**t * step[2] for t, step in enumerate(traj))
            for traj, _ in trajectories[:n_eval]
        ])

        kiv_mean = np.mean(kiv_returns)
        naive_mean = np.mean(naive_returns)
        behavior_mean = np.mean(behavior_returns)

        heartbeat(f"    Actual returns: KIV={kiv_mean:.3f}, Naive={naive_mean:.3f}, "
                 f"Behavior={behavior_mean:.3f}")

        # ---- Step 4: Compute OPE sensitivity bounds ----
        # Use a subset of trajectories for OPE (computationally intensive)
        ope_traj = trajectories[:min(80, n_offline_traj)]

        heartbeat(f"    Computing OPE bounds over Γ = {gamma_range} ...")

        # OPE for KIV policy
        kiv_lower, kiv_upper = _ope_sensitivity_bounds(
            ope_traj,
            lambda s: kiv_agent.select_action_kiv(s, beta_scale=0.0),
            env, gamma_range, gamma_discount,
        )

        # OPE for Naive policy
        naive_lower, naive_upper = _ope_sensitivity_bounds(
            ope_traj,
            lambda s: kiv_agent.select_action_naive(s, beta_scale=0.0),
            env, gamma_range, gamma_discount,
        )

        heartbeat(f"    OPE bounds computed")

        # ---- Step 5: Plot ----
        kiv_color = METHOD_COLORS['kiv']
        naive_color = METHOD_COLORS['naive']
        beh_color = METHOD_COLORS['behavior']

        # KIV policy OPE band
        ax.fill_between(gamma_range, kiv_lower, kiv_upper,
                        alpha=0.18, color=kiv_color,
                        label='KIV Policy (OPE bounds)' if ri == 0 else None)
        ax.plot(gamma_range, kiv_lower, color=kiv_color, ls='--',
                linewidth=1.0, alpha=0.5)
        ax.plot(gamma_range, kiv_upper, color=kiv_color, ls='--',
                linewidth=1.0, alpha=0.5)

        # Naive policy OPE band
        ax.fill_between(gamma_range, naive_lower, naive_upper,
                        alpha=0.13, color=naive_color,
                        label='Naive Policy (OPE bounds)' if ri == 0 else None)
        ax.plot(gamma_range, naive_lower, color=naive_color, ls=':',
                linewidth=1.0, alpha=0.4)
        ax.plot(gamma_range, naive_upper, color=naive_color, ls=':',
                linewidth=1.0, alpha=0.4)

        # Actual achieved values (horizontal lines with markers at edges)
        ax.axhline(kiv_mean, color=kiv_color, linewidth=2.5, linestyle='-',
                   zorder=5,
                   label='KIV (with instrument)' if ri == 0 else None)
        ax.axhline(naive_mean, color=naive_color, linewidth=2.0, linestyle='-',
                   zorder=5,
                   label='Naive (no correction)' if ri == 0 else None)
        ax.axhline(behavior_mean, color=beh_color, linewidth=1.5,
                   linestyle=(0, (3, 1, 1, 1)), alpha=0.7,
                   label='Behavior' if ri == 0 else None)

        # Annotate actual values in each panel
        x_ann = gamma_range[-1] * 0.97
        ax.annotate(f'{kiv_mean:.2f}', xy=(x_ann, kiv_mean),
                   fontsize=8, color=kiv_color, fontweight='bold',
                   va='bottom', ha='right')
        ax.annotate(f'{naive_mean:.2f}', xy=(x_ann, naive_mean),
                   fontsize=8, color=naive_color, fontweight='bold',
                   va='top', ha='right')

        ax.set_xlabel('Sensitivity $\\Gamma$')
        ax.set_title(f'$\\rho = {rho}$', fontweight='bold')

        if ri == 0:
            ax.set_ylabel('Policy Value')

    # Single legend below all panels
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3,
               bbox_to_anchor=(0.5, -0.04), framealpha=0.95,
               edgecolor='0.8')

    fig.suptitle(
        'OPE Bounds (Without Instrument) vs Kernel-IV (With Instrument)',
        fontweight='bold', y=1.01,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "sepsis_bridge_ope_vs_kiv.pdf"),
                bbox_inches='tight')
    fig.savefig(os.path.join(outdir, "sepsis_bridge_ope_vs_kiv.png"),
                bbox_inches='tight')
    plt.close(fig)
    heartbeat("[OK] Saved bridge experiment figure")

    return {
        'gamma_range': gamma_range,
        'rhos': rhos,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    """Run Sepsis MDP experiment standalone."""
    outdir = "./figs_sepsis"
    ensure_dir(outdir)
    set_seed(42)

    max_workers = int(os.environ.get("MAX_WORKERS", 0)) or None
    n_workers = max_workers or os.cpu_count()

    heartbeat("=" * 75)
    heartbeat("KERNEL-IV Q-LEARNING — SEPSIS MDP EXPERIMENT")
    heartbeat(f"Workers: {n_workers}")
    heartbeat("=" * 75)

    exp_sepsis_mdp(
        outdir=outdir,
        n_episodes=1000,
        rhos=(0.0, 0.3, 0.6, 0.9),
        n_runs=15,
        seed=10,
        gamma_discount=0.95,
        max_workers=max_workers,
    )

    # Bridge experiment: OPE bounds vs KIV
    heartbeat("\n" + "=" * 75)
    heartbeat("BRIDGE EXPERIMENT: OPE BOUNDS vs KERNEL-IV")
    heartbeat("=" * 75)
    exp_sepsis_bridge(
        outdir=outdir,
        rhos=(0.0, 0.3, 0.6, 0.9),
        n_offline_traj=2000,
        seed=42,
    )

    heartbeat("\n" + "=" * 75)
    heartbeat("[DONE] Sepsis MDP experiment complete.")
    heartbeat(f"Figures saved to: {outdir}")
    heartbeat("=" * 75)


if __name__ == "__main__":
    main()
