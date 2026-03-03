#!/usr/bin/env python3
"""
Weak-Instrument Robust Kernel-IV Q-Learning — Sepsis MDP Experiment
====================================================================

Evaluates Kernel-IV Q-learning under *weak instruments*, where the
mapping Z → X has small singular values and the second-stage design
matrix Ĥ_t is ill-conditioned.

Modifications over standard Kernel-IV:
    1. Spectral truncation: project onto identified subspace of Ĥ_t
    2. Adaptive regularization: λ_t scales inversely with instrument strength
    3. Identification-aware confidence: UCB width inflated by κ_t
    4. Policy gating: safe-mode fallback when instruments are too weak

Instrument strength is controlled by:
    - physician_weight: scaling of physician logit contribution (0 = irrelevant)
    - n_physician_types: fewer types = less exogenous variation

Authors: Apurv Shukla, Debabrota Basu
"""

from __future__ import annotations
import os
import sys
import math
import time
import warnings
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import scipy.stats
from concurrent.futures import ProcessPoolExecutor, as_completed

# Import shared components
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_ms_revised import (
    RFF, MultiScaleRFF, OnlineRidge, OnlineLinearIV, OnlineKIV_RFF,
    mean_ci95, heartbeat, ensure_dir, set_seed, _worker_init,
)
from experiment_sepsis_mdp import (
    SepsisMDP, SepsisEnvIV, N_ACTIONS, N_STATES_OBS,
    _STATE_DIM, _STATE_SIZES, _STATE_NORM,
    _ACTION_DECODE, _AB_MASK, _VA_MASK, _VN_MASK,
    _state_to_vector, _decode_action, _count_abnormal,
    _PROBE_STATES, _VASO_ACTIONS,
    BatchFirstStage, FastOnlineKIV_RFF,
    KernelIV_QLearning, LinearIV_QLearning,
    compute_oracle_vaso_rates,
)
from experiment_data import save_experiment


# =============================================================================
# Modification 1–3: Weak-IV Robust FastOnlineKIV_RFF
# =============================================================================

class WeakIV_FastOnlineKIV_RFF:
    """
    Online Kernel-IV with weak-instrument robustness.

    Three modifications over FastOnlineKIV_RFF:

    1. **Spectral truncation**: Compute the projected Gram matrix
       Ĥ_t = W_t^T A_z W_t  (D_x × D_x), eigendecompose, build projector
       P_t that zeros out eigenvalues below a cutoff τ_t.
       Project φ_x → P_t φ_x before second-stage update and prediction.

    2. **Adaptive regularization**: Set second-stage
       λ_t = λ_0 / max(s_t, s_min)  where s_t = λ_min(Ĥ_t).
       Weak instruments → stronger regularization.

    3. **Identification-aware confidence**: UCB width multiplied by
       κ_t = √(1 / max(λ_min(Ĥ_t), τ_t)).
       Weak instruments → wider confidence → more exploration.

    Eigendecomposition is cached and recomputed every `eigen_interval` steps.
    """

    def __init__(
        self,
        dz: int,
        rff_z,
        rff_s,
        lam1: float = 1.0,
        lam2: float = 1.0,
        energy_threshold: float = 0.95,
        tau_floor: float = 1e-4,
        s_min: float = 1e-3,
        eigen_interval: int = 10,
    ):
        self.dz = dz
        self.rff_z = rff_z
        self.rff_x = rff_s
        self.Dz = rff_z.n_features
        self.Dx = rff_s.n_features

        # First stage (unchanged — still BatchFirstStage)
        self.stage1 = BatchFirstStage(self.Dz, self.Dx, lam1)

        # Second stage: ridge on projected features
        self.lam2_base = lam2
        self.stage2 = OnlineRidge(self.Dx, lam2)

        # --- Weak-IV parameters ---
        self.energy_threshold = energy_threshold  # for rank selection
        self.tau_floor = tau_floor                 # absolute eigenvalue floor
        self.s_min = s_min                         # minimum instrument strength
        self.eigen_interval = eigen_interval

        # --- Cached spectral quantities ---
        self._P = np.eye(self.Dx)          # projector (starts as identity)
        self._lam_min_H = 1.0              # λ_min(Ĥ_t)
        self._identified_rank = self.Dx    # effective identified dimensions
        self._energy_captured = 1.0        # fraction of trace captured
        self._kappa = 1.0                  # confidence inflation factor
        self._eigenvalues = None           # full spectrum of Ĥ_t
        self._last_eigen_n = 0             # n_updates at last eigen

    def _recompute_spectral(self) -> None:
        """
        Recompute Ĥ_t = W^T A W, eigendecompose, build projector P_t.

        Ĥ_t is the (D_x × D_x) projected Gram matrix: it tells us how much
        each direction in φ_x-space is "moved" by the instrument z.
        Directions with small eigenvalues are unidentified.
        """
        W = self.stage1.W()          # (D_z × D_x)
        A = self.stage1.A            # (D_z × D_z)

        # Ĥ_t = W^T A W   (D_x × D_x)
        AW = A @ W                   # (D_z × D_x)
        H = W.T @ AW                 # (D_x × D_x)

        # Symmetrize (numerical stability)
        H = 0.5 * (H + H.T)

        # Eigendecompose
        eigvals, eigvecs = np.linalg.eigh(H)  # ascending order
        # Flip to descending
        eigvals = eigvals[::-1]
        eigvecs = eigvecs[:, ::-1]

        self._eigenvalues = eigvals.copy()

        # --- Rank selection ---
        # Primary criterion: keep all eigenvalues above the noise floor.
        # The energy threshold is a secondary cap (avoids keeping hundreds
        # of marginally-above-floor dimensions in high-rank settings).
        above_floor = eigvals >= self.tau_floor
        floor_rank = int(np.sum(above_floor)) if np.any(above_floor) else 1

        total_energy = max(np.sum(np.maximum(eigvals, 0)), 1e-12)
        cumulative = np.cumsum(np.maximum(eigvals, 0)) / total_energy
        energy_rank = int(np.searchsorted(cumulative, self.energy_threshold)) + 1
        energy_rank = min(energy_rank, self.Dx)

        # Use max(floor, energy) so we never drop dimensions that are
        # clearly above the noise floor just because one eigenvalue
        # dominates the trace.  Cap at Dx.
        rank = max(floor_rank, energy_rank)
        rank = max(rank, 1)
        rank = min(rank, self.Dx)

        self._identified_rank = rank
        self._energy_captured = float(cumulative[rank - 1]) if rank > 0 else 0.0

        # --- Build projector P_t ---
        # P_t = U[:, :r] @ U[:, :r]^T
        U_r = eigvecs[:, :rank]               # (D_x × r)
        self._P = U_r @ U_r.T                 # (D_x × D_x)

        # --- Instrument strength diagnostic ---
        # λ_min of the *retained* eigenvalues: this is the weakest
        # identified direction.  It drives both κ_t and adaptive λ₂.
        self._lam_min_H = float(eigvals[rank - 1]) if rank > 0 else 0.0

        # --- Confidence inflation factor ---
        # κ_t = 1 + c · exp(−α · λ_min)
        # → large (conservative) when λ_min is small (weak instruments)
        # → smoothly anneals to 1.0 as identification strengthens
        # c = √D_x (ambient dimension scale), α = 5/D_x (so κ ≈ 1 at λ_min ≈ D_x)
        alpha_anneal = 5.0 / max(self.Dx, 1.0)
        c_anneal = math.sqrt(self.Dx)
        self._kappa = 1.0 + c_anneal * math.exp(
            -alpha_anneal * max(self._lam_min_H, self.tau_floor)
        )

        # --- Adaptive regularization for stage 2 ---
        s_t = max(self._lam_min_H, self.s_min)
        new_lam2 = self.lam2_base / s_t
        # Clamp to avoid extreme values
        new_lam2 = max(min(new_lam2, 1e4), self.lam2_base)
        self.stage2.lam = new_lam2
        # Note: we don't reconstruct stage2.A here — the adaptive λ affects
        # future updates and the variance proxy, not past accumulated data.
        # This is the standard online approach.

    def update(self, z: np.ndarray, x: np.ndarray, y: float) -> None:
        """Update both stages with new observation, using spectral truncation."""
        phi_z = self.rff_z.phi(np.asarray(z).reshape(-1))
        phi_x = self.rff_x.phi(np.asarray(x).reshape(-1))

        # First stage: unchanged (accumulate all data)
        self.stage1.update(phi_z, phi_x)

        # Recompute spectral decomposition periodically
        n = self.stage1._n_updates
        if n - self._last_eigen_n >= self.eigen_interval and n >= 5:
            self._recompute_spectral()
            self._last_eigen_n = n

        # Second stage: project φ̂_x through P_t before update
        phi_x_hat = self.stage1.predict(phi_z)
        phi_x_hat_proj = self._P @ phi_x_hat  # spectral truncation
        self.stage2.update(phi_x_hat_proj, float(y))

    def predict_y_from_x(self, x: np.ndarray) -> float:
        """Structural prediction at any hypothetical x (projected)."""
        phi_x = self.rff_x.phi(np.asarray(x).reshape(-1))
        phi_x_proj = self._P @ phi_x  # only predict in identified subspace
        return self.stage2.predict(phi_x_proj)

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
        """UCB confidence width — INFLATED by κ_t for weak instruments."""
        d = self.d_eff()
        lam = self.stage2.lam
        log_arg = (1.0 + t * L_phi**2 / (lam * d)) / delta
        b_t = d * sigma_eta**2 * math.log(max(log_arg, 1.0))
        base_width = math.sqrt(max(b_t, 1e-12))
        # Modification 3: inflate by κ_t
        return self._kappa * base_width

    # --- Diagnostics (exposed to experiment) ---

    @property
    def identified_rank(self) -> int:
        return self._identified_rank

    @property
    def lam_min_H(self) -> float:
        return self._lam_min_H

    @property
    def energy_captured(self) -> float:
        return self._energy_captured

    @property
    def kappa(self) -> float:
        return self._kappa

    @property
    def eigenvalues(self) -> Optional[np.ndarray]:
        return self._eigenvalues


# =============================================================================
# Modification 4: Weak-IV Robust Q-Learning Agent (with Policy Gating)
# =============================================================================

class WeakIV_KernelIV_QLearning:
    """
    Kernel-IV Q-learning with weak-instrument robustness.

    Wraps 8 WeakIV_FastOnlineKIV_RFF models (one per action).
    Adds policy gating: when mean λ_min across actions falls below
    τ_gate, switches to random exploration ("excitation mode") to
    gather more diverse data and strengthen identification.

    Managerial interpretation:
        - "identified_rank" = how many dimensions of the treatment
          effect the system can actually learn from the available
          instrument variation.
        - "gated" = the system is in safe mode because instruments
          are too weak to trust. Falls back to exploration.
        - "kappa" = how much extra uncertainty the system assigns
          to its recommendations due to weak instruments.
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        instrument_dim: int,
        D_s: int = 150,
        D_z: int = 100,
        lam1: float = 1.0,
        lam2: float = 1.0,
        gamma: float = 0.95,
        delta: float = 0.1,
        # Weak-IV specific
        energy_threshold: float = 0.95,
        tau_floor: float = 1e-4,
        s_min: float = 1e-3,
        tau_gate: float = 0.01,
        eigen_interval: int = 10,
        rng: np.random.Generator = None,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.delta = delta
        self.tau_gate = tau_gate

        rng = rng or np.random.default_rng(42)

        sigmas_s = [0.2, 0.5, 1.0, 2.0]
        sigmas_z = [0.5, 1.0, 2.0]

        # Per-action WeakIV models — deterministic offset seeds
        self.models: List[WeakIV_FastOnlineKIV_RFF] = []
        base_seed = rng.integers(0, 2**31)
        for a in range(n_actions):
            rng_a = np.random.default_rng(base_seed + a * 137)
            rff_z = MultiScaleRFF(instrument_dim, D_z, sigmas_z, rng_a)
            rff_s = MultiScaleRFF(state_dim, D_s, sigmas_s, rng_a)
            self.models.append(WeakIV_FastOnlineKIV_RFF(
                instrument_dim, rff_z, rff_s, lam1, lam2,
                energy_threshold=energy_threshold,
                tau_floor=tau_floor,
                s_min=s_min,
                eigen_interval=eigen_interval,
            ))

        self._n_updates = np.zeros(n_actions, dtype=int)
        self._rng = np.random.default_rng(base_seed + n_actions * 137 + 1)

        # Gating state
        self._is_gated = False
        self._gate_count = 0  # total episodes spent in gated mode

    def update(self, s_vec, action, target_y, z_vec):
        """Update the model for the chosen action."""
        a = int(action)
        self.models[a].update(z_vec, s_vec, float(target_y))
        self._n_updates[a] += 1

    def _check_gate(self) -> bool:
        """Check if instruments are too weak → trigger gating."""
        # Mean λ_min across actions with enough data
        lam_mins = []
        for a in range(self.n_actions):
            if self._n_updates[a] >= 10:
                lam_mins.append(self.models[a].lam_min_H)
        if not lam_mins:
            return True  # too little data → gate by default
        mean_lam_min = np.mean(lam_mins)
        self._is_gated = mean_lam_min < self.tau_gate
        return self._is_gated

    def q_values(self, s_vec, beta_scale=1.0):
        """Compute Q-values using weak-IV robust KIV (UCB)."""
        s_vec = np.asarray(s_vec).reshape(-1)
        q = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            if self._n_updates[a] < 3:
                q[a] = 0.0
            else:
                phi_x = self.models[a].rff_x.phi(s_vec)
                phi_x_proj = self.models[a]._P @ phi_x  # projected
                w = self.models[a].stage2.w()
                mu = float(w.dot(phi_x_proj))
                if beta_scale > 0:
                    v = np.linalg.solve(self.models[a].stage2.A, phi_x_proj)
                    s2 = float(phi_x_proj.dot(v))
                    t = int(self._n_updates[a])
                    # beta_t already includes κ_t inflation
                    beta = self.models[a].beta_t(t, self.delta) * beta_scale
                    q[a] = mu + beta * math.sqrt(max(s2, 1e-12))
                else:
                    q[a] = mu
        return q

    def select_action(self, s_vec, beta_scale=1.0):
        """Select action with policy gating."""
        # Check gate condition
        if self._check_gate():
            self._gate_count += 1
            return int(self._rng.integers(0, self.n_actions))  # excitation
        return int(np.argmax(self.q_values(s_vec, beta_scale)))

    def select_action_no_gate(self, s_vec, beta_scale=1.0):
        """Select action WITHOUT gating (for diagnostic comparison)."""
        return int(np.argmax(self.q_values(s_vec, beta_scale)))

    # --- Diagnostics ---

    @property
    def mean_identified_rank(self) -> float:
        ranks = [m.identified_rank for m in self.models]
        return float(np.mean(ranks))

    @property
    def mean_lam_min(self) -> float:
        lams = [m.lam_min_H for m in self.models]
        return float(np.mean(lams))

    @property
    def mean_kappa(self) -> float:
        kappas = [m.kappa for m in self.models]
        return float(np.mean(kappas))

    @property
    def is_gated(self) -> bool:
        return self._is_gated

    @property
    def gate_count(self) -> int:
        return self._gate_count


# =============================================================================
# Extended SepsisEnvIV with Instrument-Strength Control
# =============================================================================

class SepsisEnvIV_WeakInstrument(SepsisEnvIV):
    """
    SepsisEnvIV with controllable instrument strength.

    Adds `physician_weight` parameter that scales the physician logit
    contribution. At weight=0, the physician instrument has zero relevance
    (pure weak instrument). At weight=3.0, physicians heavily drive
    treatment choice (strong instrument).
    """

    def __init__(
        self,
        rho: float = 0.6,
        n_physician_types: int = 5,
        physician_weight: float = 1.5,
        gamma_discount: float = 0.95,
        max_episode_len: int = 20,
        seed: int = 0,
    ):
        self.physician_weight = physician_weight
        super().__init__(
            rho=rho,
            n_physician_types=n_physician_types,
            gamma_discount=gamma_discount,
            max_episode_len=max_episode_len,
            seed=seed,
        )

    def _confounded_action(self, state, diabetic, physician_type):
        """
        Sample action — physician influence scaled by physician_weight.
        """
        hr, sbp, o2, glucose, ab_on, va_on, vn_on = state

        logits = np.zeros(N_ACTIONS)

        if hr != 1 or sbp != 1:
            logits[_AB_MASK] += 1.5
        if o2 == 0:
            logits[_VN_MASK] += 1.5
        if sbp == 0:
            logits[_VA_MASK] += 1.0

        if _count_abnormal(hr, sbp, o2, glucose) == 0:
            logits[0] += 2.0

        # Diabetes-dependent confounding
        if diabetic:
            logits[_VA_MASK] -= self.rho * 2.5
            logits[~_VA_MASK] += self.rho * 0.5
            logits[_AB_MASK] += self.rho * 1.0

        # Physician preference — SCALED by physician_weight
        logits += self.physician_weight * self._physician_log_prefs[physician_type]

        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        return int(self.rng.choice(N_ACTIONS, p=probs))


# =============================================================================
# Worker Function
# =============================================================================

def _weak_iv_worker(
    physician_weight, n_episodes, run_idx, seed,
    n_physician_types=5, rho=0.6, gamma_discount=0.95,
):
    """
    Worker: single (physician_weight, run) pair.

    Runs both standard KIV and weak-IV robust KIV on the same data stream.
    Tracks cumulative reward, vaso recommendations, and weak-IV diagnostics.
    """
    _worker_init()

    env = SepsisEnvIV_WeakInstrument(
        rho=rho,
        n_physician_types=n_physician_types,
        physician_weight=physician_weight,
        gamma_discount=gamma_discount,
        max_episode_len=20,
        seed=seed + 1000 * run_idx,
    )

    state_dim = _STATE_DIM
    instrument_dim = n_physician_types
    rng = np.random.default_rng(seed + 12345 + run_idx)

    # --- Standard KIV agent ---
    std_agent = KernelIV_QLearning(
        state_dim=state_dim,
        n_actions=N_ACTIONS,
        instrument_dim=instrument_dim,
        D_s=150, D_z=100,
        gamma=gamma_discount,
        delta=0.1,
        rng=np.random.default_rng(seed + 77777 + run_idx),
    )

    # --- Weak-IV Robust KIV agent ---
    wiv_agent = WeakIV_KernelIV_QLearning(
        state_dim=state_dim,
        n_actions=N_ACTIONS,
        instrument_dim=instrument_dim,
        D_s=150, D_z=100,
        gamma=gamma_discount,
        delta=0.1,
        energy_threshold=0.95,
        tau_floor=1e-4,
        s_min=1e-3,
        tau_gate=0.01,
        eigen_interval=10,
        rng=np.random.default_rng(seed + 88888 + run_idx),
    )

    # --- Linear IV baseline ---
    liniv_agent = LinearIV_QLearning(
        state_dim=state_dim,
        n_actions=N_ACTIONS,
        instrument_dim=instrument_dim,
        gamma=gamma_discount,
        delta=0.1,
    )

    method_keys = ["behavior", "random", "naive", "kiv", "wiv", "liniv"]
    cumulative_rewards = {k: np.zeros(n_episodes) for k in method_keys}
    episode_rewards = {k: [] for k in method_keys}

    # --- Weak-IV diagnostics (per episode) ---
    diag_identified_rank = np.zeros(n_episodes)
    diag_lam_min = np.zeros(n_episodes)
    diag_kappa = np.zeros(n_episodes)
    diag_gated = np.zeros(n_episodes, dtype=bool)
    diag_energy = np.zeros(n_episodes)

    # Standard KIV diagnostics for comparison
    diag_std_ucb_width = np.zeros(n_episodes)
    diag_wiv_ucb_width = np.zeros(n_episodes)

    # Vasopressor recommendation at probe states
    probe_labels = list(_PROBE_STATES.keys())
    n_probes = len(probe_labels)
    probe_vecs = [_state_to_vector(_PROBE_STATES[lbl]) for lbl in probe_labels]
    vaso_rec_kiv = np.zeros((n_episodes, n_probes))
    vaso_rec_wiv = np.zeros((n_episodes, n_probes))
    vaso_rec_naive = np.zeros((n_episodes, n_probes))

    warmup_episodes = max(5, n_episodes // 20)
    # Compute expensive diagnostics (UCB widths, vaso recs) every diag_interval episodes
    diag_interval = max(1, n_episodes // 50)

    for ep in range(n_episodes):
        trajectory, diabetic = env.generate_episode()

        # ---- Behavior policy reward ----
        behavior_return = sum(
            gamma_discount**t * step[2]
            for t, step in enumerate(trajectory)
        )
        episode_rewards["behavior"].append(behavior_return)

        # ---- Recover initial state ----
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

        # ---- Agent-selected action rollouts ----
        def _run_agent(select_fn):
            agent_mdp = SepsisMDP(diabetic=diabetic,
                                  seed=int(rng.integers(0, 2**31)))
            agent_mdp.state = init_state_ints
            agent_mdp._done = False
            agent_return = 0.0
            disc = 1.0
            for t in range(env.max_episode_len):
                if agent_mdp._done:
                    break
                s_v = _state_to_vector(agent_mdp.state)
                if ep < warmup_episodes:
                    a = rng.integers(0, N_ACTIONS)
                else:
                    a = select_fn(s_v)
                _, r, done = agent_mdp.step(a)
                agent_return += disc * r
                disc *= gamma_discount
            return agent_return

        episode_rewards["naive"].append(
            _run_agent(lambda s: std_agent.select_action_naive(s, beta_scale=1.0)))
        episode_rewards["kiv"].append(
            _run_agent(lambda s: std_agent.select_action_kiv(s, beta_scale=1.0)))
        episode_rewards["wiv"].append(
            _run_agent(lambda s: wiv_agent.select_action(s, beta_scale=1.0)))
        episode_rewards["liniv"].append(
            _run_agent(lambda s: liniv_agent.select_action(s, beta_scale=1.0)))

        # ---- Update models ----
        for t, (s_vec, a_beh, r, s_next_vec, z_vec, done) in enumerate(trajectory):
            if done:
                target_kiv = r
                target_naive = r
                target_wiv = r
                target_liniv = r
            else:
                q_next_kiv = std_agent.q_values_kiv(s_next_vec, beta_scale=0.0)
                target_kiv = r + gamma_discount * np.max(q_next_kiv)

                q_next_naive = std_agent.q_values_naive(s_next_vec, beta_scale=0.0)
                target_naive = r + gamma_discount * np.max(q_next_naive)

                q_next_wiv = wiv_agent.q_values(s_next_vec, beta_scale=0.0)
                target_wiv = r + gamma_discount * np.max(q_next_wiv)

                q_next_liniv = liniv_agent.q_values(s_next_vec, beta_scale=0.0)
                target_liniv = r + gamma_discount * np.max(q_next_liniv)

            std_agent.update(s_vec, a_beh, target_kiv, z_vec,
                             target_naive=target_naive)
            wiv_agent.update(s_vec, a_beh, target_wiv, z_vec)
            liniv_agent.update(s_vec, a_beh, target_liniv, z_vec)

        # ---- Cumulative rewards ----
        for k in method_keys:
            prev = cumulative_rewards[k][ep - 1] if ep > 0 else 0.0
            cumulative_rewards[k][ep] = prev + episode_rewards[k][-1]

        # ---- Weak-IV diagnostics (cheap — every episode) ----
        diag_identified_rank[ep] = wiv_agent.mean_identified_rank
        diag_lam_min[ep] = wiv_agent.mean_lam_min
        diag_kappa[ep] = wiv_agent.mean_kappa
        diag_gated[ep] = wiv_agent.is_gated
        diag_energy[ep] = float(np.mean([
            m.energy_captured for m in wiv_agent.models
        ]))

        # ---- Expensive diagnostics: UCB widths + vaso recs (every diag_interval) ----
        compute_diag = (ep % diag_interval == 0) or (ep == n_episodes - 1)

        if compute_diag:
            # UCB width at reference probe (low_bp_normal_glucose), action 0
            ref_probe = probe_vecs[0]
            a_check = 0
            if std_agent._n_updates[a_check] >= 3:
                phi_x = std_agent.models[a_check].rff_x.phi(ref_probe)
                v = np.linalg.solve(std_agent.models[a_check].stage2.A, phi_x)
                s2 = float(phi_x.dot(v))
                beta_std = std_agent.models[a_check].beta_t(
                    int(std_agent._n_updates[a_check]), std_agent.delta)
                diag_std_ucb_width[ep] = beta_std * math.sqrt(max(s2, 1e-12))
            if wiv_agent._n_updates[a_check] >= 3:
                phi_x = wiv_agent.models[a_check].rff_x.phi(ref_probe)
                phi_x_proj = wiv_agent.models[a_check]._P @ phi_x
                v = np.linalg.solve(wiv_agent.models[a_check].stage2.A, phi_x_proj)
                s2 = float(phi_x_proj.dot(v))
                beta_wiv = wiv_agent.models[a_check].beta_t(
                    int(wiv_agent._n_updates[a_check]), wiv_agent.delta)
                diag_wiv_ucb_width[ep] = beta_wiv * math.sqrt(max(s2, 1e-12))

            # Vasopressor recommendations
            for p_idx, p_vec in enumerate(probe_vecs):
                a_kiv = std_agent.select_action_kiv(p_vec, beta_scale=0.0)
                a_naive = std_agent.select_action_naive(p_vec, beta_scale=0.0)
                a_wiv = wiv_agent.select_action_no_gate(p_vec, beta_scale=0.0)
                vaso_rec_kiv[ep, p_idx] = 1.0 if a_kiv in _VASO_ACTIONS else 0.0
                vaso_rec_naive[ep, p_idx] = 1.0 if a_naive in _VASO_ACTIONS else 0.0
                vaso_rec_wiv[ep, p_idx] = 1.0 if a_wiv in _VASO_ACTIONS else 0.0
        else:
            # Carry forward from previous episode
            if ep > 0:
                diag_std_ucb_width[ep] = diag_std_ucb_width[ep - 1]
                diag_wiv_ucb_width[ep] = diag_wiv_ucb_width[ep - 1]
                vaso_rec_kiv[ep] = vaso_rec_kiv[ep - 1]
                vaso_rec_naive[ep] = vaso_rec_naive[ep - 1]
                vaso_rec_wiv[ep] = vaso_rec_wiv[ep - 1]

    return {
        'physician_weight': physician_weight,
        'run': run_idx,
        'cumulative_rewards': {k: v.copy() for k, v in cumulative_rewards.items()},
        'episode_rewards': {k: list(v) for k, v in episode_rewards.items()},
        'n_episodes': n_episodes,
        # Weak-IV diagnostics
        'identified_rank': diag_identified_rank.copy(),
        'lam_min': diag_lam_min.copy(),
        'kappa': diag_kappa.copy(),
        'gated': diag_gated.copy(),
        'energy': diag_energy.copy(),
        'std_ucb_width': diag_std_ucb_width.copy(),
        'wiv_ucb_width': diag_wiv_ucb_width.copy(),
        # Vaso recommendations
        'vaso_rec_kiv': vaso_rec_kiv.copy(),
        'vaso_rec_naive': vaso_rec_naive.copy(),
        'vaso_rec_wiv': vaso_rec_wiv.copy(),
        'probe_labels': probe_labels,
        'gate_count': wiv_agent.gate_count,
    }


# =============================================================================
# Experiment Runner + Plotting
# =============================================================================

def exp_weak_iv(
    outdir: str,
    n_episodes: int = 1000,
    physician_weights: Tuple[float, ...] = (0.1, 0.5, 1.5, 3.0),
    n_runs: int = 15,
    rho: float = 0.6,
    seed: int = 10,
    gamma_discount: float = 0.95,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict:
    """
    Weak-instrument experiment: sweep instrument strength at fixed confounding.

    Args:
        physician_weights: scaling of physician logit contribution.
            Lower = weaker instrument. 0.1 ≈ nearly irrelevant.
        rho: fixed confounding strength.
    """
    ensure_dir(outdir)

    n_workers = max_workers or os.cpu_count()
    method_keys = ["behavior", "random", "naive", "kiv", "wiv", "liniv"]
    method_labels = {
        "behavior": "Behavior (confounded)",
        "random": "Random",
        "naive": "Naive Q-learning",
        "kiv": "Standard Kernel-IV",
        "wiv": "Weak-IV Robust KIV",
        "liniv": "Linear IV",
    }
    method_colors = {
        "behavior": "C7",
        "random": "C8",
        "naive": "C0",
        "kiv": "C2",
        "wiv": "C3",
        "liniv": "C1",
    }

    # Build tasks
    tasks = [
        (pw, n_episodes, r, seed, 5, rho, gamma_discount)
        for pw in physician_weights for r in range(n_runs)
    ]
    heartbeat(f"  Dispatching {len(tasks)} weak-IV tasks to {n_workers} workers...")

    worker_results = []
    _pool = (pool if pool is not None
             else ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init))
    try:
        futures = {_pool.submit(_weak_iv_worker, *args): args for args in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            worker_results.append(fut.result())
            if i % 5 == 0 or i == len(tasks):
                heartbeat(f"  [{i}/{len(tasks)}] weak-IV tasks done")
    finally:
        if pool is None:
            _pool.shutdown(wait=True)

    # ── Aggregate by physician_weight ─────────────────────────────────────
    all_results = {}
    for pw in physician_weights:
        pw_results = sorted(
            [r for r in worker_results if abs(r['physician_weight'] - pw) < 1e-6],
            key=lambda r: r['run'],
        )

        cum_rewards = {k: [] for k in method_keys}
        ep_rewards = {k: [] for k in method_keys}
        diag_rank = []
        diag_lmin = []
        diag_kap = []
        diag_gate = []
        diag_eng = []
        diag_std_ucb = []
        diag_wiv_ucb = []
        vaso_kiv = []
        vaso_naive = []
        vaso_wiv = []
        gate_counts = []

        for res in pw_results:
            for k in method_keys:
                cum_rewards[k].append(res['cumulative_rewards'][k])
                ep_rewards[k].append(res['episode_rewards'][k])
            diag_rank.append(res['identified_rank'])
            diag_lmin.append(res['lam_min'])
            diag_kap.append(res['kappa'])
            diag_gate.append(res['gated'])
            diag_eng.append(res['energy'])
            diag_std_ucb.append(res['std_ucb_width'])
            diag_wiv_ucb.append(res['wiv_ucb_width'])
            vaso_kiv.append(res['vaso_rec_kiv'])
            vaso_naive.append(res['vaso_rec_naive'])
            vaso_wiv.append(res['vaso_rec_wiv'])
            gate_counts.append(res['gate_count'])

        all_results[pw] = {
            'cum_rewards': cum_rewards,
            'ep_rewards': ep_rewards,
            'identified_rank': np.array(diag_rank),
            'lam_min': np.array(diag_lmin),
            'kappa': np.array(diag_kap),
            'gated': np.array(diag_gate),
            'energy': np.array(diag_eng),
            'std_ucb_width': np.array(diag_std_ucb),
            'wiv_ucb_width': np.array(diag_wiv_ucb),
            'vaso_kiv': np.array(vaso_kiv),
            'vaso_naive': np.array(vaso_naive),
            'vaso_wiv': np.array(vaso_wiv),
            'gate_counts': gate_counts,
            'probe_labels': pw_results[0]['probe_labels'],
            'n_episodes': n_episodes,
        }

    # ══════════════════════════════════════════════════════════════════════
    # PLOTS
    # ══════════════════════════════════════════════════════════════════════

    # Ensure output directory exists (may have been deleted between dispatch & plot)
    os.makedirs(outdir, exist_ok=True)

    eps_arr = np.arange(1, n_episodes + 1)

    # Compute oracle POMDP-optimal vasopressor rates for reference bands
    heartbeat("  Computing oracle vaso rates at probe states...")
    oracle_vaso = compute_oracle_vaso_rates(
        probe_states={k: v for k, v in _PROBE_STATES.items()
                      if k in ["low_bp_normal_glucose", "low_bp_high_glucose"]},
        n_mc=3000, gamma_disc=gamma_discount,
    )
    heartbeat("  Oracle vaso rates computed ✓")

    # ── Plot 1: Identified Rank vs. Instrument Strength ───────────────────
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for pw in physician_weights:
        data = all_results[pw]['identified_rank']  # (n_runs, n_episodes)
        # Take final-quarter mean per run
        final_q = data[:, -max(n_episodes // 4, 1):]
        mean_rank = np.mean(final_q)
        if final_q.shape[0] > 1:
            # mean_ci95 expects list of arrays; pass per-run means
            per_run_means = np.mean(final_q, axis=1)  # (n_runs,)
            n = len(per_run_means)
            se = np.std(per_run_means, ddof=1) / np.sqrt(n)
            t_crit = scipy.stats.t.ppf(0.975, n - 1) if n > 1 else 0
            ci = t_crit * se
            yerr_lo = ci
            yerr_hi = ci
        else:
            yerr_lo = yerr_hi = 0
        ax.errorbar(pw, mean_rank, yerr=[[yerr_lo], [yerr_hi]],
                     fmt='o-', capsize=5, markersize=8, color='C2')
    ax.set_xlabel("Physician Weight (Instrument Strength)")
    ax.set_ylabel("Identified Rank (of D_x = 150)")
    ax.set_title("How Much Can We Learn? Identified Dimensions vs. Instrument Strength")
    ax.axhline(150, color='gray', linestyle='--', alpha=0.4, label='Full rank (150)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weakiv_1_identified_rank.pdf"), dpi=150)
    plt.close(fig)
    heartbeat("  Plot 1: Identified rank ✓")

    # ── Plot 2: λ_min Trajectory Over Training ────────────────────────────
    fig, axes = plt.subplots(1, len(physician_weights), figsize=(4 * len(physician_weights), 4),
                              sharey=True)
    if len(physician_weights) == 1:
        axes = [axes]
    for ax, pw in zip(axes, physician_weights):
        data = all_results[pw]['lam_min']  # (n_runs, n_episodes)
        mean_val = np.mean(data, axis=0)
        lo_val = np.percentile(data, 10, axis=0)
        hi_val = np.percentile(data, 90, axis=0)
        ax.plot(eps_arr, mean_val, color='C2', label='Mean λ_min')
        ax.fill_between(eps_arr, lo_val, hi_val, alpha=0.2, color='C2')
        ax.axhline(0.01, color='red', linestyle='--', alpha=0.5, label='Gate threshold')
        ax.set_xlabel("Episode")
        ax.set_title(f"pw = {pw}")
        ax.set_yscale('log')
    axes[0].set_ylabel("λ_min(Ĥ_t)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Instrument Strength Diagnostic: λ_min Over Training", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weakiv_2_lam_min_trajectory.pdf"), dpi=150)
    plt.close(fig)
    heartbeat("  Plot 2: λ_min trajectory ✓")

    # ── Plot 3: Cumulative Reward — Standard KIV vs. Weak-IV Robust ──────
    fig, axes = plt.subplots(1, len(physician_weights),
                              figsize=(4 * len(physician_weights), 4), sharey=True)
    if len(physician_weights) == 1:
        axes = [axes]
    plot_methods = ["naive", "kiv", "wiv"]
    for ax, pw in zip(axes, physician_weights):
        for mk in plot_methods:
            arr = np.array(all_results[pw]['cum_rewards'][mk])
            mean_c = np.mean(arr, axis=0)
            lo_c = np.percentile(arr, 10, axis=0)
            hi_c = np.percentile(arr, 90, axis=0)
            ax.plot(eps_arr, mean_c, color=method_colors[mk],
                    label=method_labels[mk])
            ax.fill_between(eps_arr, lo_c, hi_c, alpha=0.15,
                            color=method_colors[mk])
        ax.set_xlabel("Episode")
        ax.set_title(f"pw = {pw}")
    axes[0].set_ylabel("Cumulative Reward")
    axes[0].legend(fontsize=7, loc='upper left')
    fig.suptitle(f"Cumulative Reward: Standard vs. Weak-IV Robust (ρ={rho})", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weakiv_3_cumulative_reward.pdf"), dpi=150)
    plt.close(fig)
    heartbeat("  Plot 3: Cumulative reward ✓")

    # ── Plot 4: Vaso Recommendation — KIV vs. Weak-IV at Probes ──────────
    probe_labels = all_results[physician_weights[0]]['probe_labels']
    focus_probes = ["low_bp_normal_glucose", "low_bp_high_glucose"]

    fig, axes = plt.subplots(len(focus_probes), len(physician_weights),
                              figsize=(4 * len(physician_weights), 4 * len(focus_probes)),
                              sharex=True, sharey=True)
    if len(physician_weights) == 1 and len(focus_probes) == 1:
        axes = np.array([[axes]])
    elif len(physician_weights) == 1:
        axes = axes[:, np.newaxis]
    elif len(focus_probes) == 1:
        axes = axes[np.newaxis, :]

    for pi, plbl in enumerate(focus_probes):
        p_idx = probe_labels.index(plbl)
        for ci, pw in enumerate(physician_weights):
            ax = axes[pi, ci]
            for mk, vkey, color in [
                ("Naive", 'vaso_naive', 'C0'),
                ("Std KIV", 'vaso_kiv', 'C2'),
                ("Weak-IV KIV", 'vaso_wiv', 'C3'),
            ]:
                data = all_results[pw][vkey][:, :, p_idx]  # (n_runs, n_episodes)
                # Smooth with rolling window
                window = max(n_episodes // 20, 5)
                smoothed = np.array([
                    np.convolve(run, np.ones(window)/window, mode='valid')
                    for run in data
                ])
                x_sm = np.arange(window, n_episodes + 1)[:smoothed.shape[1]]
                mean_s = np.mean(smoothed, axis=0)
                ax.plot(x_sm, mean_s, color=color, label=mk)
            # Oracle POMDP band
            if plbl in oracle_vaso:
                orc = oracle_vaso[plbl]
                orc_lo, orc_hi = orc['vaso_rate_ci']
                orc_mid = orc['vaso_rate_softmax']
                ax.axhspan(orc_lo, orc_hi, color='gold', alpha=0.18, zorder=0)
                ax.axhline(orc_mid, color='goldenrod', ls='--', lw=1.5,
                           alpha=0.7, zorder=1,
                           label='Oracle POMDP' if (pi == 0 and ci == 0) else None)
            if pi == 0:
                ax.set_title(f"pw = {pw}")
            if ci == 0:
                orc_str = ""
                if plbl in oracle_vaso:
                    orc_str = f"\n(oracle ≈ {oracle_vaso[plbl]['vaso_rate_softmax']:.0%})"
                ax.set_ylabel(f"{plbl}{orc_str}\nVaso Rec. Rate")
            if pi == len(focus_probes) - 1:
                ax.set_xlabel("Episode")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Vasopressor Recommendation Rate vs Oracle", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weakiv_4_vaso_recommendation.pdf"), dpi=150)
    plt.close(fig)
    heartbeat("  Plot 4: Vaso recommendation ✓")

    # ── Plot 5: UCB Width Comparison ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4.5))
    std_widths_final = []
    wiv_widths_final = []
    for pw in physician_weights:
        std_data = all_results[pw]['std_ucb_width'][:, -n_episodes // 4:]
        wiv_data = all_results[pw]['wiv_ucb_width'][:, -n_episodes // 4:]
        std_widths_final.append(np.mean(std_data))
        wiv_widths_final.append(np.mean(wiv_data))

    x_pos = np.arange(len(physician_weights))
    width = 0.35
    ax.bar(x_pos - width/2, std_widths_final, width, label='Standard KIV',
           color='C2', alpha=0.7)
    ax.bar(x_pos + width/2, wiv_widths_final, width, label='Weak-IV Robust',
           color='C3', alpha=0.7)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{pw}" for pw in physician_weights])
    ax.set_xlabel("Physician Weight (Instrument Strength)")
    ax.set_ylabel("Mean UCB Width")
    ax.set_title("UCB Confidence Width by Method and Instrument Strength")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weakiv_5_ucb_widths.pdf"), dpi=150)
    plt.close(fig)
    heartbeat("  Plot 5: UCB widths ✓")

    # ── Plot 6: Gate Trigger Frequency (first-25% vs last-25%) ──────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    n_q1 = max(n_episodes // 4, 1)   # first quarter boundary
    n_q4_start = n_episodes - n_q1   # last quarter start

    early_means, late_means = [], []
    early_cis, late_cis = [], []

    for pw in physician_weights:
        gated_arr = all_results[pw]['gated']  # (n_runs, n_episodes) boolean
        # Mean gate rate per run in first 25% and last 25%
        early_rates = gated_arr[:, :n_q1].mean(axis=1)
        late_rates  = gated_arr[:, n_q4_start:].mean(axis=1)

        for rates, means_list, cis_list in [
            (early_rates, early_means, early_cis),
            (late_rates, late_means, late_cis),
        ]:
            m = np.mean(rates)
            means_list.append(m)
            if len(rates) > 1:
                n_r = len(rates)
                se_r = np.std(rates, ddof=1) / np.sqrt(n_r)
                ci_r = scipy.stats.t.ppf(0.975, n_r - 1) * se_r
                cis_list.append(ci_r)
            else:
                cis_list.append(0)

    bar_w = 0.35
    ax.bar(x_pos - bar_w/2, early_means, bar_w,
           yerr=early_cis, capsize=5, color='C4', alpha=0.55, label='First 25%')
    ax.bar(x_pos + bar_w/2, late_means, bar_w,
           yerr=late_cis, capsize=5, color='C4', alpha=0.9, label='Last 25%')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{pw}" for pw in physician_weights])
    ax.set_xlabel("Physician Weight (Instrument Strength)")
    ax.set_ylabel("Fraction of Episodes Gated")
    ax.set_title("Safe Mode Activation: First vs. Last Quarter of Training")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weakiv_6_gate_frequency.pdf"), dpi=150)
    plt.close(fig)
    heartbeat("  Plot 6: Gate frequency (first-25% vs last-25%) ✓")

    # ── Plot 7: Final Reward Dot-Whisker ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    bar_methods = ["naive", "kiv", "wiv", "liniv"]
    n_methods = len(bar_methods)
    x_base = np.arange(len(physician_weights))
    total_width = 0.7
    bar_w = total_width / n_methods

    for mi, mk in enumerate(bar_methods):
        means = []
        cis_lo = []
        cis_hi = []
        for pw in physician_weights:
            arr = np.array(all_results[pw]['ep_rewards'][mk])
            # last quarter
            last_q = arr[:, -max(n_episodes // 4, 1):]
            m = np.mean(last_q)
            if last_q.shape[0] > 1:
                per_run = np.mean(last_q, axis=1)
                n_r = len(per_run)
                se_r = np.std(per_run, ddof=1) / np.sqrt(n_r)
                ci_r = scipy.stats.t.ppf(0.975, n_r - 1) * se_r
                cis_lo.append(ci_r)
                cis_hi.append(ci_r)
            else:
                cis_lo.append(0)
                cis_hi.append(0)
            means.append(m)
        offset = (mi - n_methods / 2 + 0.5) * bar_w
        ax.errorbar(x_base + offset, means,
                     yerr=[cis_lo, cis_hi],
                     fmt='o', capsize=4, color=method_colors[mk],
                     label=method_labels[mk], markersize=6)

    ax.set_xticks(x_base)
    ax.set_xticklabels([f"pw={pw}" for pw in physician_weights])
    ax.set_xlabel("Physician Weight (Instrument Strength)")
    ax.set_ylabel("Mean Per-Episode Reward (last 25%)")
    ax.set_title(f"Final Reward Comparison Across Instrument Strengths (ρ={rho})")
    ax.legend(fontsize=8)
    ax.axhline(0, color='gray', linestyle='-', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weakiv_7_final_reward.pdf"), dpi=150)
    plt.close(fig)
    heartbeat("  Plot 7: Final reward dot-whisker ✓")

    heartbeat(f"  All weak-IV plots saved to {outdir}")

    # ── Statistical Significance Tables ─────────────────────────────────
    heartbeat("  Computing statistical significance tables...")
    compare_keys = ["naive", "kiv", "liniv"]
    baseline_key = "wiv"

    sig_txt = "Statistical Significance — Weak-IV Experiment\n"
    sig_txt += f"Fixed confounding ρ = {rho}\n"
    sig_txt += "Metric: mean per-episode reward (last 25% of episodes)\n"
    sig_txt += "Baseline: Weak-IV Robust KIV  |  Test: paired t-test across runs\n"
    sig_txt += "=" * 85 + "\n"

    sig_latex = ("% Auto-generated significance tables — Weak-IV Experiment\n"
                 f"% Fixed confounding rho = {rho}\n"
                 "% Metric: mean per-episode reward (last 25% of episodes)\n\n")

    for pw in physician_weights:
        tail_start_sig = n_episodes - max(n_episodes // 4, 1)
        per_run_reward = {}
        for k in [baseline_key] + compare_keys:
            ep_arr = np.array(all_results[pw]['ep_rewards'][k])  # (n_runs, n_episodes)
            per_run_reward[k] = np.mean(ep_arr[:, tail_start_sig:], axis=1)

        baseline_vals = per_run_reward[baseline_key]

        # ---- Plain text ----
        sig_txt += f"\npw = {pw} (instrument strength)\n"
        sig_txt += f"{'Method':<25s} {'Mean Reward':<15s} {'95% CI':<22s} {'p-value':<10s} {'Sig':<5s}\n"
        sig_txt += "-" * 85 + "\n"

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

        sig_txt += "-" * 85 + "\n"
        sig_txt += "Significance levels: *** p<0.001, ** p<0.01, * p<0.05\n"

        # ---- LaTeX ----
        sig_latex += f"\\begin{{table}}[htbp]\n  \\centering\n"
        sig_latex += (f"  \\caption{{Weak-IV: Statistical Significance "
                      f"($\\rho = {rho:.1f}$, pw $= {pw}$)}}\n")
        sig_latex += f"  \\label{{tab:weakiv_sig_pw{str(pw).replace('.', '_')}}}\n"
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

    with open(os.path.join(outdir, "weakiv_significance.txt"), "w") as f:
        f.write(sig_txt)
    with open(os.path.join(outdir, "weakiv_significance.tex"), "w") as f:
        f.write(sig_latex)
    heartbeat(f"[OK] Saved weak-IV significance tables to {outdir}")

    # ── Persist results to experiment store ──────────────────────────────
    for pw in physician_weights:
        save_data = {
            "cum_rewards": {k: np.array(v) for k, v in all_results[pw]["cum_rewards"].items()},
            "ep_rewards": {k: np.array(v) for k, v in all_results[pw]["ep_rewards"].items()},
            "identified_rank": all_results[pw]["identified_rank"],
            "lam_min": all_results[pw]["lam_min"],
            "kappa": all_results[pw]["kappa"],
            "gated": all_results[pw]["gated"],
            "energy": all_results[pw]["energy"],
            "std_ucb_width": all_results[pw]["std_ucb_width"],
            "wiv_ucb_width": all_results[pw]["wiv_ucb_width"],
            "vaso_kiv": all_results[pw]["vaso_kiv"],
            "vaso_naive": all_results[pw]["vaso_naive"],
            "vaso_wiv": all_results[pw]["vaso_wiv"],
            "gate_counts": all_results[pw]["gate_counts"],
            "probe_labels": all_results[pw]["probe_labels"],
        }
        save_experiment(
            experiment="weak_iv_sepsis",
            config={"physician_weight": pw, "rho": rho, "n_episodes": n_episodes,
                    "n_runs": n_runs, "seed": seed},
            data=save_data,
            metadata={"outdir": outdir, "gamma_discount": gamma_discount},
        )

    return all_results


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Weak-IV Robust Kernel-IV Experiment")
    parser.add_argument("--outdir", default="results_weak_iv")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--rho", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--weights", type=str, default="0.1,0.5,1.5,3.0",
                        help="Comma-separated physician weights")
    args = parser.parse_args()

    weights = tuple(float(w) for w in args.weights.split(","))

    heartbeat("=" * 60)
    heartbeat("Weak-IV Robust Kernel-IV Experiment")
    heartbeat("=" * 60)
    t0 = time.time()

    exp_weak_iv(
        outdir=args.outdir,
        n_episodes=args.episodes,
        physician_weights=weights,
        n_runs=args.runs,
        rho=args.rho,
        seed=args.seed,
        max_workers=args.workers,
    )

    heartbeat(f"Done in {time.time() - t0:.1f}s")
