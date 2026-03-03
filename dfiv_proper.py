#!/usr/bin/env python3
"""
Proper DFIV Implementation — Truly Online / Single-Pass
========================================================

Based on DFIV (Xu et al., 2020) but adapted to be FAIR against Kernel-IV:
- NO replay buffer: each observation is seen exactly once
- Single-sample SGD: 1 gradient step per observation (not mini-batch)
- Incremental ridge: rank-1 updates to sufficient statistics (like Kernel-IV)

This ensures the same computational model as Kernel-IV:
  observe (z, x, y) → fixed amount of computation → move on.

Key change from batch DFIV:
- OLD: replay buffer + mini-batch SGD + refit ridge on entire buffer
- NEW: single-sample SGD + rank-1 sufficient statistic updates
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, List


class TreatmentNet(nn.Module):
    """Neural network for learning treatment features ψ_θX(X)"""
    def __init__(self, input_dim: int = 1, hidden_dims: List[int] = [32, 16], output_dim: int = 16):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class InstrumentalNet(nn.Module):
    """Neural network for learning instrument features ψ_θZ(Z)"""
    def __init__(self, input_dim: int = 1, hidden_dims: List[int] = [64, 32], output_dim: int = 16):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.LayerNorm(output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class ProperDFIV:
    """
    Truly online DFIV with single-pass updates.

    Each update(z, x, y):
    1. Single-sample SGD: 1 gradient step on the current (z, x, y) observation
    2. Rank-1 update to sufficient statistics for ridge regression
    3. Solve for ridge weights from accumulated statistics

    NO replay buffer. NO batch retraining. Same computational model as Kernel-IV.
    """

    def __init__(self, dz: int = 1, dx: int = 1, feature_dim: int = 16,
                 lam1: float = 1.0, lam2: float = 1.0,
                 lr_instrumental: float = 1e-3, lr_treatment: float = 1e-3):
        """
        Args:
            dz: Dimension of instrument
            dx: Dimension of treatment
            feature_dim: Output dimension of neural network features
            lam1: Regularization for stage 1
            lam2: Regularization for stage 2
            lr_instrumental: Learning rate for instrumental network
            lr_treatment: Learning rate for treatment network
        """
        self.dz = dz
        self.dx = dx
        self.feature_dim = feature_dim
        self.lam1 = lam1
        self.lam2 = lam2

        # Neural networks for feature learning
        self.instrumental_net = InstrumentalNet(dz, [64, 32], feature_dim)
        self.treatment_net = TreatmentNet(dx, [32, 16], feature_dim)

        # Optimizers (single-sample SGD via Adam)
        self.instrumental_opt = optim.Adam(self.instrumental_net.parameters(), lr=lr_instrumental)
        self.treatment_opt = optim.Adam(self.treatment_net.parameters(), lr=lr_treatment)

        # Incremental sufficient statistics for stage 1 ridge:
        #   V = (Φ_z^T Φ_z + λ₁I)^{-1} Φ_z^T Φ_x
        # We maintain: S1_zz = Σ φ_z φ_z^T + λ₁I  and  S1_zx = Σ φ_z φ_x^T
        self.S1_zz = lam1 * torch.eye(feature_dim)
        self.S1_zx = torch.zeros(feature_dim, feature_dim)

        # Incremental sufficient statistics for stage 2 ridge:
        #   u = (Φ_xhat^T Φ_xhat + λ₂I)^{-1} Φ_xhat^T Y
        # We maintain: S2_xx = Σ φ_xhat φ_xhat^T + λ₂I  and  S2_xy = Σ φ_xhat * y
        self.S2_xx = lam2 * torch.eye(feature_dim)
        self.S2_xy = torch.zeros(feature_dim, 1)

        # Ridge regression weights
        self.stage1_weight = None  # V: maps instrumental features -> treatment features
        self.stage2_weight = None  # u: maps treatment features -> outcome

        # Track number of updates
        self.n_updates = 0

    def _single_sample_sgd(self, z_t: torch.Tensor, x_t: torch.Tensor, y_t: torch.Tensor):
        """
        Single-sample gradient step on current observation.

        Stage 1: update instrumental_net to predict treatment features from instrument features
        Stage 2: update treatment_net to predict outcome from predicted treatment features

        Each stage does exactly 1 gradient step (not multiple iterations).
        """
        # --- Stage 1: update instrumental network ---
        # Freeze treatment network, learn instrumental features
        with torch.no_grad():
            treatment_features = self.treatment_net(x_t)  # (1, feature_dim)

        self.instrumental_net.train()
        self.instrumental_opt.zero_grad()

        instrumental_features = self.instrumental_net(z_t)  # (1, feature_dim)

        # Single-sample stage 1 loss: ||φ_x - φ_z · V_current||²
        # Use current V if available, otherwise just MSE between features
        if self.stage1_weight is not None:
            pred = instrumental_features @ self.stage1_weight
            loss1 = torch.mean((treatment_features - pred) ** 2)
        else:
            # Before any V exists, minimize feature distance directly
            loss1 = torch.mean((treatment_features - instrumental_features) ** 2)

        loss1.backward()
        self.instrumental_opt.step()

        # --- Stage 2: update treatment network ---
        # Freeze instrumental network, learn treatment features
        with torch.no_grad():
            instrumental_features = self.instrumental_net(z_t)  # re-extract with updated weights

        self.treatment_net.train()
        self.treatment_opt.zero_grad()

        treatment_features = self.treatment_net(x_t)  # (1, feature_dim)

        # Single-sample stage 2 loss
        if self.stage1_weight is not None and self.stage2_weight is not None:
            # Use current V to get predicted treatment features, then predict y
            with torch.no_grad():
                phi_x_hat = instrumental_features @ self.stage1_weight
            # But we need gradient through treatment_net for the ridge objective
            # Loss: ||y - u^T φ_x||²  (structural function learning)
            pred_y = treatment_features @ self.stage2_weight
            loss2 = (y_t - pred_y) ** 2
        else:
            # Before weights exist, just minimize prediction error with identity mapping
            loss2 = (y_t - treatment_features.mean()) ** 2

        loss2 = loss2.mean()
        loss2.backward()
        self.treatment_opt.step()

    def _rank1_update(self, z_t: torch.Tensor, x_t: torch.Tensor, y_t: torch.Tensor):
        """
        Rank-1 update to sufficient statistics using current NN features.
        Then solve for ridge weights.

        This is identical in spirit to Kernel-IV's Woodbury updates,
        but uses learned NN features instead of fixed RFF features.
        """
        with torch.no_grad():
            self.instrumental_net.eval()
            self.treatment_net.eval()

            phi_z = self.instrumental_net(z_t).squeeze(0)  # (feature_dim,)
            phi_x = self.treatment_net(x_t).squeeze(0)      # (feature_dim,)

            # Stage 1: rank-1 update
            # S1_zz += φ_z φ_z^T,  S1_zx += φ_z φ_x^T
            self.S1_zz += torch.outer(phi_z, phi_z)
            self.S1_zx += torch.outer(phi_z, phi_x)

            # Solve stage 1: V = S1_zz^{-1} S1_zx
            self.stage1_weight = torch.linalg.solve(self.S1_zz, self.S1_zx)

            # Predicted treatment feature for this observation
            phi_x_hat = phi_z @ self.stage1_weight  # (feature_dim,)

            # Stage 2: rank-1 update
            # S2_xx += φ_xhat φ_xhat^T,  S2_xy += φ_xhat * y
            self.S2_xx += torch.outer(phi_x_hat, phi_x_hat)
            self.S2_xy += phi_x_hat.unsqueeze(1) * y_t

            # Solve stage 2: u = S2_xx^{-1} S2_xy
            self.stage2_weight = torch.linalg.solve(self.S2_xx, self.S2_xy)

    def update(self, z: np.ndarray, x: np.ndarray, y: float):
        """
        Online update with new observation — truly single-pass.

        1. Single-sample SGD (1 gradient step on this observation)
        2. Rank-1 update to sufficient statistics
        3. Solve for ridge weights

        NO buffer. NO replay. NO batch retraining.
        """
        z_t = torch.tensor(z, dtype=torch.float32).reshape(1, self.dz)
        x_t = torch.tensor(x, dtype=torch.float32).reshape(1, self.dx)
        y_t = torch.tensor([[y]], dtype=torch.float32)

        # Step 1: Single-sample SGD to update NN features
        self._single_sample_sgd(z_t, x_t, y_t)

        # Step 2: Rank-1 update to sufficient statistics + solve ridge
        self._rank1_update(z_t, x_t, y_t)

        self.n_updates += 1

    def predict_y_from_x(self, x: np.ndarray) -> float:
        """Predict outcome from treatment (structural function)."""
        if self.stage2_weight is None:
            return 0.0

        x_t = torch.tensor(x, dtype=torch.float32).reshape(-1, self.dx)
        with torch.no_grad():
            self.treatment_net.eval()
            treatment_features = self.treatment_net(x_t)
            pred = treatment_features @ self.stage2_weight
        return float(pred.item())

    def predict_y_from_z(self, z: np.ndarray) -> float:
        """Predict outcome from instruments."""
        if self.stage1_weight is None or self.stage2_weight is None:
            return 0.0

        z_t = torch.tensor(z, dtype=torch.float32).reshape(-1, self.dz)
        with torch.no_grad():
            self.instrumental_net.eval()
            instrumental_features = self.instrumental_net(z_t)
            predicted_treatment_features = instrumental_features @ self.stage1_weight
            pred = predicted_treatment_features @ self.stage2_weight
        return float(pred.item())

    # VECTORIZED BATCH PREDICTION
    def predict_y_from_z_batch(self, Z_batch: np.ndarray) -> np.ndarray:
        """Vectorized batch prediction from instruments."""
        if self.stage1_weight is None or self.stage2_weight is None:
            return np.zeros(Z_batch.shape[0])

        z_t = torch.tensor(Z_batch, dtype=torch.float32)
        with torch.no_grad():
            self.instrumental_net.eval()
            instrumental_features = self.instrumental_net(z_t)
            predicted_treatment_features = instrumental_features @ self.stage1_weight
            preds = predicted_treatment_features @ self.stage2_weight

        return preds.squeeze().numpy()

    def var_proxy_from_z(self, z: np.ndarray) -> float:
        """
        Variance proxy for UCB.
        Uses incremental sufficient statistics (no buffer scan).
        σ² = φ_xhat^T S2_xx^{-1} φ_xhat
        """
        if self.stage1_weight is None:
            return 1.0

        z_t = torch.tensor(z, dtype=torch.float32).reshape(-1, self.dz)

        with torch.no_grad():
            self.instrumental_net.eval()
            instrumental_features = self.instrumental_net(z_t)
            predicted_treatment_features = instrumental_features @ self.stage1_weight

            # Variance from accumulated Gram matrix (no buffer needed)
            phi = predicted_treatment_features.squeeze(0)  # (feature_dim,)
            v = torch.linalg.solve(self.S2_xx, phi.unsqueeze(1))
            variance = float((phi @ v.squeeze(1)).item())

        return max(variance, 1e-6)


# ==========================
# Sources:
# - Official DFIV Implementation: https://github.com/liyuan9988/DeepFeatureIV
# - Paper: https://arxiv.org/abs/2010.07154
# - Adapted for truly online/single-pass setting (fair comparison with Kernel-IV)
# ==========================
