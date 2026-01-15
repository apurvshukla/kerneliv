#!/usr/bin/env python3
"""
Complete Corrected Experiment Code

All bugs fixed + Fair comparison where Naive also observes context Z
"""

from __future__ import annotations
import os, sys, math, time
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
import numpy as np
import matplotlib.pyplot as plt


def make_progress():
    force = os.environ.get("TQDM_FORCE", "1") == "1"
    try:
        from tqdm.auto import tqdm as _tqdm
    except:
        try:
            from tqdm import tqdm as _tqdm
        except:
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
        except:
            print(msg, flush=True)
    
    return pbar, heartbeat

pbar, heartbeat = make_progress()


def set_seed(seed: int = 0) -> None:
    np.random.seed(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


@dataclass
class RFF:
    input_dim: int
    n_features: int
    sigma: float
    rng: np.random.Generator

    def __post_init__(self) -> None:
        self.W = self.rng.normal(0.0, 1.0/self.sigma, (self.n_features, self.input_dim))
        self.b = self.rng.uniform(0.0, 2.0*np.pi, (self.n_features,))

    def phi(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x).reshape(-1)
        return np.sqrt(2.0/self.n_features) * np.cos(self.W @ x + self.b)


class OnlineRidge:
    def __init__(self, d: int, lam: float = 1.0):
        self.d, self.lam = d, lam
        self.A = lam * np.eye(d)
        self.b = np.zeros(d)
        self._w = None

    def update(self, phi: np.ndarray, y: float):
        phi = np.asarray(phi).reshape(self.d)
        self.A += np.outer(phi, phi)
        self.b += phi * float(y)
        self._w = None

    def w(self):
        if self._w is None:
            self._w = np.linalg.solve(self.A, self.b)
        return self._w

    def predict(self, phi: np.ndarray):
        return float(self.w().dot(np.asarray(phi).reshape(self.d)))

    def var_proxy(self, phi: np.ndarray):
        phi = np.asarray(phi).reshape(self.d)
        v = np.linalg.solve(self.A, phi)
        return float(phi.dot(v))


class OnlineLinearIV:
    def __init__(self, dz: int, dx: int, lam1=1.0, lam2=1.0):
        self.dz, self.dx = dz, dx
        self.Szz = lam1 * np.eye(dz)
        self.Szx = np.zeros((dz, dx))
        self.Sxx = lam2 * np.eye(dx)
        self.Sxy = np.zeros(dx)
        self._Pi = None
        self._beta = None

    def update(self, z, x, y):
        z = np.asarray(z).reshape(self.dz)
        x = np.asarray(x).reshape(self.dx)
        self.Szz += np.outer(z, z)
        self.Szx += np.outer(z, x)
        self._Pi = None

        self.Sxx += np.outer(x, x)
        self.Sxy += x * float(y)

        self._beta = None

    def Pi(self):
        if self._Pi is None:
            self._Pi = np.linalg.solve(self.Szz, self.Szx)
        return self._Pi

    def predict_xhat(self, z):
        return np.asarray(z).reshape(self.dz) @ self.Pi()

    def beta(self):
        if self._beta is None:
            self._beta = np.linalg.solve(self.Sxx, self.Sxy)
        return self._beta

    def predict_y_from_z(self, z):
        return float(self.beta().dot(self.predict_xhat(z)))

    def predict_y_from_xhat(self, xhat):
        return float(self.beta().dot(np.asarray(xhat).reshape(self.dx)))

    def var_proxy_from_xhat(self, xhat):
        xhat = np.asarray(xhat).reshape(self.dx)
        return float(xhat.dot(np.linalg.solve(self.Sxx, xhat)))
    
    def predict_y_from_x(self, x):
        """
        Structural prediction at any hypothetical x.
        Uses the 2SLS beta as the structural slope.
        """
        x = np.asarray(x).reshape(self.dx)
        return float(self.beta().dot(x))

    def var_proxy_from_x(self, x):
        """
        Uncertainty for UCB at a given x.
        """
        x = np.asarray(x).reshape(self.dx)
        v = np.linalg.solve(self.Sxx, x)
        return float(x.dot(v))


class OnlineKIV_RFF_2SLS:
    def __init__(self, dz, rff_z, rff_x, lam1=1.0, lam2=1.0):
        self.dz = dz
        self.rff_z, self.rff_x = rff_z, rff_x
        self.Dz, self.Dx = rff_z.n_features, rff_x.n_features
        self.stage1 = [OnlineRidge(self.Dz, lam1) for _ in range(self.Dx)]
        self.stage2 = OnlineRidge(self.Dx, lam2)

    def update(self, z, x, y):
        z = np.asarray(z).reshape(self.dz)
        x = np.asarray(x).reshape(-1)
        phi_z = self.rff_z.phi(z)
        phi_x = self.rff_x.phi(x)  # from observed x

        for k in range(self.Dx):
            self.stage1[k].update(phi_z, float(phi_x[k]))
        phi_x_hat = self.predict_phi_x_hat_from_z(z)
        self.stage2.update(phi_x_hat, float(y))

    def predict_phi_x_hat_from_z(self, z):
        phi_z = self.rff_z.phi(np.asarray(z).reshape(self.dz))
        return np.array([m.predict(phi_z) for m in self.stage1])

    def predict_y_from_z(self, z):
        return self.stage2.predict(self.predict_phi_x_hat_from_z(z))

    def ucb_from_z(self, z, beta):
        phi_x_hat = self.predict_phi_x_hat_from_z(z)
        mu = self.stage2.predict(phi_x_hat)
        s2 = self.stage2.var_proxy(phi_x_hat)
        return float(mu + beta * math.sqrt(max(s2, 1e-12)))
    
    def predict_y_from_x(self, x):
        """
        Structural prediction at any hypothetical x
        by passing phi_x(x) through the second-stage ridge model.
        """
        x = np.asarray(x).reshape(-1)
        phi_x = self.rff_x.phi(x)
        return self.stage2.predict(phi_x)

    def ucb_from_x(self, x, beta):
        """
        UCB on structural value at a given x.
        """
        x = np.asarray(x).reshape(-1)
        phi_x = self.rff_x.phi(x)
        mu = self.stage2.predict(phi_x)
        s2 = self.stage2.var_proxy(phi_x)
        return float(mu + beta * math.sqrt(max(s2, 1e-12)))



def make_nonlinear_f(dx):
    a = np.linspace(0.6, 1.2, dx)
    b = np.linspace(-0.25, -0.08, dx)
    def f(x):
        x = np.asarray(x).reshape(dx)
        return float(a.dot(x) + b.dot(x**2) + 1.3*np.tanh(0.9*x[0]) + 
                     0.35*np.sin(1.1*x[0]*(x[1] if dx>1 else 1.0)))
    return f


def g_nonlinear(Z, dx):
    Z = np.asarray(Z)
    z1 = Z[:, 0]
    z2 = Z[:, 1] if Z.shape[1]>1 else 0.0
    z3 = Z[:, 2] if Z.shape[1]>2 else 0.0
    x1 = 0.9*np.tanh(0.8*z1+0.4*z2) + 0.25*np.sin(1.3*z3)
    if dx == 1:
        return x1.reshape(-1, 1)
    x2 = 0.7*np.sin(0.9*z2) + 0.3*(z1*z3)/(1.0+z1**2) + 0.2*np.tanh(z1-z2)
    return np.stack([x1, x2], axis=1)


def generate_synth_regression_stream(T, dz, dx, rho, sigma_eps=0.3, sigma_eta=0., seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(T, dz))
    X_clean = g_nonlinear(Z, dx)
    u, v = rng.normal(size=T), rng.normal(size=T)
    eta = sigma_eta * (rho*u + math.sqrt(max(1-rho**2, 0.0))*v)
    eps = rng.normal(scale=sigma_eps, size=(T, dx))
    eps[:, 0] = sigma_eps * u
    X_obs = X_clean + eps
    f = make_nonlinear_f(dx)
    Y = np.array([f(X_obs[t]) + eta[t] for t in range(T)])
    return Z, X_obs, Y, X_clean


def exp_regression_causal_eval(outdir, T=4000, dz=3, dx=2, rhos=(0.0,0.3,0.6), n_runs=10, seed=0):
    ensure_dir(outdir)
    f = make_nonlinear_f(dx)
    rng_test = np.random.default_rng(123)
    n_test = 400
    Z_test = rng_test.normal(size=(n_test, dz))
    X_clean_test = g_nonlinear(Z_test, dx)
    Y_clean_test = np.array([f(X_clean_test[i]) for i in range(n_test)])
    
    D_z, D_x = 250, 250
    sigma_z, sigma_x = 1.0, 1.0
    lam1, lam2 = 1.0, 1.0
    
    for rho in pbar(list(rhos), desc="Regression rho sweep", position=0, leave=True):
        mse_ts = {"naive": [], "liniv": [], "kiv": []}
        preds_final = {"naive": [], "liniv": [], "kiv": []}
        
        for r in pbar(range(n_runs), desc=f"Runs rho={rho:.2f}", position=1, leave=False):
            Z, X_obs, Y, _ = generate_synth_regression_stream(T, dz, dx, rho, seed=seed+1000*r)
            rng = np.random.default_rng(seed+999+r)
            rff_z = RFF(dz, D_z, sigma_z, rng)
            rff_x = RFF(dx, D_x, sigma_x, rng)
            
            naive = OnlineRidge(D_x, lam2)
            liniv = OnlineLinearIV(dz, dx, lam1, lam2)
            kiv = OnlineKIV_RFF_2SLS(dz, rff_z, rff_x, lam1, lam2)
            
            eval_every = max(50, T//80)
            steps = list(range(0, T, eval_every))
            if (T-1) not in steps:
                steps.append(T-1)
            
            mse_naive = np.zeros(len(steps))
            mse_liniv = np.zeros(len(steps))
            mse_kiv = np.zeros(len(steps))
            
            t0, si = time.time(), 0
            for t in pbar(range(T), desc="t", position=2, leave=False):
                naive.update(rff_x.phi(X_obs[t]), Y[t])
                liniv.update(Z[t], X_obs[t], Y[t])
                kiv.update(Z[t], X_obs[t], Y[t])
                
                if t in steps:
                    predN = np.array([naive.predict(rff_x.phi(X_clean_test[i])) for i in range(n_test)])
                    predL = np.array([liniv.predict_y_from_z(Z_test[i]) for i in range(n_test)])
                    predK = np.array([kiv.predict_y_from_z(Z_test[i]) for i in range(n_test)])
                    mse_naive[si] = np.mean((predN - Y_clean_test)**2)
                    mse_liniv[si] = np.mean((predL - Y_clean_test)**2)
                    mse_kiv[si] = np.mean((predK - Y_clean_test)**2)
                    si += 1
                
                if (t+1) % 800 == 0:
                    heartbeat(f"[reg rho={rho:.2f} run={r}] t={t+1}/{T} elapsed={time.time()-t0:.1f}s")
            
            mse_ts["naive"].append(mse_naive)
            mse_ts["liniv"].append(mse_liniv)
            mse_ts["kiv"].append(mse_kiv)
            
            predN = np.array([naive.predict(rff_x.phi(X_clean_test[i])) for i in range(n_test)])
            predL = np.array([liniv.predict_y_from_z(Z_test[i]) for i in range(n_test)])
            predK = np.array([kiv.predict_y_from_z(Z_test[i]) for i in range(n_test)])
            preds_final["naive"].append(predN)
            preds_final["liniv"].append(predL)
            preds_final["kiv"].append(predK)
        
        def mean_std(curves):
            A = np.stack(curves, axis=0)
            return A.mean(axis=0), A.std(axis=0)
        
        x_steps = np.array([s+1 for s in steps])
        
        plt.figure()
        for key, label in [("naive", "Naive kernel (no IV)"), ("liniv", "Linear IV"), 
                          ("kiv", "Kernel-IV (RFF 2SLS)")]:
            m, s = mean_std(mse_ts[key])
            plt.plot(x_steps, m, label=label)
            plt.fill_between(x_steps, m-s, m+s, alpha=0.2)
        plt.xlabel("t")
        plt.ylabel("Causal test MSE")
        plt.title(f"Regression (rho={rho:.2f})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"reg_causal_mse_rho{rho:.2f}.png"), dpi=200)
        plt.close()
        
        plt.figure()
        names = ["naive", "liniv", "kiv"]
        labels = ["Naive", "Linear IV", "Kernel-IV"]
        bias2, var = [], []
        for key in names:
            P = np.stack(preds_final[key], axis=0)
            mu = P.mean(axis=0)
            bias2.append(np.mean((mu - Y_clean_test)**2))
            var.append(np.mean(P.var(axis=0)))
        x = np.arange(len(names))
        plt.bar(x-0.15, bias2, 0.3, label="Bias^2")
        plt.bar(x+0.15, var, 0.3, label="Variance")
        plt.xticks(x, labels)
        plt.ylabel("Decomposition")
        plt.title(f"Bias–variance (rho={rho:.2f})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"reg_biasvar_rho{rho:.2f}.png"), dpi=200)
        plt.close()
    
    heartbeat(f"[OK] Saved regression plots to {outdir}")


@dataclass
class PricingEnvIV:
    rho: float
    gamma: float = 0.65
    sigma_eps: float = 0.3
    sigma_eta: float = 0.3
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    @staticmethod
    def demand(x):
        return 1.8 / (1.0 + np.exp(2.2*(x-1.4)))

    def f(self, x):
        return x * self.demand(x)

    def g(self, z):
        return 0.9*np.tanh(0.9*z) + 0.25*np.sin(1.5*z)

    def step(self, p, z):
        u, v = self.rng.normal(), self.rng.normal()
        eta = self.sigma_eta * (self.rho*u + math.sqrt(max(1-self.rho**2, 0.0))*v)
        eps = self.sigma_eps * u
        x_clean = p + self.gamma * self.g(z)
        x_obs = x_clean + eps
        y_obs = self.f(x_obs) + eta
        return np.array([z]), np.array([x_obs]), y_obs, self.f(x_obs), self.f(x_clean), x_clean


def exp_pricing_bandit_causal(outdir, T=2500, rho=0.6, n_runs=20, seed=0):
    """
    Pricing bandit with strong endogeneity.

    All three algorithms:
      - observe context z
      - choose a price p from P_train
      - are evaluated on the *structural* value at x_clean = p + gamma*g(z)

    Differences:
      - Naive: ridge on (X_obs, Z), ignores endogeneity
      - Linear IV: 2SLS (Z -> X_obs, then X_hat -> Y), used structurally at x_clean
      - Kernel-IV: KIV with RFF, used structurally at x_clean
    """
    ensure_dir(outdir)

    # Price grids
    P_train = np.linspace(0.7, 2.2, 31)
    P_test  = np.linspace(0.2, 2.8, 53)

    dz, dx = 1, 1

    # RFF sizes
    D_z, D_x = 200, 200
    sigma_z, sigma_x = 1.0, 0.7
    lam1, lam2 = 1.0, 1.0

    beta0_naive = 2.0
    beta0_liniv = 2.0
    beta0_kiv   = 1.0  # less aggressive exploration for KIV


    ckpt_every = max(100, T // 40)
    ckpts = list(range(ckpt_every, T, ckpt_every))

    reg_obs     = {k: [] for k in ["naive", "liniv", "kiv"]}
    reg_causal  = {k: [] for k in ["naive", "liniv", "kiv"]}
    price_path  = {k: [] for k in ["naive", "liniv", "kiv"]}
    stress_value = {k: [] for k in ["naive", "liniv", "kiv"]}
    stress_price = {k: [] for k in ["naive", "liniv", "kiv"]}

    for r in pbar(range(n_runs), desc=f"Bandit runs rho={rho:.2f}", position=0, leave=True):
        env = PricingEnvIV(rho, seed=seed + 1000 * r)

        rng = np.random.default_rng(seed + 12345 + r)
        rff_x = RFF(dx, D_x, sigma_x, rng)          # features on X
        rff_z = RFF(dz, D_z, sigma_z, rng)          # features on Z
        rff_xz_naive = RFF(dx + dz, D_x, sigma_x, rng)  # naive uses (X,Z)

        # Models
        naive = OnlineRidge(D_x, lam2)
        liniv = OnlineLinearIV(dz, dx, lam1, lam2)
        kiv   = OnlineKIV_RFF_2SLS(dz, rff_z, rff_x, lam1, lam2)

        cum_obs    = {k: np.zeros(T) for k in ["naive", "liniv", "kiv"]}
        cum_causal = {k: np.zeros(T) for k in ["naive", "liniv", "kiv"]}
        prices     = {k: np.zeros(T) for k in ["naive", "liniv", "kiv"]}
        sv         = {k: np.zeros(len(ckpts)) for k in ["naive", "liniv", "kiv"]}
        sp         = {k: np.zeros(len(ckpts)) for k in ["naive", "liniv", "kiv"]}

        def structural_x_clean(p, z_scalar):
            # This is the true mapping used by the environment.
            return p + env.gamma * env.g(z_scalar)

        # ---- Action-selection rules (UCB on structural value) ----

        def choose_price_naive(z_arr, beta):
            z_scalar = float(z_arr[0])
            vals = []
            for p in P_train:
                x_cl = structural_x_clean(p, z_scalar)
                xz = np.array([x_cl, z_scalar])
                phi = rff_xz_naive.phi(xz)
                mu = naive.predict(phi)
                s2 = naive.var_proxy(phi)
                vals.append(mu + beta * math.sqrt(max(s2, 1e-12)))
            return P_train[int(np.argmax(vals))]

        def choose_price_liniv(z_arr, beta):
            z_scalar = float(z_arr[0])
            vals = []
            for p in P_train:
                x_cl = structural_x_clean(p, z_scalar)
                x_vec = np.array([x_cl])
                mu = liniv.predict_y_from_x(x_vec)
                s2 = liniv.var_proxy_from_x(x_vec)
                vals.append(mu + beta * math.sqrt(max(s2, 1e-12)))
            return P_train[int(np.argmax(vals))]

        def choose_price_kiv(z_arr, beta):
            z_scalar = float(z_arr[0])
            vals = []
            for p in P_train:
                x_cl = structural_x_clean(p, z_scalar)
                vals.append(kiv.ucb_from_x(np.array([x_cl]), beta))
            return P_train[int(np.argmax(vals))]

        # ---- Off-support stress evaluation at checkpoints ----

        def stress_eval_at_ckpt(ck_i):
            M = 400
            z_samp = env.rng.normal(size=M)

            def policy_reco(model_key, z_scalar):
                z_arr = np.array([z_scalar])
                if model_key == "naive":
                    vals = []
                    for p in P_test:
                        x_cl = structural_x_clean(p, z_scalar)
                        xz = np.array([x_cl, z_scalar])
                        vals.append(naive.predict(rff_xz_naive.phi(xz)))
                    return P_test[int(np.argmax(vals))]

                if model_key == "liniv":
                    vals = []
                    for p in P_test:
                        x_cl = structural_x_clean(p, z_scalar)
                        x_vec = np.array([x_cl])
                        vals.append(liniv.predict_y_from_x(x_vec))
                    return P_test[int(np.argmax(vals))]

                # kernel-IV
                vals = []
                for p in P_test:
                    x_cl = structural_x_clean(p, z_scalar)
                    vals.append(kiv.predict_y_from_x(np.array([x_cl])))
                return P_test[int(np.argmax(vals))]

            for key in ["naive", "liniv", "kiv"]:
                ps = np.array([policy_reco(key, float(z)) for z in z_samp])
                x_clean = ps + env.gamma * np.array([env.g(float(z)) for z in z_samp])
                val = np.mean([env.f(float(xc)) for xc in x_clean])
                sv[key][ck_i] = val
                sp[key][ck_i] = np.mean(ps)

        # ---- Main bandit loop ----
        t0, ck_i = time.time(), 0
        mid_p = P_train[len(P_train) // 2]

        for t in pbar(range(T), desc="t", position=1, leave=False):
            z_now = env.rng.normal()
            z_array = np.array([z_now])

            betaN = beta0_naive * math.sqrt(max(math.log(t + 2), 1.0))
            betaL = beta0_liniv * math.sqrt(max(math.log(t + 2), 1.0))
            betaK = beta0_kiv   * math.sqrt(max(math.log(t + 2), 1.0))

            pN = choose_price_naive(z_array, betaN) if t > 5 else mid_p
            pL = choose_price_liniv(z_array, betaL) if t > 5 else mid_p
            pK = choose_price_kiv(z_array, betaK)   if t > 5 else mid_p

            # Interact with environment
            zN, xN, yN, f_obsN, f_cauN, xclN = env.step(pN, z_now)
            zL, xL, yL, f_obsL, f_cauL, xclL = env.step(pL, z_now)
            zK, xK, yK, f_obsK, f_cauK, xclK = env.step(pK, z_now)

            # Best *structural* value at this z
            x_clean_grid = P_train + env.gamma * env.g(z_now)
            f_grid = np.array([env.f(xc) for xc in x_clean_grid])
            f_star_z = np.max(f_grid)

            # Observational vs. causal regret
            r_obsN, r_obsL, r_obsK = f_star_z - f_obsN, f_star_z - f_obsL, f_star_z - f_obsK
            r_cauN, r_cauL, r_cauK = f_star_z - f_cauN, f_star_z - f_cauL, f_star_z - f_cauK

            for key, r_obs, r_cau in [
                ("naive", r_obsN, r_cauN),
                ("liniv", r_obsL, r_cauL),
                ("kiv",   r_obsK, r_cauK),
            ]:
                cum_obs[key][t] = r_obs + (cum_obs[key][t-1] if t > 0 else 0.0)
                cum_causal[key][t] = r_cau + (cum_causal[key][t-1] if t > 0 else 0.0)

            prices["naive"][t], prices["liniv"][t], prices["kiv"][t] = pN, pL, pK

            # ---- Online updates (train on observed X_obs, Z) ----
            xz_concat = np.concatenate([xN, zN])  # (X_obs, Z)
            naive.update(rff_xz_naive.phi(xz_concat), yN)
            liniv.update(zL, xL, yL)              # IV uses (Z, X_obs, Y)
            kiv.update(zK, xK, yK)                # KIV uses (Z, X_obs, Y)

            # Stress checkpoints
            if (t in ckpts) and (t > 20):
                stress_eval_at_ckpt(ck_i)
                ck_i += 1

            if (t + 1) % 600 == 0:
                heartbeat(f"[bandit rho={rho:.2f} run={r}] t={t+1}/{T} elapsed={time.time()-t0:.1f}s")

        # Store run-level trajectories
        for key in ["naive", "liniv", "kiv"]:
            reg_obs[key].append(cum_obs[key])
            reg_causal[key].append(cum_causal[key])
            price_path[key].append(prices[key])
            stress_value[key].append(sv[key])
            stress_price[key].append(sp[key])

    # ---- Aggregation & plotting (unchanged logic) ----
    def mean_std(curves):
        A = np.stack(curves, axis=0)
        return A.mean(axis=0), A.std(axis=0)

    tgrid = np.arange(1, T + 1)

    # Causal regret
    plt.figure()
    for key, label in [("naive", "Naive: E[Y|X_obs,Z]"), ("liniv", "Linear IV"),
                       ("kiv", "Kernel-IV")]:
        m, s = mean_std(reg_causal[key])
        plt.plot(tgrid, m, label=label)
        plt.fill_between(tgrid, m - s, m + s, alpha=0.2)
    plt.xlabel("t")
    plt.ylabel("Cumulative CAUSAL regret")
    plt.title(f"Pricing bandit (rho={rho:.2f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"pricing_causal_regret_rho{rho:.2f}.png"), dpi=200)
    plt.close()

    # Observational regret
    plt.figure()
    for key, label in [("naive", "Naive"), ("liniv", "Linear IV"), ("kiv", "Kernel-IV")]:
        m, s = mean_std(reg_obs[key])
        plt.plot(tgrid, m, label=label)
        plt.fill_between(tgrid, m - s, m + s, alpha=0.2)
    plt.xlabel("t")
    plt.ylabel("Cumulative observational regret")
    plt.title(f"Pricing bandit (rho={rho:.2f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"pricing_obs_regret_rho{rho:.2f}.png"), dpi=200)
    plt.close()

    # Price trajectories
    plt.figure()
    for key, label in [("naive", "Naive"), ("liniv", "Linear IV"), ("kiv", "Kernel-IV")]:
        m, _ = mean_std(price_path[key])
        plt.plot(tgrid, m, label=label)
    plt.xlabel("t")
    plt.ylabel("Chosen price")
    plt.title(f"Price trajectories (rho={rho:.2f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"pricing_prices_rho{rho:.2f}.png"), dpi=200)
    plt.close()

    # Stress tests
    valid_ckpts = [c for c in ckpts if c > 20]
    ck_x = np.array([c + 1 for c in valid_ckpts])

    plt.figure()
    for key, label in [("naive", "Naive"), ("liniv", "Linear IV"), ("kiv", "Kernel-IV")]:
        m, s = mean_std(stress_value[key])
        m, s = m[:len(ck_x)], s[:len(ck_x)]
        plt.plot(ck_x, m, label=label)
        plt.fill_between(ck_x, m - s, m + s, alpha=0.2)
    plt.xlabel("t (checkpoint)")
    plt.ylabel("Expected CAUSAL value (off-support)")
    plt.title(f"Stress test (rho={rho:.2f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"pricing_stress_value_rho{rho:.2f}.png"), dpi=200)
    plt.close()

    plt.figure()
    for key, label in [("naive", "Naive"), ("liniv", "Linear IV"), ("kiv", "Kernel-IV")]:
        m, _ = mean_std(stress_price[key])
        m = m[:len(ck_x)]
        plt.plot(ck_x, m, label=label)
    plt.xlabel("t (checkpoint)")
    plt.ylabel("Mean recommended price (off-support)")
    plt.title(f"Stress test (rho={rho:.2f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"pricing_stress_price_rho{rho:.2f}.png"), dpi=200)
    plt.close()

    heartbeat(f"[OK] Saved pricing plots to {outdir}")

def main():
    outdir = "./figs_ms2"
    ensure_dir(outdir)
    set_seed(0)
    
    exp_regression_causal_eval(outdir, T=4000, dz=3, dx=2, rhos=[0.0,0.3,0.6], n_runs=8, seed=0)
    exp_pricing_bandit_causal(outdir, T=10000, rho=0.6, n_runs=15, seed=1)
    
    heartbeat("[DONE] All experiments complete.")


if __name__ == "__main__":
    main()