"""Mechanistic baselines from pond and wetland design practice.

Both models chain the stages from the filtered influent level, use an Arrhenius temperature factor
and the same same-day innovation term X G_s as the cascade, and are fitted by log-space nonlinear
least squares with variable projection of G and a small multi-start.

kcstar  Dynamic first-order k-C* model. Every stage is one completely mixed tank with residence time
        tau_s Q_ref / Q(t), first-order removal k_s theta^(T-20) toward a background C*_s, integrated
        exactly over each day.
pkc     Steady-state P-k-C* model (Kadlec and Wallace), c_s = C*_s + (c_{s-1} - C*_s)
        (1 + kappa_s theta^(T-20) (Q_ref/Q) / P_s)^(-P_s), with P_s apparent tanks in series.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .dynamics import _cstr_stage


class MechanisticCascade:
    def __init__(self, kind: str, q_ref: float, n_stages: int = 3, fit_theta: bool = True, physical: bool = True):
        self.kind, self.q_ref, self.S, self.fit_theta = kind, float(q_ref), n_stages, fit_theta
        self.physical = physical  # P_s >= 1 and 0 <= C*_s <= median stage concentration

    def _unpack(self, z):
        S = self.S
        p = np.exp(z[:3 * S].reshape(S, 3))
        th = 1.0 + 0.15 / (1.0 + np.exp(-z[3 * S])) if self.fit_theta else 1.0
        return p, th

    def _stages(self, z, c0, q, temp):
        p, th = self._unpack(z)
        kt = th ** (np.asarray(temp, float) - 20.0)
        c, out = np.asarray(c0, float), []
        for s in range(self.S):
            if self.kind == "kcstar":
                tau, k, cs = p[s]
                y = _cstr_stage((c - cs)[:, None], q / (tau * self.q_ref), kt, np.array([k]))[:, 0] + cs
            else:
                kap, P, cs = p[s]
                y = cs + (c - cs) * (1.0 + kap * kt * (self.q_ref / q) / P) ** (-P)
            c = np.maximum(y, 1e-6)
            out.append(c)
        return np.log(np.column_stack(out))

    def _resid(self, z, c0, q, temp, Y, rows, X):
        L = self._stages(z, c0, q, temp)
        res, G = [], []
        for s in range(self.S):
            r = rows & ~np.isnan(Y[:, s])
            e = Y[r, s] - L[r, s]
            g = np.linalg.lstsq(X[r], e, rcond=None)[0] if X is not None else np.zeros(0)
            G.append(g)
            res.append(e - (X[r] @ g if X is not None else 0.0))
        self._G = np.array(G)
        return np.concatenate(res)

    def fit(self, c0, q, temp, Y, rows, X=None, n_starts=8, seed=0):
        q = np.asarray(q, float)
        rng = np.random.default_rng(seed)
        cs0 = np.log(np.nanmedian(np.exp(Y[rows]), 0) * 0.3)
        cmax = np.log(np.nanmedian(np.exp(Y[rows]), 0))
        best = None
        for i in range(n_starts):
            jit = (lambda sd: rng.normal(0, sd, 3)) if i else (lambda sd: np.zeros(3))
            if self.kind == "kcstar":
                z0 = np.column_stack([np.log([1.0, 3.0, 10.0]) + jit(1), np.log(np.full(3, 0.3)) + jit(1),
                                      cs0 + jit(1)]).ravel()
            else:
                z0 = np.column_stack([np.log([0.5, 2.0, 5.0]) + jit(1), np.log(np.full(3, 1.5)) + jit(0.5),
                                      cs0 + jit(1)]).ravel()
            z0 = np.r_[z0, 0.0]
            lo = np.r_[np.tile([-6, -7, -8], self.S), -8] if self.kind == "kcstar" else np.r_[np.tile([-8, -3, -8], self.S), -8]
            hi = np.r_[np.tile([6, 5, 8], self.S), 8] if self.kind == "kcstar" else np.r_[np.tile([6, 4, 8], self.S), 8]
            if self.physical:
                hi = hi.copy()
                hi[2:3 * self.S:3] = cmax
                if self.kind == "pkc":
                    lo = lo.copy()
                    lo[1:3 * self.S:3] = 0.0
                    z0[1:3 * self.S:3] = np.maximum(z0[1:3 * self.S:3], 0.1)
            sol = least_squares(self._resid, np.clip(z0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi),
                                args=(c0, q, temp, Y, rows, X), x_scale=1.0, max_nfev=400)
            if best is None or sol.cost < best.cost:
                best = sol
        self.z = best.x
        self._resid(self.z, c0, q, temp, Y, rows, X)
        self.G = self._G if X is not None else None
        self.mse = 2 * best.cost / best.fun.size
        return self

    def params(self):
        p, th = self._unpack(self.z)
        names = ("tau", "k", "C*") if self.kind == "kcstar" else ("kappa", "P", "C*")
        return {"theta": th, **{f"{n}_{s + 1}": float(p[s, i]) for s in range(self.S) for i, n in enumerate(names)}}

    def predict_log(self, c0, q, temp, X=None):
        L = self._stages(self.z, c0, np.asarray(q, float), temp)
        return L + (X @ self.G.T if X is not None and self.G is not None else 0.0)
